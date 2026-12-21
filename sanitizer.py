import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SanitizationFilter:
    """Inline XAI defense layer: Mahalanobis drift, Jaccard top-k, smoothing, reconstruction."""

    def __init__(
        self,
        profile: dict,
        delta_san: float | None = None,
        theta_j: float | None = None,
        masking_enabled: bool = True,
        smooth_sigma: float = 0.05,
        smooth_samples: int = 8,
        n_numeric: int | None = None,
        seed: int = 42,
    ):
        self.mu = np.asarray(profile["mu"], dtype=np.float64)
        self.inv_cov = np.asarray(profile["inv_cov"], dtype=np.float64)
        self.top_k = int(profile["top_k"])
        self.expected_top_k = set(int(i) for i in profile["top_k_indices"])
        self.expected_top_k_names = list(profile["top_k_names"])

        self.delta_san = (
            float(profile["suggested_delta_san"]) if delta_san is None else float(delta_san)
        )
        self.theta_j = (
            float(profile["suggested_theta_j"]) if theta_j is None else float(theta_j)
        )
        self.masking_enabled = masking_enabled
        self.smooth_sigma = float(smooth_sigma)
        self.smooth_samples = int(smooth_samples)
        self.n_numeric = n_numeric if n_numeric is not None else len(self.mu)
        self.rng = np.random.default_rng(seed)

    def compute_mahalanobis(self, phi: np.ndarray) -> float:
        diff = np.asarray(phi, dtype=np.float64).reshape(-1) - self.mu
        quad = float(diff @ self.inv_cov @ diff)
        return float(np.sqrt(max(0.0, quad)))

    def evaluate_jaccard(self, phi: np.ndarray) -> float:
        arr = np.asarray(phi, dtype=np.float64).reshape(-1)
        obs_top_k = set(np.argsort(np.abs(arr))[::-1][: self.top_k].tolist())
        if not obs_top_k and not self.expected_top_k:
            return 1.0
        return float(len(obs_top_k & self.expected_top_k) / len(obs_top_k | self.expected_top_k))

    def apply_gradient_mask(self, pred_prob_fn):
        """Wrap predictor with Gaussian input smoothing across continuous numeric features."""
        if not self.masking_enabled or self.smooth_sigma <= 0 or self.smooth_samples <= 1:
            return pred_prob_fn

        sigma = self.smooth_sigma
        n_s = self.smooth_samples
        n_num = self.n_numeric
        rng = self.rng

        def masked_pred_prob(X_np: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(X_np, dtype=np.float32))
            acc = np.zeros(len(arr), dtype=np.float64)
            for _ in range(n_s):
                noisy = arr.copy()
                noise = rng.normal(0.0, sigma, size=(len(arr), n_num)).astype(np.float32)
                noisy[:, :n_num] += noise
                acc += pred_prob_fn(noisy)
            return (acc / n_s).astype(np.float32)

        return masked_pred_prob

    def reconstruct_attribution(
        self,
        raw_phi: np.ndarray,
        d_m: float,
        jaccard: float,
        smoothed_phi: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project/shrink tampered attributions back toward the trusted baseline profile."""
        ref = np.asarray(
            smoothed_phi if smoothed_phi is not None else raw_phi, dtype=np.float64
        ).reshape(-1)
        ref_dm = self.compute_mahalanobis(ref)

        # Radial Mahalanobis projection onto ellipsoid D_M <= delta_san
        if ref_dm > self.delta_san and ref_dm > 1e-8:
            scale = self.delta_san / ref_dm
            recon = self.mu + scale * (ref - self.mu)
        else:
            recon = ref.copy()

        # If top-k ranking also drifted, blend further toward the baseline centroid mu
        if jaccard < self.theta_j:
            alpha = 0.65
            recon = (1.0 - alpha) * recon + alpha * self.mu

        return recon.astype(np.float32)

    def inspect_and_sanitize(
        self,
        raw_phi: np.ndarray,
        smoothed_phi: np.ndarray | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        raw_f = np.asarray(raw_phi, dtype=np.float32).reshape(-1)
        d_m = self.compute_mahalanobis(raw_f)
        jac = self.evaluate_jaccard(raw_f)

        dm_flag = d_m > self.delta_san
        jac_flag = jac < self.theta_j
        is_tampered = bool(dm_flag or jac_flag)

        if is_tampered:
            sanitized = self.reconstruct_attribution(raw_f, d_m, jac, smoothed_phi)
        else:
            sanitized = raw_f.copy()

        san_dm = self.compute_mahalanobis(sanitized)
        san_jac = self.evaluate_jaccard(sanitized)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "is_tampered": is_tampered,
            "dm_flag": bool(dm_flag),
            "jaccard_flag": bool(jac_flag),
            "d_m": round(d_m, 4),
            "delta_san": round(self.delta_san, 4),
            "jaccard": round(jac, 4),
            "theta_j": round(self.theta_j, 4),
            "sanitized_d_m": round(san_dm, 4),
            "sanitized_jaccard": round(san_jac, 4),
            "raw_phi": raw_f,
            "sanitized_phi": sanitized,
            "latency_ms": round(latency_ms, 3),
        }


def sign_incident_record(
    alert_id: str,
    model_type: str,
    weights_sha256: str,
    window_id: int,
    edge_idx: int,
    attack_class: str,
    prob: float,
    explainer_name: str,
    feature_names: list[str],
    san_result: dict,
    top_display: int = 10,
) -> dict:
    """Create a canonical SHA-256 signed forensic JSON report."""
    raw = san_result["raw_phi"]
    san = san_result["sanitized_phi"]
    top_idx = np.argsort(np.maximum(np.abs(raw), np.abs(san)))[::-1][:top_display]

    payload = {
        "alert_id": alert_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": model_type,
        "weights_sha256": weights_sha256,
        "window_id": int(window_id),
        "edge_idx": int(edge_idx),
        "attack_class": attack_class,
        "anomaly_prob": round(float(prob), 6),
        "explainer": explainer_name,
        "status": "Tamper flagged" if san_result["is_tampered"] else "Verified",
        "is_tampered": bool(san_result["is_tampered"]),
        "metrics": {
            "d_m": san_result["d_m"],
            "delta_san": san_result["delta_san"],
            "jaccard": san_result["jaccard"],
            "theta_j": san_result["theta_j"],
            "sanitized_d_m": san_result["sanitized_d_m"],
            "sanitized_jaccard": san_result["sanitized_jaccard"],
            "sanitization_latency_ms": san_result["latency_ms"],
        },
        "top_features": [
            {
                "name": feature_names[int(i)],
                "raw": round(float(raw[int(i)]), 6),
                "sanitized": round(float(san[int(i)]), 6),
            }
            for i in top_idx
        ],
        "raw_attribution": [round(float(v), 6) for v in raw],
        "sanitized_attribution": [round(float(v), 6) for v in san],
    }

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    payload["sha256_signature"] = digest
    return payload
