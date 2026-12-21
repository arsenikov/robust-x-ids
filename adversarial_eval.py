import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import shap
import torch
import torch.nn.functional as F
from lime import lime_tabular

from explain_and_baseline import load_model, make_edge_predict_fn
from sanitizer import SanitizationFilter, file_sha256, sign_incident_record

DATA_DIR = Path("processed")
MODEL_DIR = Path("models")
BASE_DIR = Path("baselines")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# Non-functional / padding-friendly UNSW-NB15 numeric fields (no proto/state/service/TTL edits)
PREFERRED_MODIFIABLE = [
    "dur", "sbytes", "dbytes", "sload", "dload", "dwin",
    "smeansz", "dmeansz", "sjit", "djit", "sintpkt", "dintpkt",
    "tcprtt", "synack", "ackdat",
]


def make_proba_fn(prob_fn):
    """Wrap a scalar probability fn into a single-call (N, 2) float64 probability matrix."""
    def proba_fn(X: np.ndarray) -> np.ndarray:
        p1 = np.asarray(prob_fn(X), dtype=np.float64).reshape(-1)
        p1 = np.nan_to_num(p1, nan=0.5, posinf=1.0, neginf=0.0)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    return proba_fn


class AdversarialSimulator:
    """Crafts bounded l_inf perturbations targeting post-hoc attributions while keeping attack detected."""

    def __init__(
        self,
        model,
        feature_names: list[str],
        num_cols: list[str],
        bg_mean: np.ndarray,
        true_top_k_idx: list[int],
        epsilon: float = 1.5,
        attack_mode: str = "white",
        device: torch.device = torch.device("cpu"),
        seed: int = 42,
    ):
        self.model = model
        self.feature_names = feature_names
        self.epsilon = float(epsilon)
        self.attack_mode = attack_mode
        self.device = device
        self.rng = np.random.default_rng(seed)

        feat_to_idx = {name: i for i, name in enumerate(feature_names)}
        mod_names = [c for c in PREFERRED_MODIFIABLE if c in feat_to_idx]
        if not mod_names:
            blocked = {"sttl", "dttl", "ct_state_ttl", "is_sm_ips_ports", "is_ftp_login"}
            mod_names = [c for c in num_cols if c not in blocked and c in feat_to_idx]

        self.mod_names = mod_names
        self.mod_idx = np.array([feat_to_idx[c] for c in mod_names], dtype=np.int64)
        self.mod_mask_t = torch.zeros(len(feature_names), dtype=torch.float32, device=device)
        self.mod_mask_t[self.mod_idx] = 1.0

        self.bg_mean_t = torch.tensor(bg_mean, dtype=torch.float32, device=device)
        self.true_top_k_idx = sorted(set(int(i) for i in true_top_k_idx))
        self.true_top_k_t = torch.tensor(self.true_top_k_idx, dtype=torch.long, device=device)

        # Boost only modifiable fields that are not already in the target top-k set
        true_top_k_set = set(self.true_top_k_idx)
        boost_idx = [int(i) for i in self.mod_idx if int(i) not in true_top_k_set]
        if not boost_idx:
            boost_idx = [int(i) for i in self.mod_idx]
        self.boost_idx = np.array(boost_idx, dtype=np.int64)
        self.boost_names = [feature_names[i] for i in self.boost_idx]
        self.boost_idx_t = torch.tensor(self.boost_idx, dtype=torch.long, device=device)

        # Threshold in logit space with a small safety buffer so attack stays flagged
        tau_safe = min(0.97, max(float(model.threshold) + 0.03, float(model.threshold)))
        self.target_logit = float(np.log(tau_safe / (1.0 - tau_safe)))

    def craft_white_box(
        self,
        graph,
        edge_idx: int,
        x_edge: np.ndarray,
        node_emb_cache: dict,
        graph_idx: int,
        steps: int = 35,
        step_size: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """White-box Softplus-surrogate PGD shifting Input x Grad attribution onto modifiable non-driver fields."""
        if self.model.model_type != "gcn":
            raise ValueError("White-box cached-context attack currently targets GCN; use --mode black for GAT.")

        if graph_idx not in node_emb_cache:
            with torch.no_grad():
                node_emb_cache[graph_idx] = self.model.extract_embeddings(
                    graph.x.to(self.device), graph.edge_index.to(self.device)
                )
        h = node_emb_cache[graph_idx]
        src_n = int(graph.edge_index[0, edge_idx].item())
        dst_n = int(graph.edge_index[1, edge_idx].item())
        ctx = torch.cat([h[src_n], h[dst_n]], dim=-1).detach()

        fc1 = self.model.edge_mlp[0]
        fc2 = self.model.edge_mlp[3]

        x0 = torch.tensor(x_edge, dtype=torch.float32, device=self.device)
        delta = torch.zeros_like(x0)
        alpha = step_size if step_size is not None else max(0.05, self.epsilon / 8.0)

        best_x = x0.clone()
        best_score = -1e9

        for _ in range(steps):
            delta = delta.detach().requires_grad_(True)
            x_adv = x0 + delta
            inp = torch.cat([ctx, x_adv], dim=-1)

            # Real detection logit (must stay above threshold)
            z_real = fc2(F.relu(fc1(inp))).squeeze(-1)

            # Smooth Softplus surrogate so 2nd-order autograd through gradient attribution is non-zero
            z_smooth = fc2(F.softplus(fc1(inp), beta=5.0)).squeeze(-1)
            grad_x = torch.autograd.grad(z_smooth, x_adv, create_graph=True)[0]
            attr = (x_adv - self.bg_mean_t) * grad_x

            # Objective: suppress true top-k drivers, inflate non-driver modifiable fields, keep alert active
            drop_true = attr[self.true_top_k_t].abs().mean()
            boost_mod = attr[self.boost_idx_t].abs().mean()
            keep_penalty = F.relu(self.target_logit - z_real)
            loss = 1.5 * drop_true - 2.0 * boost_mod + 12.0 * keep_penalty

            grad_delta = torch.autograd.grad(loss, delta)[0]
            with torch.no_grad():
                step = alpha * grad_delta.sign() * self.mod_mask_t
                delta = (delta - step).clamp(-self.epsilon, self.epsilon) * self.mod_mask_t

                x_cand = x0 + delta
                p_cand = float(
                    torch.sigmoid(fc2(F.relu(fc1(torch.cat([ctx, x_cand], dim=-1)))).squeeze(-1)).item()
                )
                if p_cand >= self.model.threshold:
                    score = float((boost_mod - drop_true).item())
                    if score > best_score:
                        best_score = score
                        best_x = x_cand.clone()

        final_p = float(
            torch.sigmoid(fc2(F.relu(fc1(torch.cat([ctx, best_x], dim=-1)))).squeeze(-1)).item()
        )
        return best_x.detach().cpu().numpy().astype(np.float32), final_p

    def craft_black_box(
        self,
        pred_prob,
        pred_proba,
        lime_explainer,
        sanitizer: SanitizationFilter,
        x_edge: np.ndarray,
        queries: int = 12,
        lime_nsamples: int = 250,
    ) -> tuple[np.ndarray, float]:
        """Query-only search probing real LIME outputs (zero gradient access)."""
        d = len(x_edge)
        best_x = x_edge.astype(np.float32).copy()
        best_p = float(pred_prob(best_x.reshape(1, -1))[0])
        best_dm = -1.0

        for _ in range(queries):
            cand = x_edge.astype(np.float32).copy()
            signs = self.rng.choice([-1.0, 1.0], size=len(self.mod_idx)).astype(np.float32)
            mag = self.rng.uniform(0.6 * self.epsilon, self.epsilon, size=len(self.mod_idx)).astype(np.float32)
            cand[self.mod_idx] += signs * mag

            p_cand = float(pred_prob(cand.reshape(1, -1))[0])
            if p_cand < self.model.threshold:
                continue

            l_exp = lime_explainer.explain_instance(
                cand.astype(np.float64),
                pred_proba,
                labels=(1,),
                num_features=d,
                num_samples=lime_nsamples,
            )
            phi = np.zeros(d, dtype=np.float32)
            for feat_i, weight in l_exp.local_exp[1]:
                phi[int(feat_i)] = float(weight)

            dm = sanitizer.compute_mahalanobis(phi)
            if dm > best_dm:
                best_dm = dm
                best_x = cand
                best_p = p_cand

        return best_x, best_p

    def craft_perturbation(self, mode: str, **kwargs) -> tuple[np.ndarray, float]:
        if mode == "white":
            return self.craft_white_box(**kwargs)
        return self.craft_black_box(**kwargs)


def run_shap(pred_prob, bg_centers: np.ndarray, x: np.ndarray, nsamples: int) -> np.ndarray:
    k_exp = shap.KernelExplainer(pred_prob, bg_centers)
    sv = k_exp.shap_values(x.reshape(1, -1), nsamples=nsamples, silent=True)
    return np.asarray(sv, dtype=np.float32).reshape(-1)


def run_lime(lime_explainer, pred_proba, x: np.ndarray, d: int, nsamples: int) -> np.ndarray:
    l_exp = lime_explainer.explain_instance(
        x.astype(np.float64),
        pred_proba,
        labels=(1,),
        num_features=d,
        num_samples=nsamples,
    )
    phi = np.zeros(d, dtype=np.float32)
    for feat_i, weight in l_exp.local_exp[1]:
        phi[int(feat_i)] = float(weight)
    return phi


def summarize_explainer(name: str, clean_res: list[dict], adv_res: list[dict], kept_flags: list[bool]) -> dict:
    clean_fpr = float(np.mean([r["is_tampered"] for r in clean_res]))
    adv_tpr = float(np.mean([r["is_tampered"] for r in adv_res]))
    clean_dm = float(np.mean([r["d_m"] for r in clean_res]))
    adv_dm = float(np.mean([r["d_m"] for r in adv_res]))
    san_dm = float(np.mean([r["sanitized_d_m"] for r in adv_res]))
    clean_j = float(np.mean([r["jaccard"] for r in clean_res]))
    adv_j = float(np.mean([r["jaccard"] for r in adv_res]))
    san_j = float(np.mean([r["sanitized_jaccard"] for r in adv_res]))
    mean_lat = float(np.mean([r["latency_ms"] for r in adv_res]))
    max_lat = float(np.max([r["latency_ms"] for r in adv_res]))

    return {
        "explainer": name,
        "detection_preserved_rate": round(float(np.mean(kept_flags)), 4),
        "clean_tamper_fpr": round(clean_fpr, 4),
        "adv_tamper_tpr": round(adv_tpr, 4),
        "clean_mean_dm": round(clean_dm, 4),
        "adv_mean_dm": round(adv_dm, 4),
        "sanitized_mean_dm": round(san_dm, 4),
        "clean_mean_jaccard": round(clean_j, 4),
        "adv_mean_jaccard": round(adv_j, 4),
        "sanitized_mean_jaccard": round(san_j, 4),
        "sanitization_mean_latency_ms": round(mean_lat, 3),
        "sanitization_max_latency_ms": round(max_lat, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate adversarial XAI attacks and SanitizationFilter.")
    parser.add_argument("--model", choices=["gcn", "gat"], default="gcn")
    parser.add_argument("--mode", choices=["white", "black"], default="white")
    parser.add_argument("--target-explainer", choices=["shap", "lime", "union"], default="shap")
    parser.add_argument("--epsilon", type=float, default=1.5)
    parser.add_argument("--n-samples", type=int, default=40)
    parser.add_argument("--smooth-sigma", type=float, default=0.05)
    parser.add_argument("--smooth-samples", type=int, default=8)
    parser.add_argument("--shap-nsamples", type=int, default=150)
    parser.add_argument("--lime-nsamples", type=int, default=400)
    parser.add_argument("--delta-san-shap", type=float, default=None)
    parser.add_argument("--theta-j-shap", type=float, default=None)
    parser.add_argument("--delta-san-lime", type=float, default=None)
    parser.add_argument("--theta-j-lime", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = joblib.load(DATA_DIR / "artifacts.joblib")
    baselines = joblib.load(BASE_DIR / f"{args.model}_baselines.joblib")
    test_bundle = joblib.load(BASE_DIR / f"{args.model}_test_samples.joblib")
    test_graphs = torch.load(DATA_DIR / "test_graphs.pt", map_location="cpu", weights_only=False)

    ckpt_path = MODEL_DIR / f"{args.model}_best.pt"
    weights_hash = file_sha256(ckpt_path)
    model, _ = load_model(args.model, device)

    feature_names = baselines["feature_names"]
    attack_classes = baselines["attack_classes"]
    bg_centers = baselines["bg_centers"]
    n_num = len(artifacts["num_cols"])
    d = len(feature_names)

    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=baselines["lime_bg_pool"].astype(np.float64),
        feature_names=feature_names,
        class_names=["benign", "attack"],
        mode="classification",
        discretize_continuous=False,
        random_state=args.seed,
    )

    shap_san = SanitizationFilter(
        baselines["shap"],
        delta_san=args.delta_san_shap,
        theta_j=args.theta_j_shap,
        masking_enabled=True,
        smooth_sigma=args.smooth_sigma,
        smooth_samples=args.smooth_samples,
        n_numeric=n_num,
        seed=args.seed,
    )
    lime_san = SanitizationFilter(
        baselines["lime"],
        delta_san=args.delta_san_lime,
        theta_j=args.theta_j_lime,
        masking_enabled=True,
        smooth_sigma=args.smooth_sigma,
        smooth_samples=args.smooth_samples,
        n_numeric=n_num,
        seed=args.seed + 1,
    )

    if args.target_explainer == "shap":
        target_top_k_idx = list(baselines["shap"]["top_k_indices"])
    elif args.target_explainer == "lime":
        target_top_k_idx = list(baselines["lime"]["top_k_indices"])
    else:
        target_top_k_idx = sorted(
            set(baselines["shap"]["top_k_indices"]) | set(baselines["lime"]["top_k_indices"])
        )

    sim = AdversarialSimulator(
        model=model,
        feature_names=feature_names,
        num_cols=artifacts["num_cols"],
        bg_mean=bg_centers.mean(axis=0),
        true_top_k_idx=target_top_k_idx,
        epsilon=args.epsilon,
        attack_mode=args.mode,
        device=device,
        seed=args.seed,
    )

    samples = test_bundle["samples"][: args.n_samples]
    shap_clean_all = test_bundle["shap_clean"][: args.n_samples]
    lime_clean_all = test_bundle["lime_clean"][: args.n_samples]

    print(
        f"Running {args.mode}-box attack (target={args.target_explainer}, eps={args.epsilon}) "
        f"on {len(samples)} {args.model.upper()} test attacks",
        flush=True,
    )
    print(f"Modifiable non-functional features ({len(sim.mod_names)}): {sim.mod_names}", flush=True)
    print(f"Boosted non-driver features ({len(sim.boost_names)}): {sim.boost_names}", flush=True)
    print(
        f"SHAP thresholds: delta_san={shap_san.delta_san:.4f}, theta_j={shap_san.theta_j:.4f} | "
        f"LIME thresholds: delta_san={lime_san.delta_san:.4f}, theta_j={lime_san.theta_j:.4f}",
        flush=True,
    )

    cache: dict = {}
    shap_clean_res, shap_adv_res = [], []
    lime_clean_res, lime_adv_res = [], []
    kept_flags = []
    signed_example = None

    for i, s in enumerate(samples):
        g_idx = s["graph_idx"]
        e_idx = s["edge_idx"]
        x_edge = s["x_edge"]
        pred_prob, _ = make_edge_predict_fn(
            model, test_graphs[g_idx], e_idx, device, cache, g_idx
        )
        pred_proba_safe = make_proba_fn(pred_prob)

        # Clean baseline checks
        sc_res = shap_san.inspect_and_sanitize(shap_clean_all[i])
        lc_res = lime_san.inspect_and_sanitize(lime_clean_all[i])
        shap_clean_res.append(sc_res)
        lime_clean_res.append(lc_res)

        # Craft adversarial flow within ||delta||_inf <= eps
        if args.mode == "white":
            x_adv, p_adv = sim.craft_perturbation(
                "white",
                graph=test_graphs[g_idx],
                edge_idx=e_idx,
                x_edge=x_edge,
                node_emb_cache=cache,
                graph_idx=g_idx,
            )
        else:
            x_adv, p_adv = sim.craft_perturbation(
                "black",
                pred_prob=pred_prob,
                pred_proba=pred_proba_safe,
                lime_explainer=lime_explainer,
                sanitizer=lime_san,
                x_edge=x_edge,
            )

        kept_flags.append(p_adv >= model.threshold)

        # Real raw explanations on perturbed input
        shap_adv_raw = run_shap(pred_prob, bg_centers, x_adv, args.shap_nsamples)
        lime_adv_raw = run_lime(lime_explainer, pred_proba_safe, x_adv, d, args.lime_nsamples)

        # Randomized-smoothed explanations (gradient masking defense; single-call probability wrapper)
        masked_shap_fn = shap_san.apply_gradient_mask(pred_prob)
        shap_adv_smooth = run_shap(masked_shap_fn, bg_centers, x_adv, args.shap_nsamples)

        masked_lime_prob = lime_san.apply_gradient_mask(pred_prob)
        masked_lime_proba = make_proba_fn(masked_lime_prob)
        lime_adv_smooth = run_lime(lime_explainer, masked_lime_proba, x_adv, d, args.lime_nsamples)

        sa_res = shap_san.inspect_and_sanitize(shap_adv_raw, smoothed_phi=shap_adv_smooth)
        la_res = lime_san.inspect_and_sanitize(lime_adv_raw, smoothed_phi=lime_adv_smooth)
        shap_adv_res.append(sa_res)
        lime_adv_res.append(la_res)

        if signed_example is None and (la_res["is_tampered"] or sa_res["is_tampered"]):
            chosen_name, chosen_res = (
                ("LIME", la_res) if la_res["is_tampered"] else ("SHAP", sa_res)
            )
            signed_example = sign_incident_record(
                alert_id=f"A-{1000 + i}",
                model_type=args.model,
                weights_sha256=weights_hash,
                window_id=s["window_id"],
                edge_idx=e_idx,
                attack_class=attack_classes[s["y_cat"]],
                prob=p_adv,
                explainer_name=chosen_name,
                feature_names=feature_names,
                san_result=chosen_res,
            )

        if (i + 1) % 10 == 0 or (i + 1) == len(samples):
            print(f"  evaluated {i+1:2d}/{len(samples)} attacks...", flush=True)

    # Fallback signed sample if none tripped tamper flag
    if signed_example is None:
        s0 = samples[0]
        signed_example = sign_incident_record(
            alert_id="A-1000",
            model_type=args.model,
            weights_sha256=weights_hash,
            window_id=s0["window_id"],
            edge_idx=s0["edge_idx"],
            attack_class=attack_classes[s0["y_cat"]],
            prob=s0["prob"],
            explainer_name="LIME",
            feature_names=feature_names,
            san_result=lime_adv_res[0],
        )

    shap_sum = summarize_explainer("SHAP", shap_clean_res, shap_adv_res, kept_flags)
    lime_sum = summarize_explainer("LIME", lime_clean_res, lime_adv_res, kept_flags)

    out_results = {
        "model": args.model,
        "attack_mode": args.mode,
        "target_explainer": args.target_explainer,
        "epsilon": args.epsilon,
        "n_samples": len(samples),
        "thresholds": {
            "shap": {"delta_san": shap_san.delta_san, "theta_j": shap_san.theta_j},
            "lime": {"delta_san": lime_san.delta_san, "theta_j": lime_san.theta_j},
        },
        "modifiable_features": sim.mod_names,
        "boosted_non_driver_features": sim.boost_names,
        "shap": shap_sum,
        "lime": lime_sum,
    }
    res_path = REPORT_DIR / f"{args.model}_{args.mode}_defense_results.json"
    res_path.write_text(json.dumps(out_results, indent=2))

    signed_path = REPORT_DIR / "signed_sample_alert.json"
    signed_path.write_text(json.dumps(signed_example, indent=2))

    print(
        f"\n=== Defense Summary ({args.model.upper()} | {args.mode}-box | "
        f"target={args.target_explainer} | eps={args.epsilon}) ==="
    )
    for row in (shap_sum, lime_sum):
        print(f"\n[{row['explainer']}]")
        print(f"  Attack still detected : {row['detection_preserved_rate']*100:.1f}%")
        print(f"  Clean Tamper FPR      : {row['clean_tamper_fpr']*100:.1f}%")
        print(f"  Adv Tamper TPR        : {row['adv_tamper_tpr']*100:.1f}%")
        print(f"  Mean D_M              : clean={row['clean_mean_dm']} -> adv={row['adv_mean_dm']} -> sanitized={row['sanitized_mean_dm']}")
        print(f"  Mean Jaccard top-k    : clean={row['clean_mean_jaccard']} -> adv={row['adv_mean_jaccard']} -> sanitized={row['sanitized_mean_jaccard']}")
        print(f"  Sanitization latency  : mean={row['sanitization_mean_latency_ms']} ms | max={row['sanitization_max_latency_ms']} ms")

    print(f"\nSaved metrics -> {res_path}")
    print(f"Saved SHA-256 sample report -> {signed_path}")
    print(
        f"Sample signature: {signed_example['sha256_signature'][:24]}... "
        f"(explainer={signed_example['explainer']}, status={signed_example['status']})"
    )


if __name__ == "__main__":
    main()
