import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import shap
import torch
from lime import lime_tabular
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from torch_geometric.utils import k_hop_subgraph

from train_gnn import GNNClassifier

DATA_DIR = Path("processed")
MODEL_DIR = Path("models")
OUT_DIR = Path("baselines")
OUT_DIR.mkdir(exist_ok=True)


def load_model(model_type: str, device: torch.device) -> tuple[GNNClassifier, dict]:
    ckpt_path = MODEL_DIR / f"{model_type}_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GNNClassifier(
        model_type=ckpt["model_type"],
        in_channels=ckpt["in_channels"],
        edge_dim=ckpt["edge_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=ckpt["dropout"],
        heads=ckpt["heads"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.threshold = float(ckpt["threshold"])
    model.eval()
    return model, ckpt


def collect_true_positive_attacks(
    model: GNNClassifier,
    graphs: list,
    device: torch.device,
    max_samples: int,
    seed: int = 42,
) -> list[dict]:
    """Find correctly flagged attacks (y=1, prob >= threshold), stratified by attack_cat."""
    rng = np.random.default_rng(seed)
    by_cat: dict[int, list[dict]] = {}

    model.eval()
    with torch.no_grad():
        for g_idx, g in enumerate(graphs):
            if int(g.y.sum().item()) == 0:
                continue
            gx = g.x.to(device)
            gei = g.edge_index.to(device)
            gea = g.edge_attr.to(device)
            probs = torch.sigmoid(model(gx, gei, gea)).cpu().numpy()
            ys = g.y.numpy()
            ycats = g.y_cat.numpy()
            tp_edges = np.where((ys == 1) & (probs >= model.threshold))[0]
            for e_idx in tp_edges:
                c = int(ycats[e_idx])
                by_cat.setdefault(c, []).append(
                    {
                        "graph_idx": g_idx,
                        "window_id": int(g.window_id),
                        "edge_idx": int(e_idx),
                        "y_cat": c,
                        "prob": float(probs[e_idx]),
                        "x_edge": g.edge_attr[e_idx].numpy().astype(np.float32),
                    }
                )

    for c in by_cat:
        rng.shuffle(by_cat[c])

    # Round-robin across attack categories so rare classes are represented
    selected = []
    cats = sorted(by_cat.keys())
    pos = {c: 0 for c in cats}
    while len(selected) < max_samples:
        added = False
        for c in cats:
            if pos[c] < len(by_cat[c]):
                selected.append(by_cat[c][pos[c]])
                pos[c] += 1
                added = True
                if len(selected) >= max_samples:
                    break
        if not added:
            break
    return selected


def sample_train_edges(graphs: list, max_benign: int = 1000, max_attack: int = 1000, seed: int = 42):
    """Collect a balanced sample of Train edge_attr rows for SHAP/LIME background stats."""
    rng = np.random.default_rng(seed)
    X_all = np.vstack([g.edge_attr.numpy() for g in graphs]).astype(np.float32)
    y_all = np.concatenate([g.y.numpy() for g in graphs])

    ben_idx = np.where(y_all == 0)[0]
    atk_idx = np.where(y_all == 1)[0]
    ben_pick = rng.choice(ben_idx, size=min(max_benign, len(ben_idx)), replace=False)
    atk_pick = rng.choice(atk_idx, size=min(max_attack, len(atk_idx)), replace=False)
    pick = np.concatenate([ben_pick, atk_pick])
    rng.shuffle(pick)
    return X_all[pick]


def make_edge_predict_fn(
    model: GNNClassifier,
    graph,
    edge_idx: int,
    device: torch.device,
    node_emb_cache: dict,
    graph_idx: int,
    chunk_size: int = 256,
):
    """Returns predict_prob(X_batch)->(B,) and predict_proba(X_batch)->(B,2) for one edge."""
    src_node = int(graph.edge_index[0, edge_idx].item())
    dst_node = int(graph.edge_index[1, edge_idx].item())

    if model.model_type == "gcn":
        if graph_idx not in node_emb_cache:
            with torch.no_grad():
                h = model.extract_embeddings(
                    graph.x.to(device), graph.edge_index.to(device)
                )
            node_emb_cache[graph_idx] = h
        h = node_emb_cache[graph_idx]
        ctx = torch.cat([h[src_node], h[dst_node]], dim=-1).unsqueeze(0)

        def predict_prob(X_np: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(X_np, dtype=np.float32))
            out = np.empty(len(arr), dtype=np.float32)
            with torch.no_grad():
                for i in range(0, len(arr), chunk_size):
                    xb = torch.from_numpy(arr[i : i + chunk_size]).to(device)
                    ctx_b = ctx.expand(xb.size(0), -1)
                    inp = torch.cat([ctx_b, xb], dim=-1)
                    out[i : i + xb.size(0)] = torch.sigmoid(
                        model.edge_mlp(inp).squeeze(-1)
                    ).cpu().numpy()
            return out
    else:
        # Exact 2-hop subgraph inference for GAT (edge_attr influences attention)
        subset, sub_ei, mapping, edge_mask = k_hop_subgraph(
            [src_node, dst_node],
            num_hops=2,
            edge_index=graph.edge_index,
            relabel_nodes=True,
        )
        orig_e_indices = torch.nonzero(edge_mask, as_tuple=False).squeeze(-1)
        matches = torch.nonzero(orig_e_indices == edge_idx, as_tuple=False)
        if matches.numel() > 0:
            sub_x = graph.x[subset].to(device)
            sub_ei = sub_ei.to(device)
            sub_ea = graph.edge_attr[edge_mask].to(device)
            local_e = int(matches[0].item())
        else:
            sub_x = graph.x.to(device)
            sub_ei = graph.edge_index.to(device)
            sub_ea = graph.edge_attr.to(device)
            local_e = edge_idx

        n_sub = sub_x.size(0)
        m_sub = sub_ei.size(1)
        d = sub_ea.size(1)
        gat_chunk = min(chunk_size, 16)

        def predict_prob(X_np: np.ndarray) -> np.ndarray:
            arr = np.atleast_2d(np.asarray(X_np, dtype=np.float32))
            out = np.empty(len(arr), dtype=np.float32)
            with torch.no_grad():
                for i in range(0, len(arr), gat_chunk):
                    xb = torch.from_numpy(arr[i : i + gat_chunk]).to(device)
                    b = xb.size(0)
                    base_ea = sub_ea.unsqueeze(0).expand(b, -1, -1).clone()
                    base_ea[:, local_e, :] = xb
                    ea_cat = base_ea.reshape(b * m_sub, d)

                    offsets = (torch.arange(b, device=device) * n_sub).view(b, 1, 1)
                    ei_cat = (sub_ei.unsqueeze(0) + offsets).permute(1, 0, 2).reshape(2, b * m_sub)
                    x_cat = sub_x.repeat(b, 1)

                    h = model.extract_embeddings(x_cat, ei_cat, ea_cat)
                    tgt = torch.arange(b, device=device) * m_sub + local_e
                    inp = torch.cat([h[ei_cat[0, tgt]], h[ei_cat[1, tgt]], ea_cat[tgt]], dim=-1)
                    out[i : i + b] = torch.sigmoid(model.edge_mlp(inp).squeeze(-1)).cpu().numpy()
            return out

    def predict_proba(X_np: np.ndarray) -> np.ndarray:
        p1 = predict_prob(X_np).astype(np.float64)
        if not np.all(np.isfinite(p1)):
            p1 = np.nan_to_num(p1, nan=0.5, posinf=1.0, neginf=0.0)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    return predict_prob, predict_proba


def explain_batch(
    samples: list[dict],
    graphs: list,
    model: GNNClassifier,
    device: torch.device,
    bg_centers: np.ndarray,
    lime_explainer: lime_tabular.LimeTabularExplainer,
    shap_nsamples: int,
    lime_nsamples: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(samples)
    d = bg_centers.shape[1]
    shap_mat = np.zeros((n, d), dtype=np.float32)
    lime_mat = np.zeros((n, d), dtype=np.float32)
    cache: dict = {}
    t0 = time.time()

    for i, s in enumerate(samples):
        g_idx = s["graph_idx"]
        e_idx = s["edge_idx"]
        x_edge = s["x_edge"]
        pred_prob, pred_proba = make_edge_predict_fn(
            model, graphs[g_idx], e_idx, device, cache, g_idx
        )

        # KernelSHAP
        k_exp = shap.KernelExplainer(pred_prob, bg_centers)
        sv = k_exp.shap_values(x_edge.reshape(1, -1), nsamples=shap_nsamples, silent=True)
        shap_mat[i] = np.asarray(sv, dtype=np.float32).reshape(d)

        # LIME
        l_exp = lime_explainer.explain_instance(
            x_edge.astype(np.float64),
            pred_proba,
            labels=(1,),
            num_features=d,
            num_samples=lime_nsamples,
        )
        for feat_i, weight in l_exp.local_exp[1]:
            lime_mat[i, int(feat_i)] = float(weight)

        if (i + 1) % 50 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            print(f"  [{label}] {i+1:3d}/{n} explained ({elapsed:.1f}s)", flush=True)

    return shap_mat, lime_mat


def top_k_set(phi: np.ndarray, k: int) -> set[int]:
    return set(np.argsort(np.abs(phi))[::-1][:k].tolist())


def jaccard_similarity(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mahalanobis_batch(phis: np.ndarray, mu: np.ndarray, inv_cov: np.ndarray) -> np.ndarray:
    diff = phis.astype(np.float64) - mu
    quad = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
    return np.sqrt(np.maximum(0.0, quad))


def fit_and_calibrate_profile(
    train_phis: np.ndarray,
    val_phis: np.ndarray,
    feature_names: list[str],
    top_k: int,
) -> dict:
    # Shrinkage covariance stays positive-definite even with rare one-hot columns
    lw = LedoitWolf(assume_centered=False).fit(train_phis.astype(np.float64))
    mu = lw.location_.astype(np.float64)
    cov = lw.covariance_.astype(np.float64)
    inv_cov = np.linalg.pinv(cov + 1e-8 * np.eye(cov.shape[0]))

    expected_top_k_idx = np.argsort(np.abs(mu))[::-1][:top_k].tolist()
    expected_top_k_set = set(expected_top_k_idx)

    val_dm = mahalanobis_batch(val_phis, mu, inv_cov)
    val_j = np.array([jaccard_similarity(top_k_set(p, top_k), expected_top_k_set) for p in val_phis])

    # Suggested thresholds from clean Val attack distribution (tunable in Step 5)
    suggested_delta_san = float(np.percentile(val_dm, 95))
    suggested_theta_j = float(max(0.10, round(float(np.percentile(val_j, 5)), 3)))

    return {
        "mu": mu.astype(np.float32),
        "cov": cov.astype(np.float32),
        "inv_cov": inv_cov.astype(np.float32),
        "shrinkage": float(lw.shrinkage_),
        "top_k": top_k,
        "top_k_indices": expected_top_k_idx,
        "top_k_names": [feature_names[idx] for idx in expected_top_k_idx],
        "val_dm_median": round(float(np.median(val_dm)), 4),
        "val_dm_p95": round(float(np.percentile(val_dm, 95)), 4),
        "val_dm_max": round(float(np.max(val_dm)), 4),
        "val_jaccard_median": round(float(np.median(val_j)), 4),
        "val_jaccard_p05": round(float(np.percentile(val_j, 5)), 4),
        "val_jaccard_min": round(float(np.min(val_j)), 4),
        "suggested_delta_san": round(suggested_delta_san, 4),
        "suggested_theta_j": suggested_theta_j,
    }


def main():
    parser = argparse.ArgumentParser(description="SHAP/LIME explanations & baseline profiling.")
    parser.add_argument("--model", choices=["gcn", "gat"], default="gcn")
    parser.add_argument("--n-baseline", type=int, default=200)
    parser.add_argument("--n-val", type=int, default=80)
    parser.add_argument("--n-test", type=int, default=60)
    parser.add_argument("--bg-clusters", type=int, default=20)
    parser.add_argument("--shap-nsamples", type=int, default=150)
    parser.add_argument("--lime-nsamples", type=int, default=400)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Step 3 [{args.model.upper()}] on {device}", flush=True)

    artifacts = joblib.load(DATA_DIR / "artifacts.joblib")
    feature_names = artifacts["feature_names"]
    attack_classes = artifacts["attack_classes"]

    model, _ = load_model(args.model, device)
    train_graphs = torch.load(DATA_DIR / "train_graphs.pt", map_location="cpu", weights_only=False)
    val_graphs = torch.load(DATA_DIR / "val_graphs.pt", map_location="cpu", weights_only=False)
    test_graphs = torch.load(DATA_DIR / "test_graphs.pt", map_location="cpu", weights_only=False)

    # 1. Background summaries from Train split only
    bg_pool = sample_train_edges(train_graphs, max_benign=1000, max_attack=1000, seed=args.seed)
    km = KMeans(n_clusters=args.bg_clusters, random_state=args.seed, n_init=10).fit(bg_pool)
    bg_centers = km.cluster_centers_.astype(np.float32)

    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=bg_pool.astype(np.float64),
        feature_names=feature_names,
        class_names=["benign", "attack"],
        mode="classification",
        discretize_continuous=False,
        random_state=args.seed,
    )

    # 2. Sample correctly flagged attacks across splits
    train_samples = collect_true_positive_attacks(model, train_graphs, device, args.n_baseline, args.seed)
    val_samples = collect_true_positive_attacks(model, val_graphs, device, args.n_val, args.seed + 1)
    test_samples = collect_true_positive_attacks(model, test_graphs, device, args.n_test, args.seed + 2)
    print(
        f"Selected true-positive attacks | train={len(train_samples)}, "
        f"val={len(val_samples)}, test={len(test_samples)}",
        flush=True,
    )

    # 3. Compute SHAP & LIME attributions
    tr_shap, tr_lime = explain_batch(
        train_samples, train_graphs, model, device, bg_centers, lime_explainer,
        args.shap_nsamples, args.lime_nsamples, "train-baseline"
    )
    va_shap, va_lime = explain_batch(
        val_samples, val_graphs, model, device, bg_centers, lime_explainer,
        args.shap_nsamples, args.lime_nsamples, "val-calibrate"
    )
    te_shap, te_lime = explain_batch(
        test_samples, test_graphs, model, device, bg_centers, lime_explainer,
        args.shap_nsamples, args.lime_nsamples, "test-clean"
    )

    # 4. Fit Ledoit-Wolf covariance baselines & calibrate clean thresholds
    shap_profile = fit_and_calibrate_profile(tr_shap, va_shap, feature_names, args.top_k)
    lime_profile = fit_and_calibrate_profile(tr_lime, va_lime, feature_names, args.top_k)

    # Per-attack-category mean SHAP profiles for analysis / dashboard insights
    tr_cats = np.array([s["y_cat"] for s in train_samples])
    per_cat_shap = {
        attack_classes[c]: tr_shap[tr_cats == c].mean(axis=0).astype(np.float32)
        for c in sorted(np.unique(tr_cats))
    }

    # Save baselines + clean test set for Steps 4 & 5
    base_path = OUT_DIR / f"{args.model}_baselines.joblib"
    joblib.dump(
        {
            "model_type": args.model,
            "threshold": model.threshold,
            "feature_names": feature_names,
            "attack_classes": attack_classes,
            "bg_centers": bg_centers,
            "lime_bg_pool": bg_pool,
            "shap": shap_profile,
            "lime": lime_profile,
            "per_cat_shap_mu": per_cat_shap,
            "config": vars(args),
        },
        base_path,
    )

    test_bundle_path = OUT_DIR / f"{args.model}_test_samples.joblib"
    joblib.dump(
        {
            "samples": test_samples,
            "shap_clean": te_shap,
            "lime_clean": te_lime,
        },
        test_bundle_path,
    )

    # Print summary + human-readable report
    summary = {
        "model": args.model,
        "baselines_path": str(base_path),
        "test_samples_path": str(test_bundle_path),
        "shap_top_k": shap_profile["top_k_names"],
        "shap_calibration": {k: v for k, v in shap_profile.items() if k.startswith(("val_", "suggested_", "shrinkage"))},
        "lime_top_k": lime_profile["top_k_names"],
        "lime_calibration": {k: v for k, v in lime_profile.items() if k.startswith(("val_", "suggested_", "shrinkage"))},
    }
    (OUT_DIR / f"{args.model}_step3_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== Baseline Summary ({args.model.upper()}) ===", flush=True)
    for name, prof in [("SHAP", shap_profile), ("LIME", lime_profile)]:
        print(f"\n{name} top-{args.top_k} attack drivers:", prof["top_k_names"])
        print(
            f"  Clean Val D_M: median={prof['val_dm_median']} | p95={prof['val_dm_p95']} | max={prof['val_dm_max']}"
        )
        print(
            f"  Clean Val Jaccard: median={prof['val_jaccard_median']} | p05={prof['val_jaccard_p05']} | min={prof['val_jaccard_min']}"
        )
        print(
            f"  Suggested thresholds -> delta_san={prof['suggested_delta_san']}, theta_J={prof['suggested_theta_j']}"
        )

    print(f"\nSaved baselines -> {base_path}")
    print(f"Saved clean test samples -> {test_bundle_path}")
    gc.collect()


if __name__ == "__main__":
    main()
