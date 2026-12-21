# Robust X-IDS

**Adversarially Robust Framework for Explainable Intrusion Detection** — a 5-tier pipeline combining Graph Neural Networks (`GCN` / `GAT`) on time-windowed network flow graphs, post-hoc explanations (`KernelSHAP` and `LIME`), an inline attribution sanitization layer (Mahalanobis drift, Jaccard top-$k$ consistency, and randomized input smoothing), cryptographic `SHA-256` audit logging, and a real-time `FastAPI` + `WebSocket` SOC console.

---

## Architecture

1. **Graph Ingestion & Synthesis (`build_graphs.py`)** — Converts raw `UNSW-NB15` flow records into directed chronological 10-second PyTorch Geometric snapshots (`node_dim = 3` from `log1p` in/out/total degree; `edge_dim = 68` from 38 numeric + 30 one-hot categorical features).
2. **GNN Anomaly Detection (`train_gnn.py`)** — Edge-level binary classifiers (`0` = benign, `1` = malicious) using 2-layer `GCNConv` or `GATConv` (`4` heads, `concat=False`, `edge_dim=68`) paired with an edge MLP over `[h[src], h[dst], edge_attr]`. Threshold $\tau$ is tuned on the Validation split by Macro-F1 and frozen for Test.
3. **Post-Hoc Explainability & Baselines (`explain_and_baseline.py`)** — Explains flagged attacks using `KernelSHAP` (`KMeans` background) and `LimeTabularExplainer` (`discretize_continuous=False`). Fits `LedoitWolf` shrinkage covariance baselines $(\mu_c, \Sigma_c)$ and expected top-$k$ sets on Train true-positive attacks, calibrating initial drift bounds on clean Validation attacks.
4. **Adversarial Simulator & Sanitization Filter (`adversarial_eval.py`, `sanitizer.py`)** — Crafts bounded $\ell_\infty$ perturbations on 15 non-functional timing/volume/jitter/window fields (`dur`, `sbytes`, `dbytes`, `sload`, `dload`, `dwin`, `smeansz`, `dmeansz`, `sjit`, `djit`, `sintpkt`, `dintpkt`, `tcprtt`, `synack`, `ackdat`) while keeping the attack flagged. `SanitizationFilter` flags tampering when $D_M > \delta_{\text{san}}$ or $J < \theta_J$, applies Gaussian input smoothing, and projects drifted attributions back toward the baseline ellipsoid.
5. **Audit Logging & SOC Console (`app.py`, `static/index.html`)** — Signs each incident record with a canonical `SHA-256` digest bound to the model checkpoint hash and stores it immutably in SQLite (`reports/audit_log.db`). Workflow flags (`escalated`) live in a separate column so Tier-2 escalation does not break signature verification.

---

## Dataset & Chronological Split

Built from `UNSW-NB15_1.csv` (`700,001` rows, `49` raw columns; `46` loaded after excluding `sport`, `dsport`, and `ltime`). Because all `22,215` attacks in part 1 fall inside 10-second windows `3–707`, preprocessing filters to windows `0–707` (`186,995` flows across `706` active windows, timestamps `1421927377–1421934456`) and applies a strict chronological 70 / 15 / 15 split by window (scaler and encoder fit on Train only):

| Split | Windows | Graphs | Total Flows | Attacks (%) | Artifact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | `0–495` | 494 | 132,372 | 16,173 (12.22%) | `processed/train_graphs.pt` *(not tracked)* |
| **Val** | `496–601` | 106 | 28,495 | 3,665 (12.86%) | `processed/val_graphs.pt` *(not tracked)* |
| **Test** | `602–707` | 106 | 26,128 | 2,377 (9.10%) | `processed/test_graphs.pt` |

All 10 classes (`normal`, `analysis`, `backdoor`, `dos`, `exploits`, `fuzzers`, `generic`, `reconnaissance`, `shellcode`, `worms`) are present in every split:

* **Train:** `normal:116199`, `analysis:468`, `backdoor:511`, `dos:973`, `exploits:4131`, `fuzzers:4035`, `generic:4642`, `reconnaissance:1233`, `shellcode:160`, `worms:20`
* **Val:** `normal:24830`, `analysis:55`, `backdoor:10`, `dos:107`, `exploits:649`, `fuzzers:491`, `generic:2046`, `reconnaissance:274`, `shellcode:31`, `worms:2`
* **Test:** `normal:23751`, `analysis:3`, `backdoor:13`, `dos:87`, `exploits:629`, `fuzzers:525`, `generic:834`, `reconnaissance:252`, `shellcode:32`, `worms:2`

*(The raw CSVs and full Train/Val `.pt` files are excluded via `.gitignore`; `processed/test_graphs.pt` and `processed/artifacts.joblib` are included so the SOC console runs immediately after cloning.)*

---

## Results

### 1. GNN Edge Classification (CPU, `hidden_dim=64`, `dropout=0.2`, `batch_size=16`, `pos_weight=7.185`)

| Model | Val $\tau$ | Split | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **GCN** *(ep. 23)* | `0.82` | Val | 0.9697 | 0.8328 | 0.9566 | 0.9364 | 0.9911 | `[[24126, 704], [159, 3506]]` |
| **GCN** *(ep. 23)* | `0.82` | **Test** | **0.9860** | **0.8914** | **0.9630** | **0.9590** | **0.9966** | `[[23472, 279], [88, 2289]]` *(FPR: 1.17%)* |
| **GAT** *(ep. 16, 4 heads)* | `0.86` | Val | 0.9688 | 0.8307 | 0.9517 | 0.9345 | 0.9867 | `[[24119, 711], [177, 3488]]` |
| **GAT** *(ep. 16, 4 heads)* | `0.86` | **Test** | 0.9851 | 0.8883 | 0.9567 | 0.9565 | **0.9966** | `[[23465, 286], [103, 2274]]` *(FPR: 1.20%)* |

### 2. Baseline Attribution Drivers (GCN, `top_k=5`, `shap_nsamples=400`, `lime_nsamples=400`)

| Explainer | Expected Top-5 Drivers | Clean Val $D_M$ (med / p95 / max) | Clean Val Jaccard (med / p05 / min) | Active Thresholds |
| :--- | :--- | :---: | :---: | :--- |
| **SHAP** | `ct_state_ttl`, `dttl`, `sttl`, `ct_dst_sport_ltm`, `sintpkt` | `8.0708` / `14.9303` / `20.3017` | `0.4286` / `0.25` / `0.25` | $\delta_{\text{san}} = 14.9303$, $\theta_J = 0.25$ |
| **LIME** | `dttl`, `ct_state_ttl`, `sttl`, `state_eco`, `state_clo` | `8.5648` / `9.59` / `9.9943` | `1.0` / `0.6667` / `0.25` | $\delta_{\text{san}} = 9.59$, $\theta_J = 0.60$ |

*(LIME uses $\theta_J = 0.60$ instead of the rounded p05 value `0.667` to avoid false-flagging discrete `4/6 = 0.6667` clean matches.)*

### 3. Adversarial Tamper Detection & Sanitization (GCN, $\theta_J(\text{LIME}) = 0.60$)

| Explainer | Attack Setting | Kept Detected | Clean FPR | Adv TPR | Mean $D_M$ (clean $\to$ adv $\to$ san) | Mean Jaccard (clean $\to$ adv $\to$ san) | Latency (mean / max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SHAP** | White-box, `target=shap`, $\varepsilon=2.0$, $k=5$, $n=40$ *(saved)* | 100.0% | 7.5% | **85.0%** | `8.4886 → 25.1826 → 13.6099` | `0.4811 → 0.3071 → 0.4235` | `0.132 / 0.151 ms` |
| **LIME** | White-box, `target=shap`, $\varepsilon=2.0$, $k=5$, $n=40$ *(saved)* | 100.0% | 15.0% | 5.0% | `8.2976 → 7.6554 → 7.3478` | `0.8458 → 0.8222 → 0.8667` | `0.076 / 0.101 ms` |
| **SHAP** | White-box, `target=shap`, $\varepsilon=1.5$, $k=10$, $n=40$ | 100.0% | 7.5% | 72.5% | `8.1856 → 15.235 → 10.6853` | `0.2807 → 0.2021 → 0.2728` | `0.133 / 0.153 ms` |
| **LIME** | White-box, `target=shap`, $\varepsilon=1.5$, $k=10$, $n=40$ | 100.0% | 15.0% | 5.0% | `8.2976 → 7.7012 → 7.3936` | `0.795 → 0.7686 → 0.8159` | `0.078 / 0.105 ms` |
| **SHAP** | Black-box, `target=lime`, $\varepsilon=1.5$, $k=10$, $n=20$ *(saved)* | 100.0% | 10.0% | 30.0% | `8.3429 → 10.4047 → 9.2528` | `0.2871 → 0.3005 → 0.3336` | `0.205 / 0.733 ms` |
| **LIME** | Black-box, `target=lime`, $\varepsilon=1.5$, $k=10$, $n=20$ *(saved)* | 100.0% | 15.0% | 5.0% | `8.3624 → 7.7308 → 7.4232` | `0.795 → 0.8026 → 0.85` | `0.094 / 0.252 ms` |

**Key takeaway:** On the SHAP-targeted white-box run at $\varepsilon = 2.0$, tamper detection reached the 85% project target (`34/40`) with sanitization latency well under the 200 ms target (`0.132 ms` mean) while every perturbed flow remained detected (`40/40`). Under the non-functional feature constraint, neither the SHAP-targeted white-box attack nor the 12-query random black-box attack meaningfully shifted LIME (`5.0%` TPR), which continued anchoring on immutable TTL and connection-state features.

---

## Project Structure

```text
robust-x-ids/
├── app.py                        # FastAPI REST + WebSocket + SQLite SHA-256 backend
├── static/index.html             # Self-contained dark SOC console (7 tabs, SVG graphs)
├── build_graphs.py               # Low-memory UNSW-NB15 -> chronological PyG snapshots
├── check_attacks.py              # Utility to inspect attack distribution across windows
├── train_gnn.py                  # GCN & GAT edge classifier training and evaluation
├── explain_and_baseline.py       # KernelSHAP/LIME extraction & Ledoit-Wolf profiling
├── sanitizer.py                  # SanitizationFilter + canonical SHA-256 report signing
├── adversarial_eval.py           # White-box (Softplus PGD) & black-box evaluation harness
├── models/
│   ├── gcn_best.pt               # Saved GCN checkpoint (71 KB)
│   ├── gat_best.pt               # Saved GAT checkpoint (265 KB)
│   └── gnn_results.json          # Val/Test metrics and confusion matrices
├── baselines/
│   ├── gcn_baselines.joblib      # Calibrated GCN SHAP/LIME profiles (top_k=5)
│   ├── gcn_step3_summary.json    # Baseline calibration summary
│   └── gcn_test_samples.joblib   # Held-out clean Test attack pool
├── processed/
│   ├── artifacts.joblib          # Scaler, OneHotEncoder, feature names, class map
│   └── test_graphs.pt            # Held-out Test snapshots (windows 602-707, 7.8 MB)
└── reports/
    ├── gcn_white_defense_results.json
    ├── gcn_black_defense_results.json
    └── signed_sample_alert.json  # Precomputed SHA-256 signed tamper-flagged alert
```

---

## Quick Start (SOC Console)

> **Compatibility note:** Use **Python 3.12** and pin **`torch==2.15.0`** (CPU wheel). PyTorch `2.16.0` removed `torch.jit.script`, which `torch_geometric` still calls at import time (`AttributeError: module 'torch.jit' has no attribute 'script'`).

```bash
git clone git@github.com:arsenikov/robust-x-ids.git
cd robust-x-ids

python3.12 -m venv .venv
source .venv/bin/activate        # fish: source .venv/bin/activate.fish

pip install "torch==2.15.0" --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install torch_geometric numpy pandas scikit-learn joblib shap lime fastapi uvicorn websockets

uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`**.

### Dashboard Views
* **Overview** — KPI counters, host-flow graph snapshot, `D_M` / Jaccard threshold meters, raw vs. sanitized attribution bars, live queue, and SHA-256 verify/export/escalate controls.
* **Live Alerts** — Filterable ledger (`All`, `Tamper flagged`, `Verified`, `Escalated`).
* **Explanation Integrity** — Saved `GCN` vs. `GAT` metrics and white-box/black-box defense summaries.
* **Graph Explorer** — Directed SVG viewer across all 106 held-out 10-second Test windows.
* **Attack Simulator** — Run live clean, white-box, or black-box replays against `GCN` + `SHAP`/`LIME` and stream signed alerts over WebSocket.
* **Audit Log** — Verify canonical `SHA-256` signatures and model weight hashes across every persisted record, or download signed JSON reports.
* **Thresholds** — Live tuning of $\delta_{\text{san}}$, $\theta_J$, and Gaussian gradient masking.

### Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/overview`, `/api/alerts`, `/api/alerts/{alert_id}` | Dashboard KPIs, alert queue, and alert detail + subgraph |
| `GET` | `/api/alerts/{alert_id}/verify`, `/api/alerts/{alert_id}/export` | Recompute `SHA-256` & checkpoint match; download signed JSON |
| `POST` | `/api/alerts/{alert_id}/escalate` | Mark alert Tier-2 escalated without mutating signed JSON |
| `GET` | `/api/windows`, `/api/graph/{window_id}` | List Test windows and serialize directed host-flow subgraphs |
| `GET` | `/api/benchmarks` | Load saved GNN and defense evaluation JSON reports |
| `GET` / `POST` | `/api/thresholds` | Read or update active $\delta_{\text{san}}$, $\theta_J$, and masking settings |
| `POST` | `/api/simulate` | Execute live inference, XAI, sanitization, and audit signing |
| `WS` | `/ws` | Real-time broadcast channel for new alerts, escalations, and threshold edits |

---

## Reproducing the Full Pipeline (Optional)

Place `UNSW-NB15_1.csv` and `NUSW-NB15_features.xls` inside `raw_data/`, then run:

```bash
# 1. Build chronological 10s graph snapshots (windows 0-707)
python build_graphs.py

# 2. Train GCN and GAT edge classifiers
python train_gnn.py --model both

# 3. Extract SHAP/LIME attributions and calibrate Ledoit-Wolf baselines
python explain_and_baseline.py --model gcn --shap-nsamples 400 --top-k 5

# 4. Run white-box evaluation (target=shap, eps=2.0 -> 85.0% TPR)
python adversarial_eval.py --model gcn --mode white --target-explainer shap \
  --epsilon 2.0 --shap-nsamples 400 --n-samples 40 --theta-j-lime 0.60

# 5. Run black-box query-only evaluation (target=lime, eps=1.5)
python adversarial_eval.py --model gcn --mode black --target-explainer lime \
  --epsilon 1.5 --n-samples 20 --theta-j-lime 0.60
```

---

## Limitations & Notes

* **Dataset scope:** Trained and evaluated on `UNSW-NB15_1.csv` (windows `0–707`) rather than all four raw CSV parts; raw IP strings are anonymized to `Host #<id>` in the graph snapshots.
* **LIME black-box probe:** `LimeTabularExplainer` uses default global sampling (`sample_around_instance=False`), and the 15 modifiable fields do not overlap LIME's top-5/top-10 drivers, so the black-box evaluation reflects resistance to non-functional noise rather than an upper-bound attack on core drivers.
* **Single-worker runtime:** Run `uvicorn` with a single worker so in-memory thresholds, alert sequencing, and WebSocket broadcasts stay synchronized.

---

## License & Dataset Citation

* **Source Code:** Licensed under the **MIT License**.
* **UNSW-NB15 Dataset & Derived Artifacts:** The MIT License applies **only to the source code**, not to `UNSW-NB15` data or derived tensors such as `processed/test_graphs.pt` and `baselines/`. The UNSW-NB15 dataset is free for academic research with citation and requires author permission for commercial use:

> Moustafa, N., & Slay, J. (2015). *UNSW-NB15: a comprehensive data set for network intrusion detection systems.* Military Communications and Information Systems Conference (MilCIS), 2015.
