import asyncio
import hashlib
import json
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from lime import lime_tabular
from pydantic import BaseModel, Field

from adversarial_eval import AdversarialSimulator, make_proba_fn, run_lime, run_shap
from explain_and_baseline import load_model, make_edge_predict_fn
from sanitizer import SanitizationFilter, file_sha256, sign_incident_record

DATA_DIR = Path("processed")
MODEL_DIR = Path("models")
BASE_DIR = Path("baselines")
REPORT_DIR = Path("reports")
STATIC_DIR = Path("static")
REPORT_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

AUDIT_DB_PATH = REPORT_DIR / "audit_log.db"
MODEL_TYPE = "gcn"
DEFAULT_LIME_THETA_J = 0.60


def compute_payload_sha256(record: dict) -> str:
    payload = {k: v for k, v in record.items() if k != "sha256_signature"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def init_db() -> None:
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                window_id INTEGER NOT NULL,
                edge_idx INTEGER NOT NULL,
                attack_class TEXT NOT NULL,
                anomaly_prob REAL NOT NULL,
                explainer TEXT NOT NULL,
                status TEXT NOT NULL,
                is_tampered INTEGER NOT NULL,
                d_m REAL NOT NULL,
                delta_san REAL NOT NULL,
                jaccard REAL NOT NULL,
                theta_j REAL NOT NULL,
                sha256_signature TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'live',
                escalated INTEGER NOT NULL DEFAULT 0,
                record_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def insert_alert(record: dict, source: str = "live") -> None:
    metrics = record["metrics"]
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO alerts (
                alert_id, created_at, window_id, edge_idx, attack_class,
                anomaly_prob, explainer, status, is_tampered, d_m, delta_san,
                jaccard, theta_j, sha256_signature, source, escalated, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                record["alert_id"],
                record["timestamp_utc"],
                int(record["window_id"]),
                int(record["edge_idx"]),
                record["attack_class"],
                float(record["anomaly_prob"]),
                record["explainer"],
                record["status"],
                1 if record["is_tampered"] else 0,
                float(metrics["d_m"]),
                float(metrics["delta_san"]),
                float(metrics["jaccard"]),
                float(metrics["theta_j"]),
                record["sha256_signature"],
                source,
                json.dumps(record),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_alert_rows() -> list[dict]:
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT alert_id, created_at, window_id, edge_idx, attack_class,
                   anomaly_prob, explainer, status, is_tampered, d_m, delta_san,
                   jaccard, theta_j, sha256_signature, source, escalated
            FROM alerts
            ORDER BY rowid DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def fetch_alert_full(alert_id: str) -> dict | None:
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT escalated, source, record_json FROM alerts WHERE alert_id = ?",
            (alert_id,),
        ).fetchone()
        if row is None:
            return None
        record = json.loads(row["record_json"])
        return {
            "record": record,
            "escalated": bool(row["escalated"]),
            "source": row["source"],
        }
    finally:
        conn.close()


def set_alert_escalated(alert_id: str) -> bool:
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    try:
        cur = conn.execute("UPDATE alerts SET escalated = 1 WHERE alert_id = ?", (alert_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def next_alert_seq() -> int:
    conn = sqlite3.connect(AUDIT_DB_PATH, timeout=10.0)
    try:
        rows = conn.execute("SELECT alert_id FROM alerts").fetchall()
        max_num = 1000
        for (aid,) in rows:
            parts = str(aid).split("-")
            if len(parts) == 2 and parts[1].isdigit():
                max_num = max(max_num, int(parts[1]))
        return max_num + 1
    finally:
        conn.close()


class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, message: dict) -> None:
        dead = []
        payload = json.dumps(message)
        for ws in self.active:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


class SimulateRequest(BaseModel):
    sample_index: int | None = Field(default=None, ge=0)
    explainer: Literal["SHAP", "LIME"] = "SHAP"
    attack_mode: Literal["clean", "white", "black"] = "white"
    epsilon: float = Field(default=2.0, ge=0.1, le=3.5)
    shap_nsamples: int = Field(default=250, ge=50, le=600)
    lime_nsamples: int = Field(default=400, ge=100, le=800)


class ThresholdUpdateRequest(BaseModel):
    explainer: Literal["SHAP", "LIME"]
    delta_san: float = Field(gt=0.1, le=100.0)
    theta_j: float = Field(ge=0.0, le=1.0)
    masking_enabled: bool = True


state: dict = {}
compute_lock = threading.Lock()
ws_manager = ConnectionManager()


def get_thresholds() -> dict:
    out = {}
    for name in ("SHAP", "LIME"):
        s = state["sanitizers"][name]
        out[name] = {
            "delta_san": round(float(s.delta_san), 4),
            "theta_j": round(float(s.theta_j), 4),
            "masking_enabled": bool(s.masking_enabled),
            "smooth_sigma": float(s.smooth_sigma),
            "smooth_samples": int(s.smooth_samples),
            "top_k": int(s.top_k),
            "expected_top_k_names": list(s.expected_top_k_names),
        }
    return out


def compute_stats() -> dict:
    rows = list_alert_rows()
    tamper_count = sum(1 for r in rows if r["is_tampered"])
    verified_count = sum(1 for r in rows if not r["is_tampered"])
    escalated_count = sum(1 for r in rows if r["escalated"])
    live_runs = sum(1 for r in rows if r["source"] == "live")
    return {
        "model_type": MODEL_TYPE.upper(),
        "model_threshold": round(float(state["model"].threshold), 4),
        "weights_sha256": state["weights_sha256"],
        "flows_ingested": int(state["base_test_flows"]) + live_runs,
        "test_windows": len(state["test_graphs"]),
        "test_sample_pool": len(state["samples"]),
        "anomalies_flagged": len(rows),
        "tamper_alerts": tamper_count,
        "verified_explanations": verified_count,
        "escalated_alerts": escalated_count,
        "live_replays": live_runs,
        "active_thresholds": get_thresholds(),
    }


def serialize_window_subgraph(
    window_id: int, highlight_edge_idx: int | None = None, max_edges: int = 60
) -> dict:
    g_idx = state["window_to_gidx"].get(int(window_id))
    if g_idx is None:
        raise HTTPException(status_code=404, detail=f"Window {window_id} not found in test split.")

    g = state["test_graphs"][g_idx]
    ei = g.edge_index.numpy()
    ys = g.y.numpy()
    ycats = g.y_cat.numpy()
    attack_classes = state["attack_classes"]
    total_edges = ei.shape[1]

    # Map any persisted alerts in this window onto edge indices
    alert_edge_status: dict[int, dict] = {}
    for row in list_alert_rows():
        if int(row["window_id"]) == int(window_id):
            e_i = int(row["edge_idx"])
            if e_i not in alert_edge_status:
                alert_edge_status[e_i] = {
                    "alert_id": row["alert_id"],
                    "status": "tamper" if row["is_tampered"] else "verified",
                }

    # Keep highlighted edge + its neighborhood + attacks + context edges within cap
    chosen: list[int] = []
    chosen_set: set[int] = set()

    def add_edge(idx: int):
        if 0 <= idx < total_edges and idx not in chosen_set and len(chosen) < max_edges:
            chosen.append(idx)
            chosen_set.add(idx)

    if highlight_edge_idx is not None:
        add_edge(int(highlight_edge_idx))
        h_src = int(ei[0, highlight_edge_idx])
        h_dst = int(ei[1, highlight_edge_idx])
        neighbors = np.where((ei[0] == h_src) | (ei[1] == h_src) | (ei[0] == h_dst) | (ei[1] == h_dst))[0]
        for idx in neighbors:
            if int(ys[idx]) == 1:
                add_edge(int(idx))
        for idx in neighbors:
            add_edge(int(idx))

    for e_i in alert_edge_status:
        add_edge(e_i)
    for idx in np.where(ys == 1)[0]:
        add_edge(int(idx))
    for idx in range(total_edges):
        add_edge(idx)

    node_ids = sorted({int(ei[0, i]) for i in chosen} | {int(ei[1, i]) for i in chosen})
    node_degree: dict[int, int] = {nid: 0 for nid in node_ids}
    edges_out = []
    for i in chosen:
        s = int(ei[0, i])
        t = int(ei[1, i])
        node_degree[s] += 1
        node_degree[t] += 1
        info = alert_edge_status.get(i)
        if info:
            kind = info["status"]
            alert_ref = info["alert_id"]
        elif int(ys[i]) == 1:
            kind = "attack"
            alert_ref = None
        else:
            kind = "benign"
            alert_ref = None
        edges_out.append(
            {
                "edge_idx": int(i),
                "source": s,
                "target": t,
                "label": int(ys[i]),
                "attack_class": attack_classes[int(ycats[i])],
                "kind": kind,
                "alert_id": alert_ref,
                "selected": highlight_edge_idx is not None and int(i) == int(highlight_edge_idx),
            }
        )

    focus_nodes = set()
    if highlight_edge_idx is not None and 0 <= int(highlight_edge_idx) < total_edges:
        focus_nodes = {int(ei[0, highlight_edge_idx]), int(ei[1, highlight_edge_idx])}

    nodes_out = [
        {
            "id": nid,
            "label": f"Host #{nid}",
            "degree": node_degree[nid],
            "focused": nid in focus_nodes,
        }
        for nid in node_ids
    ]

    return {
        "window_id": int(window_id),
        "total_flows": int(total_edges),
        "total_attacks": int(ys.sum()),
        "shown_edges": len(edges_out),
        "nodes": nodes_out,
        "edges": edges_out,
    }


def run_simulation_sync(req: SimulateRequest) -> dict:
    with compute_lock:
        samples = state["samples"]
        if req.sample_index is None:
            idx = state["cursor"] % len(samples)
            state["cursor"] += 1
        else:
            idx = req.sample_index % len(samples)

        s = samples[idx]
        g_idx = int(s["graph_idx"])
        e_idx = int(s["edge_idx"])
        x_edge = np.asarray(s["x_edge"], dtype=np.float32)

        model = state["model"]
        graph = state["test_graphs"][g_idx]
        device = state["device"]
        feature_names = state["feature_names"]
        attack_classes = state["attack_classes"]
        bg_centers = state["bg_centers"]
        lime_explainer = state["lime_explainer"]
        cache = state["emb_cache"]
        d = len(feature_names)

        pred_prob, _ = make_edge_predict_fn(model, graph, e_idx, device, cache, g_idx)
        pred_proba_safe = make_proba_fn(pred_prob)

        san = state["sanitizers"][req.explainer]
        if req.attack_mode == "clean":
            x_in = x_edge
            p_in = float(pred_prob(x_edge.reshape(1, -1))[0])
        else:
            target_key = "shap" if req.explainer == "SHAP" else "lime"
            sim = AdversarialSimulator(
                model=model,
                feature_names=feature_names,
                num_cols=state["num_cols"],
                bg_mean=state["bg_mean"],
                true_top_k_idx=list(state["baselines"][target_key]["top_k_indices"]),
                epsilon=req.epsilon,
                attack_mode=req.attack_mode,
                device=device,
                seed=42 + state["next_seq"],
            )
            if req.attack_mode == "white":
                x_in, p_in = sim.craft_perturbation(
                    "white",
                    graph=graph,
                    edge_idx=e_idx,
                    x_edge=x_edge,
                    node_emb_cache=cache,
                    graph_idx=g_idx,
                )
            else:
                x_in, p_in = sim.craft_perturbation(
                    "black",
                    pred_prob=pred_prob,
                    pred_proba=pred_proba_safe,
                    lime_explainer=lime_explainer,
                    sanitizer=state["sanitizers"]["LIME"],
                    x_edge=x_edge,
                )

        if req.explainer == "SHAP":
            raw_phi = run_shap(pred_prob, bg_centers, x_in, req.shap_nsamples)
            if san.masking_enabled:
                masked_fn = san.apply_gradient_mask(pred_prob)
                smooth_phi = run_shap(masked_fn, bg_centers, x_in, req.shap_nsamples)
            else:
                smooth_phi = None
        else:
            raw_phi = run_lime(lime_explainer, pred_proba_safe, x_in, d, req.lime_nsamples)
            if san.masking_enabled:
                masked_prob = san.apply_gradient_mask(pred_prob)
                smooth_phi = run_lime(
                    lime_explainer, make_proba_fn(masked_prob), x_in, d, req.lime_nsamples
                )
            else:
                smooth_phi = None

        san_res = san.inspect_and_sanitize(raw_phi, smoothed_phi=smooth_phi)
        alert_id = f"A-{state['next_seq']}"
        state["next_seq"] += 1

        record = sign_incident_record(
            alert_id=alert_id,
            model_type=MODEL_TYPE,
            weights_sha256=state["weights_sha256"],
            window_id=s["window_id"],
            edge_idx=e_idx,
            attack_class=attack_classes[int(s["y_cat"])],
            prob=p_in,
            explainer_name=req.explainer,
            feature_names=feature_names,
            san_result=san_res,
        )
        insert_alert(record, source="live")
        subgraph = serialize_window_subgraph(int(s["window_id"]), e_idx)

        return {
            "alert_id": alert_id,
            "sample_index": idx,
            "attack_mode": req.attack_mode,
            "epsilon": req.epsilon if req.attack_mode != "clean" else 0.0,
            "record": record,
            "escalated": False,
            "source": "live",
            "subgraph": subgraph,
            "stats": compute_stats(),
        }


def load_json_if_exists(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    artifacts = joblib.load(DATA_DIR / "artifacts.joblib")
    baselines = joblib.load(BASE_DIR / f"{MODEL_TYPE}_baselines.joblib")
    test_bundle = joblib.load(BASE_DIR / f"{MODEL_TYPE}_test_samples.joblib")
    test_graphs = torch.load(DATA_DIR / "test_graphs.pt", map_location="cpu", weights_only=False)

    ckpt_path = MODEL_DIR / f"{MODEL_TYPE}_best.pt"
    weights_hash = file_sha256(ckpt_path)
    model, _ = load_model(MODEL_TYPE, device)

    feature_names = baselines["feature_names"]
    n_num = len(artifacts["num_cols"])

    lime_explainer = lime_tabular.LimeTabularExplainer(
        training_data=baselines["lime_bg_pool"].astype(np.float64),
        feature_names=feature_names,
        class_names=["benign", "attack"],
        mode="classification",
        discretize_continuous=False,
        random_state=42,
    )

    state.update(
        {
            "device": device,
            "model": model,
            "weights_sha256": weights_hash,
            "baselines": baselines,
            "num_cols": artifacts["num_cols"],
            "feature_names": feature_names,
            "attack_classes": baselines["attack_classes"],
            "bg_centers": baselines["bg_centers"],
            "bg_mean": baselines["bg_centers"].mean(axis=0),
            "lime_explainer": lime_explainer,
            "test_graphs": test_graphs,
            "window_to_gidx": {int(g.window_id): i for i, g in enumerate(test_graphs)},
            "base_test_flows": sum(int(g.y.numel()) for g in test_graphs),
            "samples": test_bundle["samples"],
            "emb_cache": {},
            "cursor": 0,
            "sanitizers": {
                "SHAP": SanitizationFilter(
                    baselines["shap"], masking_enabled=True, n_numeric=n_num, seed=42
                ),
                "LIME": SanitizationFilter(
                    baselines["lime"],
                    theta_j=DEFAULT_LIME_THETA_J,
                    masking_enabled=True,
                    n_numeric=n_num,
                    seed=43,
                ),
            },
        }
    )

    # Seed the precomputed signed sample alert once if audit ledger is empty
    sample_alert_path = REPORT_DIR / "signed_sample_alert.json"
    if not list_alert_rows() and sample_alert_path.exists():
        seeded = json.loads(sample_alert_path.read_text())
        if "sha256_signature" in seeded:
            insert_alert(seeded, source="precomputed")

    state["next_seq"] = next_alert_seq()
    yield
    state.clear()


app = FastAPI(title="Robust X-IDS SOC Console", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
async def api_overview():
    alerts = list_alert_rows()
    latest = fetch_alert_full(alerts[0]["alert_id"]) if alerts else None
    subgraph = None
    if latest:
        rec = latest["record"]
        if int(rec["window_id"]) in state["window_to_gidx"]:
            subgraph = serialize_window_subgraph(int(rec["window_id"]), int(rec["edge_idx"]))
    elif state["test_graphs"]:
        first_w = int(state["test_graphs"][0].window_id)
        subgraph = serialize_window_subgraph(first_w)

    return {
        "stats": compute_stats(),
        "alerts": alerts,
        "selected": latest,
        "subgraph": subgraph,
    }


@app.get("/api/alerts")
async def api_alerts():
    return {"alerts": list_alert_rows(), "stats": compute_stats()}


@app.get("/api/alerts/{alert_id}")
async def api_alert_detail(alert_id: str):
    item = fetch_alert_full(alert_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    rec = item["record"]
    subgraph = None
    if int(rec["window_id"]) in state["window_to_gidx"]:
        subgraph = serialize_window_subgraph(int(rec["window_id"]), int(rec["edge_idx"]))
    return {**item, "subgraph": subgraph}


@app.get("/api/alerts/{alert_id}/verify")
async def api_verify_alert(alert_id: str):
    item = fetch_alert_full(alert_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    rec = item["record"]
    stored_sig = rec.get("sha256_signature", "")
    computed_sig = compute_payload_sha256(rec)
    current_w = file_sha256(MODEL_DIR / f"{MODEL_TYPE}_best.pt")
    stored_w = rec.get("weights_sha256", "")
    return {
        "alert_id": alert_id,
        "signature_valid": stored_sig == computed_sig,
        "stored_sha256": stored_sig,
        "computed_sha256": computed_sig,
        "weights_match": stored_w == current_w,
        "stored_weights_sha256": stored_w,
        "current_weights_sha256": current_w,
    }


@app.get("/api/alerts/{alert_id}/export")
async def api_export_alert(alert_id: str):
    item = fetch_alert_full(alert_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    return JSONResponse(
        content=item["record"],
        headers={"Content-Disposition": f'attachment; filename="{alert_id}_signed_report.json"'},
    )


@app.post("/api/alerts/{alert_id}/escalate")
async def api_escalate_alert(alert_id: str):
    if not set_alert_escalated(alert_id):
        raise HTTPException(status_code=404, detail="Alert not found.")
    payload = {"type": "alert_escalated", "alert_id": alert_id, "stats": compute_stats()}
    await ws_manager.broadcast(payload)
    return {"ok": True, "alert_id": alert_id, "stats": payload["stats"]}


@app.get("/api/windows")
async def api_windows():
    out = []
    for g in state["test_graphs"]:
        out.append(
            {
                "window_id": int(g.window_id),
                "flows": int(g.y.numel()),
                "attacks": int(g.y.sum().item()),
            }
        )
    return {"windows": out}


@app.get("/api/graph/{window_id}")
async def api_graph(window_id: int, edge_idx: int | None = None):
    return serialize_window_subgraph(window_id, edge_idx)


@app.get("/api/benchmarks")
async def api_benchmarks():
    return {
        "gnn_results": load_json_if_exists(MODEL_DIR / "gnn_results.json"),
        "defense_white": load_json_if_exists(REPORT_DIR / f"{MODEL_TYPE}_white_defense_results.json"),
        "defense_black": load_json_if_exists(REPORT_DIR / f"{MODEL_TYPE}_black_defense_results.json"),
    }


@app.get("/api/thresholds")
async def api_get_thresholds():
    return {"thresholds": get_thresholds()}


@app.post("/api/thresholds")
async def api_update_thresholds(req: ThresholdUpdateRequest):
    with compute_lock:
        san = state["sanitizers"][req.explainer]
        san.delta_san = float(req.delta_san)
        san.theta_j = float(req.theta_j)
        san.masking_enabled = bool(req.masking_enabled)
    thresholds = get_thresholds()
    await ws_manager.broadcast({"type": "thresholds_updated", "thresholds": thresholds})
    return {"ok": True, "thresholds": thresholds}


@app.post("/api/simulate")
async def api_simulate(req: SimulateRequest):
    result = await asyncio.to_thread(run_simulation_sync, req)
    await ws_manager.broadcast(
        {
            "type": "new_alert",
            "alert_id": result["alert_id"],
            "record": result["record"],
            "subgraph": result["subgraph"],
            "stats": result["stats"],
        }
    )
    return result


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws_manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
