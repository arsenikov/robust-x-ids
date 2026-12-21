import argparse
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv

DATA_DIR = Path("processed")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


class GNNClassifier(nn.Module):
    """Edge-level binary anomaly detector (GCN or GAT) matching Phase I design."""

    def __init__(
        self,
        model_type: str,
        in_channels: int,
        edge_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        heads: int = 4,
    ):
        super().__init__()
        self.model_type = model_type.lower()
        self.in_channels = in_channels
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.heads = heads
        self.threshold = 0.50

        if self.model_type == "gcn":
            self.conv1 = GCNConv(in_channels, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
        elif self.model_type == "gat":
            # concat=False averages the 4 attention heads -> outputs hidden_dim
            self.conv1 = GATConv(
                in_channels,
                hidden_dim,
                heads=heads,
                concat=False,
                dropout=dropout,
                edge_dim=edge_dim,
                fill_value=0.0,
            )
            self.conv2 = GATConv(
                hidden_dim,
                hidden_dim,
                heads=heads,
                concat=False,
                dropout=dropout,
                edge_dim=edge_dim,
                fill_value=0.0,
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        # Edge classifier head takes [src_emb, dst_emb, edge_attr]
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def extract_embeddings(self, x, edge_index, edge_attr=None):
        if self.model_type == "gat":
            h = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.elu(self.conv2(h, edge_index, edge_attr=edge_attr))
        else:
            h = F.relu(self.conv1(x, edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = F.relu(self.conv2(h, edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(self, x, edge_index, edge_attr):
        h = self.extract_embeddings(x, edge_index, edge_attr)
        src, dst = edge_index
        edge_input = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        return self.edge_mlp(edge_input).squeeze(-1)

    @torch.no_grad()
    def predict_anomalies(self, x, edge_index, edge_attr, threshold: float | None = None):
        cutoff = self.threshold if threshold is None else threshold
        probs = torch.sigmoid(self.forward(x, edge_index, edge_attr))
        preds = (probs >= cutoff).long()
        return probs, preds


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, dict]:
    best_tau = 0.50
    best_metrics = None
    for tau in np.linspace(0.50, 0.99, 50):
        m = compute_metrics(y_true, probs, float(tau))
        if best_metrics is None or m["macro_f1"] > best_metrics["macro_f1"]:
            best_tau = float(tau)
            best_metrics = m
    return best_tau, best_metrics


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_y, all_p = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.edge_attr)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_p.append(probs)
        all_y.append(batch.y.cpu().numpy())
    return np.concatenate(all_y), np.concatenate(all_p)


def train_one_model(
    model_type: str,
    train_graphs: list,
    val_graphs: list,
    test_graphs: list,
    in_channels: int,
    edge_dim: int,
    pos_weight_val: float,
    args,
    device: torch.device,
) -> dict:
    print(f"\n=== Training {model_type.upper()} ===", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=args.batch_size, shuffle=False)

    model = GNNClassifier(
        model_type=model_type,
        in_channels=in_channels,
        edge_dim=edge_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        heads=args.heads,
    ).to(device)

    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_tau = 0.50
    best_val_metrics = None
    best_state = None
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_edges = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch.x, batch.edge_index, batch.edge_attr)
            loss = criterion(logits, batch.y.float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            n_e = batch.y.numel()
            total_loss += float(loss.item()) * n_e
            total_edges += n_e

        avg_loss = total_loss / max(total_edges, 1)
        val_y, val_p = predict_loader(model, val_loader, device)
        tau, val_m = find_best_threshold(val_y, val_p)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_auc={val_m['roc_auc']:.4f} | tau={tau:.2f} | "
            f"val_f1={val_m['macro_f1']:.4f} | P={val_m['precision']:.4f} | R={val_m['recall']:.4f}",
            flush=True,
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_tau = tau
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (no val Macro-F1 gain for {args.patience} epochs).", flush=True)
                break

    model.load_state_dict(best_state)
    model.threshold = best_tau

    test_y, test_p = predict_loader(model, test_loader, device)
    test_metrics = compute_metrics(test_y, test_p, best_tau)

    ckpt_path = MODEL_DIR / f"{model_type}_best.pt"
    torch.save(
        {
            "model_type": model_type,
            "state_dict": best_state,
            "in_channels": in_channels,
            "edge_dim": edge_dim,
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "heads": args.heads,
            "threshold": best_tau,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
        },
        ckpt_path,
    )

    print(f"\n[{model_type.upper()} Best Saved -> {ckpt_path}]", flush=True)
    print(f"  Val  (tau={best_tau:.2f}): {best_val_metrics}", flush=True)
    print(f"  Test (tau={best_tau:.2f}): {test_metrics}", flush=True)

    result = {
        "checkpoint": str(ckpt_path),
        "threshold": round(best_tau, 4),
        "val": best_val_metrics,
        "test": test_metrics,
    }
    del model, optimizer, train_loader, val_loader, test_loader
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description="Train GCN and GAT edge classifiers.")
    parser.add_argument("--model", choices=["gcn", "gat", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    artifacts = joblib.load(DATA_DIR / "artifacts.joblib")
    train_graphs = torch.load(DATA_DIR / "train_graphs.pt", map_location="cpu", weights_only=False)
    val_graphs = torch.load(DATA_DIR / "val_graphs.pt", map_location="cpu", weights_only=False)
    test_graphs = torch.load(DATA_DIR / "test_graphs.pt", map_location="cpu", weights_only=False)

    in_channels = int(train_graphs[0].x.size(1))
    edge_dim = int(train_graphs[0].edge_attr.size(1))
    n_pos = sum(int(g.y.sum().item()) for g in train_graphs)
    n_tot = sum(int(g.y.numel()) for g in train_graphs)
    n_neg = n_tot - n_pos
    pos_weight_val = n_neg / max(n_pos, 1)

    print(
        f"Loaded splits | node_dim={in_channels}, edge_dim={edge_dim}, "
        f"features={len(artifacts['feature_names'])}, pos_weight={pos_weight_val:.3f}",
        flush=True,
    )

    results_path = MODEL_DIR / "gnn_results.json"
    all_results = {}
    if results_path.exists():
        all_results = json.loads(results_path.read_text())

    models_to_run = ["gcn", "gat"] if args.model == "both" else [args.model]
    for m_type in models_to_run:
        all_results[m_type] = train_one_model(
            m_type,
            train_graphs,
            val_graphs,
            test_graphs,
            in_channels,
            edge_dim,
            pos_weight_val,
            args,
            device,
        )
        results_path.write_text(json.dumps(all_results, indent=2))

    print(f"\nSaved summary -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
