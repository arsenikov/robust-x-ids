import joblib
import torch

artifacts = joblib.load("processed/artifacts.joblib")
classes = artifacts["attack_classes"]

graphs = torch.load("processed/train_graphs.pt", map_location="cpu", weights_only=False)
n = len(graphs)
atk_wids = [g.window_id for g in graphs if int(g.y.sum()) > 0]
print(f"Graphs with attacks: {len(atk_wids)} / {n} (window_id {min(atk_wids)} to {max(atk_wids)})")

print("\nBy decile across train_graphs.pt:")
for i in range(10):
    chunk = graphs[i * n // 10 : (i + 1) * n // 10]
    flows = sum(g.y.numel() for g in chunk)
    atks = sum(int(g.y.sum()) for g in chunk)
    print(f"  Decile {i+1:2d} (win {chunk[0].window_id:4d}-{chunk[-1].window_id:4d}): {flows:6d} flows | {atks:5d} attacks ({100*atks/max(flows,1):5.2f}%)")

counts = torch.zeros(len(classes), dtype=torch.long)
for g in graphs:
    counts += torch.bincount(g.y_cat, minlength=len(classes))

print("\nClass counts:")
for name, c in zip(classes, counts.tolist()):
    print(f"  {name:15s}: {c:6d}")
