import gc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch_geometric.data import Data

RAW_DIR = Path("raw_data")
OUT_DIR = Path("processed")
OUT_DIR.mkdir(exist_ok=True)

DATA_PATH = RAW_DIR / "UNSW-NB15_1.csv"
FEATURES_PATH = RAW_DIR / "NUSW-NB15_features.xls"  # match your exact filename
DELTA_T = 10          # window size in seconds (report range: 5s-60s)
ACTIVE_MAX_WIN = 707  # keep attack-active windows (0..707) so Val & Test have attacks


def clean_str_col(
    s: pd.Series, fill: str = "none", replace_dash: bool = False, rename: dict | None = None
) -> pd.Series:
    uniq = s.dropna().unique()
    mapping = {}
    for v in uniq:
        cv = str(v).strip().lower()
        if replace_dash and cv == "-":
            cv = fill
        if rename and cv in rename:
            cv = rename[cv]
        mapping[v] = cv
    return s.map(mapping).fillna(fill).astype("category")


# 1. Load feature names (cp1252 handles smart quotes in the raw file)
features_df = pd.read_csv(FEATURES_PATH, encoding="cp1252")
col_names = (
    features_df["Name"]
    .astype(str)
    .str.strip()
    .str.replace(" ", "", regex=False)
    .str.lower()
    .tolist()
)

# Skip columns not used as node/edge features or window keys
unused_cols = {"sport", "dsport", "ltime"}
keep_cols = [c for c in col_names if c not in unused_cols]

print(f"Loading {DATA_PATH} ({len(keep_cols)} of {len(col_names)} cols)...", flush=True)
df = pd.read_csv(
    DATA_PATH,
    header=None,
    names=col_names,
    usecols=keep_cols,
    low_memory=True,
    dtype={"attack_cat": "object"},
)
print("Loaded shape:", df.shape, flush=True)

# 2. Drop malformed rows missing required graph/label fields (only copies if needed)
df["label"] = pd.to_numeric(df["label"], errors="coerce")
df["stime"] = pd.to_numeric(df["stime"], errors="coerce")
valid_mask = (
    df["srcip"].notna() & df["dstip"].notna() & df["stime"].notna() & df["label"].notna()
)
if not valid_mask.all():
    df = df.loc[valid_mask].reset_index(drop=True)
del valid_mask

n_rows = len(df)
print(f"Valid rows: {n_rows}. Encoding IPs, labels & categories...", flush=True)

# Factorize srcip & dstip into one shared int32 ID space and free raw strings
src_s = df.pop("srcip")
dst_s = df.pop("dstip")
uniq_raw = pd.unique(np.concatenate([src_s.to_numpy(), dst_s.to_numpy()]))
ip_map = {}
raw_to_id = {}
for v in uniq_raw:
    key = str(v).strip()
    if key not in ip_map:
        ip_map[key] = len(ip_map)
    raw_to_id[v] = ip_map[key]
src_global = src_s.map(raw_to_id).to_numpy(dtype=np.int32)
dst_global = dst_s.map(raw_to_id).to_numpy(dtype=np.int32)
del src_s, dst_s, uniq_raw, ip_map, raw_to_id

stimes = df.pop("stime").to_numpy(dtype=np.int64)
labels = df.pop("label").to_numpy(dtype=np.int8)

attack_cat_s = clean_str_col(
    df.pop("attack_cat"), fill="normal", rename={"backdoors": "backdoor"}
)
other_cats = sorted(c for c in attack_cat_s.cat.categories if c != "normal")
attack_classes = ["normal"] + other_cats
class_to_id = {name: i for i, name in enumerate(attack_classes)}
cat_code_to_id = np.array(
    [class_to_id[c] for c in attack_cat_s.cat.categories], dtype=np.int8
)
y_cats = cat_code_to_id[attack_cat_s.cat.codes.to_numpy()]
del attack_cat_s

cat_cols = ["proto", "state", "service"]
cat_df = pd.DataFrame(
    {
        col: clean_str_col(df.pop(col), fill="none", replace_dash=(col == "service"))
        for col in cat_cols
    }
)

# Pack remaining numeric columns into one float32 matrix and drop df
num_cols = list(df.columns)
X_num = np.empty((n_rows, len(num_cols)), dtype=np.float32)

print(f"Packing {len(num_cols)} numeric columns into float32 matrix...", flush=True)
for j, col in enumerate(num_cols):
    s = df.pop(col)
    if not pd.api.types.is_numeric_dtype(s):
        uniq = s.dropna().unique()
        num_map = {}
        for v in uniq:
            try:
                num_map[v] = float(str(v).strip())
            except ValueError:
                num_map[v] = np.nan
        X_num[:, j] = s.map(num_map).to_numpy(dtype=np.float32)
    else:
        X_num[:, j] = s.to_numpy(dtype=np.float32, na_value=np.nan)
    np.nan_to_num(X_num[:, j], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if col == "is_ftp_login":
        np.clip(X_num[:, j], 0.0, 1.0, out=X_num[:, j])

del df
gc.collect()

# 3. Compute window IDs & filter to the attack-active range (0..ACTIVE_MAX_WIN)
window_ids = ((stimes - stimes.min()) // DELTA_T).astype(np.int64)
active_mask = window_ids <= ACTIVE_MAX_WIN

src_global = src_global[active_mask]
dst_global = dst_global[active_mask]
stimes = stimes[active_mask]
labels = labels[active_mask]
y_cats = y_cats[active_mask]
cat_df = cat_df.iloc[active_mask].reset_index(drop=True)
X_num = X_num[active_mask]
window_ids = window_ids[active_mask]
del active_mask
gc.collect()

order = np.argsort(stimes, kind="mergesort")
unique_windows = np.unique(window_ids)
n_win = len(unique_windows)
print(
    f"Filtered span (win 0..{ACTIVE_MAX_WIN}): {stimes.min()} to {stimes.max()} | "
    f"{len(stimes)} flows across {n_win} active {DELTA_T}s windows",
    flush=True,
)
del stimes

# 4. Chronological 70 / 15 / 15 split by window (no lookahead leakage)
train_cut = unique_windows[max(1, int(0.70 * n_win))]
val_cut = unique_windows[max(2, min(n_win - 1, int(0.85 * n_win)))]
sorted_wids = window_ids[order]

train_idx = order[sorted_wids < train_cut]
val_idx = order[(sorted_wids >= train_cut) & (sorted_wids < val_cut)]
test_idx = order[sorted_wids >= val_cut]
del order, sorted_wids, unique_windows
gc.collect()

# 5. Fit scaler & encoder ONLY on training split
print("Fitting scaler and encoder on train split...", flush=True)
scaler = StandardScaler()
scaler.fit(X_num[train_idx])

encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="infrequent_if_exist",
    max_categories=10,
    dtype=np.float32,
)
encoder.fit(cat_df.iloc[train_idx])
feature_names = num_cols + encoder.get_feature_names_out(cat_cols).tolist()

joblib.dump(
    {
        "scaler": scaler,
        "encoder": encoder,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": feature_names,
        "attack_classes": attack_classes,
        "class_to_id": class_to_id,
        "delta_t": DELTA_T,
        "active_max_win": ACTIVE_MAX_WIN,
    },
    OUT_DIR / "artifacts.joblib",
)
print(f"Edge feature count: {len(feature_names)}", flush=True)
print(f"Attack classes ({len(attack_classes)}): {attack_classes}", flush=True)


# 6. Build and save one split at a time to keep peak RAM low
def build_and_save_split(name: str, idx: np.ndarray, out_path: Path) -> None:
    print(f"Building {name} split ({len(idx)} flows)...", flush=True)
    w_split = window_ids[idx]
    src_split = src_global[idx]
    dst_split = dst_global[idx]
    y_split = labels[idx]
    yc_split = y_cats[idx]

    X_num_s = scaler.transform(X_num[idx]).astype(np.float32, copy=False)
    X_cat_s = encoder.transform(cat_df.iloc[idx])
    X_feat = np.hstack([X_num_s, X_cat_s]).astype(np.float32, copy=False)
    del X_num_s, X_cat_s

    uniq_w, starts = np.unique(w_split, return_index=True)
    ends = np.append(starts[1:], len(idx))

    snapshots = []
    for wid, s, e in zip(uniq_w, starts, ends):
        endpoints = np.concatenate([src_split[s:e], dst_split[s:e]])
        uniq_nodes, inv = np.unique(endpoints, return_inverse=True)
        edge_index = torch.from_numpy(inv.reshape(2, -1).astype(np.int64, copy=False))
        num_nodes = len(uniq_nodes)

        in_deg = torch.bincount(edge_index[1], minlength=num_nodes).float()
        out_deg = torch.bincount(edge_index[0], minlength=num_nodes).float()
        x = torch.log1p(torch.stack([in_deg, out_deg, in_deg + out_deg], dim=1))

        edge_attr = torch.from_numpy(X_feat[s:e].copy())
        y = torch.from_numpy(y_split[s:e].astype(np.int64))
        y_cat = torch.from_numpy(yc_split[s:e].astype(np.int64))

        snapshots.append(
            Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                y_cat=y_cat,
                window_id=int(wid),
            )
        )

    del X_feat
    gc.collect()

    atk = int(y_split.sum(dtype=np.int64))
    pct = 100.0 * atk / max(len(idx), 1)
    torch.save(snapshots, out_path)
    print(
        f"{name:5s}: {len(snapshots):4d} graphs (win {uniq_w[0]}-{uniq_w[-1]}) | "
        f"{len(idx):6d} flows | {atk:5d} attacks ({pct:.2f}%) -> {out_path}",
        flush=True,
    )
    cls_counts = np.bincount(yc_split, minlength=len(attack_classes))
    present = ", ".join(
        f"{attack_classes[i]}:{c}" for i, c in enumerate(cls_counts) if c > 0
    )
    print(f"       classes: {present}", flush=True)
    if name == "Train" and snapshots:
        print("Sample graph:", snapshots[0], flush=True)
    del snapshots
    gc.collect()


build_and_save_split("Train", train_idx, OUT_DIR / "train_graphs.pt")
build_and_save_split("Val", val_idx, OUT_DIR / "val_graphs.pt")
build_and_save_split("Test", test_idx, OUT_DIR / "test_graphs.pt")
print("Done.", flush=True)
