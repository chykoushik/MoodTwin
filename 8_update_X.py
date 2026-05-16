# imports
import os
import numpy as np
import pandas as pd

# paths
FEATURES_DIR = "dataset/features/features"
ANN_PATH     = "dataset/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv"
ANALYSIS     = "results/song_analysis.csv"
X_BASE       = "results/X.npy"
X_OUT        = "results/X_v3.npy"

# load
print("load")
X_base   = np.load(X_BASE).astype(np.float32)
analysis = pd.read_csv(ANALYSIS, index_col="song_id")
ann      = pd.read_csv(ANN_PATH)
ann.columns = ann.columns.str.strip()
ann["song_id"] = ann["song_id"].astype(int)

# get merged song order matching notebook
features_list = []
for fname in sorted(os.listdir(FEATURES_DIR)):
    if not fname.endswith(".csv"):
        continue
    features_list.append(int(fname.replace(".csv", "")))

features_ids = pd.DataFrame({"song_id": features_list})
merged_ids   = pd.merge(features_ids, ann[["song_id"]], on="song_id")["song_id"].tolist()

print(f"matched songs {len(merged_ids)}")

# mode and tempo
TEMPO_MAX = 250.0

mode_vec = np.array([
    1.0 if analysis.loc[sid, "mode"] == "major" else 0.0
    for sid in merged_ids
], dtype=np.float32).reshape(-1, 1)

tempo_vec = np.array([
    float(analysis.loc[sid, "tempo"]) / TEMPO_MAX
    for sid in merged_ids
], dtype=np.float32).reshape(-1, 1)

# combine
X_v3 = np.hstack([X_base, mode_vec, tempo_vec])
print(f"X_v3 shape {X_v3.shape}")

# save
np.save(X_OUT, X_v3)
print("saved")
print(X_OUT)