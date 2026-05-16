# imports
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# load base features
print("load")
X_base    = np.load("results/X.npy").astype(np.float32)
y_valence = np.load("results/y_valence.npy").astype(np.float32)
y_arousal = np.load("results/y_arousal.npy").astype(np.float32)

y_valence = np.clip(y_valence, -1, 1)
y_arousal = np.clip(y_arousal, -1, 1)

# load song analysis for mode and tempo
print("add mode and tempo")
analysis = pd.read_csv("results/song_analysis.csv", index_col="song_id")

# load song order from features dir
features_dir = "dataset/features/features"
all_song_ids = sorted([
    int(f.replace(".csv", ""))
    for f in os.listdir(features_dir)
    if f.endswith(".csv")
])

# load annotations to find which songs survived the merge
ann_path = "dataset/DEAM_Annotations/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv"
ann = pd.read_csv(ann_path)
ann.columns = ann.columns.str.strip()
ann["song_id"] = ann["song_id"].astype(int)

# replicate the notebook merge to get the exact 1744 song ids in order
features_list = []
for fname in sorted(os.listdir(features_dir)):
    if not fname.endswith(".csv"):
        continue
    sid = int(fname.replace(".csv", ""))
    features_list.append(sid)

features_ids = pd.DataFrame({"song_id": features_list})
merged_ids   = pd.merge(features_ids, ann[["song_id"]], on="song_id")["song_id"].tolist()

print(f"matched songs {len(merged_ids)}")

TEMPO_MAX = 250.0
mode_vec = np.array([
    1.0 if analysis.loc[sid, "mode"] == "major" else 0.0
    for sid in merged_ids
], dtype=np.float32).reshape(-1, 1)

tempo_vec = np.array([
    float(analysis.loc[sid, "tempo"]) / TEMPO_MAX
    for sid in merged_ids
], dtype=np.float32).reshape(-1, 1)

X = np.hstack([X_base, mode_vec, tempo_vec])
print(f"X shape {X.shape}")

# personas
print("personas")

def make_personas(n_songs, n_personas=8, seed=42):
    rng   = np.random.default_rng(seed)
    total = n_songs * n_personas

    expertise     = rng.uniform(0, 1, total)
    openness      = rng.uniform(0, 1, total)
    empathy       = rng.uniform(0, 1, total)
    age_group     = rng.integers(0, 5, total)
    depression    = rng.choice([0.0, 0.33, 0.66, 1.0], total, p=[0.45, 0.30, 0.18, 0.07])
    acculturation = rng.uniform(0, 1, total)
    mood          = rng.uniform(-1, 1, total)
    # 8th dimension motor impairment
    # weighted realistic parkinson population
    # most people have no parkinson so 0 is most common
    motor         = rng.choice([0.0, 0.1, 0.2, 0.37, 0.65, 1.0], total,
                               p=[0.70, 0.10, 0.08, 0.06, 0.04, 0.02])

    P = np.column_stack([
        expertise,
        openness,
        empathy,
        age_group,
        depression,
        acculturation,
        mood,
        motor
    ]).astype(np.float32)

    return P

def adjust_labels(base_v, base_a, P):
    expertise     = P[:, 0]
    openness      = P[:, 1]
    empathy       = P[:, 2]
    age_group     = P[:, 3]
    depression    = P[:, 4]
    acculturation = P[:, 5]
    mood          = P[:, 6]
    motor         = P[:, 7]

    age_norm = (age_group - 2.0) / 2.0

    v = base_v.copy()
    a = base_a.copy()

    v = v + 0.10 * mood
    v = v - 0.12 * depression
    v = v + 0.06 * openness
    v = v + 0.05 * acculturation
    v = v + 0.03 * expertise * np.sign(base_v)
    v = v - 0.08 * motor

    a = a + 0.08 * empathy
    a = a + 0.05 * expertise
    a = a - 0.06 * depression
    a = a + 0.04 * np.abs(mood)
    a = a - 0.03 * np.maximum(age_norm, 0)
    a = a - 0.05 * motor

    liking = 0.50
    liking = liking + 0.25 * v
    liking = liking + 0.10 * openness
    liking = liking + 0.08 * acculturation
    liking = liking - 0.12 * depression
    liking = liking + 0.05 * mood
    liking = liking - 0.10 * motor

    v      = np.clip(v,      -1, 1)
    a      = np.clip(a,      -1, 1)
    liking = np.clip(liking,  0, 1)

    return v.astype(np.float32), a.astype(np.float32), liking.astype(np.float32)

def make_emotion(v, a):
    out = []
    for vv, aa in zip(v, a):
        if   vv >= 0 and aa >= 0: out.append(0)
        elif vv <  0 and aa <  0: out.append(1)
        elif vv >= 0 and aa <  0: out.append(2)
        else:                     out.append(3)
    return np.array(out, dtype=np.int64)

n_personas = 8
n_songs    = X.shape[0]

X_big      = np.repeat(X, n_personas, axis=0)
base_v_big = np.repeat(y_valence, n_personas)
base_a_big = np.repeat(y_arousal, n_personas)

P_big = make_personas(n_songs, n_personas=n_personas)

yv_big, ya_big, yl_big = adjust_labels(base_v_big, base_a_big, P_big)
yp_big = make_emotion(yv_big, ya_big)

print("split")
X_train, X_test, P_train, P_test, yv_train, yv_test, ya_train, ya_test, yp_train, yp_test, yl_train, yl_test = train_test_split(
    X_big, P_big, yv_big, ya_big, yp_big, yl_big,
    test_size=0.2,
    random_state=42,
    stratify=yp_big
)

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test  = scaler.transform(X_test).astype(np.float32)

joblib.dump(scaler, "results/scaler_v3.pkl")

# tempo index after scaling is still 262
TEMPO_IDX = 262

class MusicDataset(Dataset):
    def __init__(self, X, P, yv, ya, yp, yl):
        self.X  = torch.tensor(X,  dtype=torch.float32)
        self.P  = torch.tensor(P,  dtype=torch.float32)
        self.yv = torch.tensor(yv, dtype=torch.float32)
        self.ya = torch.tensor(ya, dtype=torch.float32)
        self.yp = torch.tensor(yp, dtype=torch.long)
        self.yl = torch.tensor(yl, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.P[i], self.yv[i], self.ya[i], self.yp[i], self.yl[i]

train_loader = DataLoader(
    MusicDataset(X_train, P_train, yv_train, ya_train, yp_train, yl_train),
    batch_size=64, shuffle=True
)
test_loader = DataLoader(
    MusicDataset(X_test, P_test, yv_test, ya_test, yp_test, yl_test),
    batch_size=64, shuffle=False
)

print("model")

class DigitalTwinV3(nn.Module):
    def __init__(self, audio_dim=263, persona_dim=8, tempo_idx=262):
        super().__init__()

        self.tempo_idx = tempo_idx

        # tempo attention weight learned from motor impairment
        # motor impairment is persona dimension index 7
        self.tempo_attention = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

        self.audio_enc = nn.Sequential(
            nn.Linear(audio_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.persona_enc = nn.Sequential(
            nn.Linear(persona_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(256 + 32, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.valence_head   = nn.Linear(32, 1)
        self.arousal_head   = nn.Linear(32, 1)
        self.perceived_head = nn.Linear(32, 4)
        self.liking_head    = nn.Linear(32, 1)

    def forward(self, x, p):
        # tempo attention
        motor        = p[:, 7:8]
        attn         = self.tempo_attention(motor)
        x_modulated  = x.clone()
        x_modulated[:, self.tempo_idx] = x[:, self.tempo_idx] * (1.0 + attn.squeeze(1))

        hx = self.audio_enc(x_modulated)
        hp = self.persona_enc(p)
        h  = torch.cat([hx, hp], dim=1)
        h  = self.fusion(h)

        valence   = torch.tanh(self.valence_head(h)).squeeze(1)
        arousal   = torch.tanh(self.arousal_head(h)).squeeze(1)
        perceived = self.perceived_head(h)
        liking    = torch.sigmoid(self.liking_head(h)).squeeze(1)

        return valence, arousal, perceived, liking

model     = DigitalTwinV3().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
mse       = nn.MSELoss()
ce        = nn.CrossEntropyLoss()

best_loss  = np.inf
bad_epochs = 0
early_stop = 20

train_losses = []
val_losses   = []

print("train")

for epoch in range(300):
    model.train()
    train_batch = []

    for xb, pb, yv, ya, yp, yl in train_loader:
        xb = xb.to(device)
        pb = pb.to(device)
        yv = yv.to(device)
        ya = ya.to(device)
        yp = yp.to(device)
        yl = yl.to(device)

        pv, pa, pp, pl = model(xb, pb)

        loss = mse(pv, yv) + mse(pa, ya) + 0.5 * ce(pp, yp) + mse(pl, yl)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_batch.append(loss.item())

    model.eval()
    val_batch = []

    with torch.no_grad():
        for xb, pb, yv, ya, yp, yl in test_loader:
            xb = xb.to(device)
            pb = pb.to(device)
            yv = yv.to(device)
            ya = ya.to(device)
            yp = yp.to(device)
            yl = yl.to(device)

            pv, pa, pp, pl = model(xb, pb)
            loss = mse(pv, yv) + mse(pa, ya) + 0.5 * ce(pp, yp) + mse(pl, yl)
            val_batch.append(loss.item())

    train_loss = float(np.mean(train_batch))
    val_loss   = float(np.mean(val_batch))

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    scheduler.step(val_loss)

    if val_loss < best_loss:
        best_loss  = val_loss
        bad_epochs = 0
        torch.save(model.state_dict(), "results/best_model_v3.pt")
    else:
        bad_epochs += 1

    if epoch % 10 == 0:
        print(f"epoch {epoch} train {round(train_loss,4)} val {round(val_loss,4)}")

    if bad_epochs >= early_stop:
        print("stop")
        break

print("eval")

model.load_state_dict(torch.load("results/best_model_v3.pt", map_location=device, weights_only=True))
model.eval()

pv_all, pa_all, pp_all, pl_all = [], [], [], []
yv_all, ya_all, yp_all, yl_all = [], [], [], []

with torch.no_grad():
    for xb, pb, yv, ya, yp, yl in test_loader:
        xb = xb.to(device)
        pb = pb.to(device)
        pv, pa, pp, pl = model(xb, pb)
        pv_all.extend(pv.cpu().numpy())
        pa_all.extend(pa.cpu().numpy())
        pp_all.extend(pp.argmax(dim=1).cpu().numpy())
        pl_all.extend(pl.cpu().numpy())
        yv_all.extend(yv.numpy())
        ya_all.extend(ya.numpy())
        yp_all.extend(yp.numpy())
        yl_all.extend(yl.numpy())

pv_all = np.array(pv_all)
pa_all = np.array(pa_all)
pp_all = np.array(pp_all)
pl_all = np.array(pl_all)
yv_all = np.array(yv_all)
ya_all = np.array(ya_all)
yp_all = np.array(yp_all)
yl_all = np.array(yl_all)

def safe_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0: return 0.0
    return pearsonr(a, b)[0]

mse_v  = np.mean((pv_all - yv_all) ** 2)
mse_a  = np.mean((pa_all - ya_all) ** 2)
mse_l  = np.mean((pl_all - yl_all) ** 2)
mae_v  = np.mean(np.abs(pv_all - yv_all))
mae_a  = np.mean(np.abs(pa_all - ya_all))
mae_l  = np.mean(np.abs(pl_all - yl_all))
r2_v   = 1 - np.sum((pv_all - yv_all)**2) / np.sum((yv_all - yv_all.mean())**2)
r2_a   = 1 - np.sum((pa_all - ya_all)**2) / np.sum((ya_all - ya_all.mean())**2)
r2_l   = 1 - np.sum((pl_all - yl_all)**2) / np.sum((yl_all - yl_all.mean())**2)
corr_v = safe_corr(pv_all, yv_all)
corr_a = safe_corr(pa_all, ya_all)
corr_l = safe_corr(pl_all, yl_all)
acc_p  = np.mean(pp_all == yp_all)

print("valence")
print(f"mse {round(mse_v,4)} mae {round(mae_v,4)} r2 {round(r2_v,4)} pearson {round(corr_v,4)}")
print("arousal")
print(f"mse {round(mse_a,4)} mae {round(mae_a,4)} r2 {round(r2_a,4)} pearson {round(corr_a,4)}")
print("liking")
print(f"mse {round(mse_l,4)} mae {round(mae_l,4)} r2 {round(r2_l,4)} pearson {round(corr_l,4)}")
print(f"emotion accuracy {round(acc_p,4)}")

metrics = pd.DataFrame({
    "mse_valence":    [mse_v],  "mae_valence":    [mae_v],
    "r2_valence":     [r2_v],   "pearson_valence": [corr_v],
    "mse_arousal":    [mse_a],  "mae_arousal":    [mae_a],
    "r2_arousal":     [r2_a],   "pearson_arousal": [corr_a],
    "mse_liking":     [mse_l],  "mae_liking":     [mae_l],
    "r2_liking":      [r2_l],   "pearson_liking":  [corr_l],
    "acc_perceived":  [acc_p],
    "audio_features": [263],
    "persona_dims":   [8],
    "mode_explicit":  [True],
    "tempo_attention":[True],
})
metrics.to_csv("results/metrics_v3.csv", index=False)
print("saved metrics_v3.csv")

plt.figure(figsize=(8, 4))
plt.plot(train_losses, label="train")
plt.plot(val_losses,   label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.savefig("figures/loss_v3.png", dpi=150)
plt.close()
print("saved figures/loss_v3.png")