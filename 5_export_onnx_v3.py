# imports
import torch
import numpy as np
import joblib

# model definition must match 3_train_v3.py exactly
import torch.nn as nn

class DigitalTwinV3(nn.Module):
    def __init__(self, audio_dim=263, persona_dim=8, tempo_idx=262):
        super().__init__()
        self.tempo_idx = tempo_idx
        self.tempo_attention = nn.Sequential(
            nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid()
        )
        self.audio_enc = nn.Sequential(
            nn.Linear(audio_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3)
        )
        self.persona_enc = nn.Sequential(
            nn.Linear(persona_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU()
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 32, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.valence_head   = nn.Linear(32, 1)
        self.arousal_head   = nn.Linear(32, 1)
        self.perceived_head = nn.Linear(32, 4)
        self.liking_head    = nn.Linear(32, 1)

    def forward(self, x, p):
        motor       = p[:, 7:8]
        attn        = self.tempo_attention(motor)
        x_mod       = x.clone()
        x_mod[:, self.tempo_idx] = x[:, self.tempo_idx] * (1.0 + attn.squeeze(1))
        hx = self.audio_enc(x_mod)
        hp = self.persona_enc(p)
        h  = self.fusion(torch.cat([hx, hp], dim=1))
        return (
            torch.tanh(self.valence_head(h)).squeeze(1),
            torch.tanh(self.arousal_head(h)).squeeze(1),
            self.perceived_head(h),
            torch.sigmoid(self.liking_head(h)).squeeze(1)
        )

# load
print("load")
model = DigitalTwinV3()
model.load_state_dict(torch.load("results/best_model_v3.pt", map_location="cpu", weights_only=True))
model.eval()

# dummy inputs
x_dummy = torch.randn(1, 263)
p_dummy = torch.randn(1, 8)

# export
print("export")
torch.onnx.export(
    model,
    (x_dummy, p_dummy),
    "results/digital_twin_v3.onnx",
    input_names=["audio_features", "persona_features"],
    output_names=["valence", "arousal", "perceived_logits", "liking"],
    dynamic_axes={
        "audio_features":   {0: "batch"},
        "persona_features": {0: "batch"},
        "valence":          {0: "batch"},
        "arousal":          {0: "batch"},
        "perceived_logits": {0: "batch"},
        "liking":           {0: "batch"},
    },
    opset_version=14
)

print("done")
print("results/digital_twin_v3.onnx")