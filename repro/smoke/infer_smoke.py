import os, torch, torch.nn as nn
import numpy as np
ckpt = torch.load("outputs/checkpoints/smoke.ckpt", map_location='cpu')

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
model.load_state_dict(ckpt['model'])
model.eval()

with torch.no_grad():
    logits = model(torch.randn(16, 128))
    probs = logits.softmax(-1).numpy()
    preds = probs.argmax(-1)

os.makedirs("outputs/preds", exist_ok=True)
np.save("outputs/preds/smoke_preds.npy", preds)
print("[SMOKE-INFER] loaded ckpt ts:", ckpt['meta']['ts'])
print("[SMOKE-INFER] preds shape:", preds.shape, "saved to outputs/preds/smoke_preds.npy")
