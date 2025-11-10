import os, torch, torch.nn as nn, torch.optim as optim
from datetime import datetime
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)

model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
opt = optim.SGD(model.parameters(), lr=1e-2)
crit = nn.CrossEntropyLoss()

x = torch.randn(32, 128, device=device)
y = torch.randint(0, 10, (32,), device=device)

model.train()
opt.zero_grad()
loss = crit(model(x), y)
loss.backward()
opt.step()

os.makedirs("outputs/checkpoints", exist_ok=True)
ckpt_path = "outputs/checkpoints/smoke.ckpt"
torch.save({'model': model.state_dict(), 'meta': {'ts': datetime.now().isoformat(), 'loss': float(loss.item())}}, ckpt_path)

print("[SMOKE-TRAIN] device:", device, "loss:", float(loss.item()))
print("[SMOKE-TRAIN] saved:", ckpt_path)
