"""Step 3: train the score-based galaxy prior on the COSMOS stamps (GPU).

Usage: python step3_train.py MINUTES
Writes results/prior.pt (EMA weights + sigma_data) every 2 minutes and a loss log.
"""
import sys, time, copy
import numpy as np
import torch
from prior import UNet, edm_loss

MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 15
torch.backends.cudnn.benchmark = True
torch.manual_seed(0)

stamps = np.load("data/stamps.npy", mmap_mode="r")
n_train = int(0.9 * len(stamps))                  # last 10% held out (step 1 shuffled them)
data = torch.tensor(np.asarray(stamps[:n_train]), dtype=torch.float32)[:, None].cuda()
sd = data.std().item()
print(f"{n_train} training stamps, sigma_data = {sd:.4f}", flush=True)

net = UNet().cuda()
ema = copy.deepcopy(net).eval()
opt = torch.optim.Adam(net.parameters(), lr=2e-4)
log = open("results/step3_loss.log", "w")
t0, last_save, step, run = time.time(), time.time(), 0, []
while time.time() - t0 < MINUTES * 60:
    x = data[torch.randint(0, n_train, (128,), device="cuda")]
    x = torch.rot90(x, int(torch.randint(4, ())), (2, 3))          # rotations and flips:
    if torch.rand(()) < 0.5:                                        # galaxies have no
        x = x.flip(3)                                               # preferred orientation
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = edm_loss(net, x, sd)
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.lerp_(p, 1 - 0.999)
    run.append(loss.item()); step += 1
    if step % 200 == 0:
        msg = f"step {step}  t {(time.time() - t0) / 60:.1f} min  loss {np.mean(run):.4f}"
        print(msg, flush=True); log.write(msg + "\n"); log.flush(); run = []
    if time.time() - last_save > 120:
        torch.save({"ema": ema.state_dict(), "sigma_data": sd, "step": step}, "results/prior.pt")
        last_save = time.time()
torch.save({"ema": ema.state_dict(), "sigma_data": sd, "step": step}, "results/prior.pt")
print(f"done: {step} steps", flush=True)
