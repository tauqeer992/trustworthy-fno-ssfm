"""Ensemble inference + 2-epoch training timing on NEW laptop. Random weights (timing only).
Run from fno-ssfm-clean folder: python scripts/ensemble_timing_pilot.py --width 16
"""
import argparse, platform, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.model import EnhancedFNO
ap = argparse.ArgumentParser(); ap.add_argument('--width', type=int, default=16); a = ap.parse_args()
print(platform.platform(), 'torch', torch.__version__, 'threads', torch.get_num_threads(), 'width', a.width)
models = [EnhancedFNO(width=a.width).eval() for _ in range(5)]
print('params per model', sum(p.numel() for p in models[0].parameters()))
for B in [1, 32]:
    x = torch.randn(B,2,1024); p = torch.randn(B,5)
    with torch.no_grad():
        for m in models: m(x,p)
        t0 = time.perf_counter(); reps = 20 if B == 1 else 10
        for _ in range(reps):
            for m in models: m(x,p)
    print(f'inference batch={B} ms_per_sample={(time.perf_counter()-t0)/reps/B*1000:.2f}')
x = torch.randn(3200,2,1024); y = torch.randn(3200,2,1024); p = torch.randn(3200,5)
m = EnhancedFNO(width=a.width); opt = torch.optim.AdamW(m.parameters(), lr=1e-3); loss_fn = torch.nn.MSELoss()
t0 = time.perf_counter()
for ep in range(2):
    perm = torch.randperm(len(x))
    for i in range(0, len(x), 32):
        idx = perm[i:i+32]; opt.zero_grad(); loss = loss_fn(m(x[idx],p[idx]), y[idx]); loss.backward(); opt.step()
    print(f'epoch {ep+1} elapsed {time.perf_counter()-t0:.1f}s', flush=True)
per_epoch = (time.perf_counter()-t0)/2
print(f'sec_per_epoch_one_model={per_epoch:.1f} est_5models_80epochs_hours={per_epoch*400/3600:.2f}')
