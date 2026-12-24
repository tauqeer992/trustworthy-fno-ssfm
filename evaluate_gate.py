"""Conformal gate + kill-criteria evaluation, frozen protocol v1.2 (+ proposed v1.3 timing scope).
Writes results/evaluation.json + .csv. Run from fno-ssfm-clean folder:
    python scripts/evaluate_gate.py
Computes per-set metrics, pooled K1/K3, K4 alarm ordering, tau sensitivity,
box / parameter-distance / energy baselines at matched coverage (ID+shape+noise),
and same-session batch-1/batch-32 ensemble + deployment-SSFM (100-step) timing.
Quick-mode numbers are smoke only, not results.
"""
import csv, json, platform, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.model import EnhancedFNO
from src.ssfm import propagate

BOX = np.array([(0.5,2.0),(0.8,1.2),(-0.5,0.5),(-1.2,-0.8),(0.8,1.2)])
WIDTHS = BOX[:,1]-BOX[:,0]
TOL = 1e-2; S0 = 0.005

ck = torch.load('results/ensemble.pt', weights_only=False)
models = []
for s in ck['members']:
    if s is None: raise SystemExit('checkpoint has an empty member - training failed, do not evaluate')
    m = EnhancedFNO(width=ck['width']); m.load_state_dict(s); m.eval(); models.append(m)
pm, ps = ck['p_mean'], ck['p_std']
train_P = np.load('data/train.npz')['params']

def baselines(P, X, mean):
    below = np.maximum(BOX[:,0]-P, 0)/WIDTHS; above = np.maximum(P-BOX[:,1], 0)/WIDTHS
    box = np.max(below+above, axis=1)
    Pn = P/WIDTHS; Tn = train_P/WIDTHS; dist = np.empty(len(P))
    for i in range(0, len(P), 256):
        d = np.sqrt(((Pn[i:i+256,None,:]-Tn[None,:,:])**2).sum(-1)); dist[i:i+256] = d.min(1)
    e_in = np.mean(np.abs(X)**2, axis=1); e_out = np.mean(np.abs(mean)**2, axis=1)
    energy = np.abs(e_out-e_in)/np.maximum(e_in, 1e-12)
    return {'box': box, 'distance': dist, 'energy': energy}

def predict(name):
    d = np.load(f'data/{name}.npz'); X, Y, P = d['inputs'], d['outputs'], d['params']
    x = torch.tensor(np.stack([X.real, X.imag], 1), dtype=torch.float32)
    p = (torch.tensor(P, dtype=torch.float32)-pm)/ps
    preds = []; t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(x), 32):
            outs = [m(x[i:i+32], p[i:i+32]).numpy() for m in models]
            preds.append(np.stack([o[:,0]+1j*o[:,1] for o in outs], 0))
    secs = time.perf_counter()-t0; preds = np.concatenate(preds, 1); mean = preds.mean(0)
    unc = np.sqrt(np.mean(preds.std(0)**2, 1))/np.sqrt(np.mean(np.abs(mean)**2, 1))
    nmse = np.sum(np.abs(mean-Y)**2, 1)/np.sum(np.abs(Y)**2, 1)
    return {'unc': unc, 'nmse': nmse, 'ms32': secs/len(X)*1000,
            'base': baselines(P, X, mean), 'X': X, 'P': P}

def metrics(accept, nmse, tol=TOL):
    return {'n': int(len(nmse)), 'coverage': float(accept.mean()),
            'fallback_rate': float(1-accept.mean()),
            'false_accept_of_accepted': float(np.mean(nmse[accept] > tol)) if accept.any() else 0.0,
            'false_accept_of_all': float(np.mean(accept & (nmse > tol))),
            'mean_nmse': float(nmse.mean()), 'median_nmse': float(np.median(nmse)),
            'worst_nmse': float(nmse.max())}

names = [p.stem for p in sorted(Path('data').glob('*.npz')) if p.stem not in ('train','val')]
pred = {n: predict(n) for n in names}
cal = pred['calib']; scores = np.sqrt(cal['nmse'])/(cal['unc']+S0)
def conformal_q(alpha):
    k = min(len(scores), int(np.ceil((len(scores)+1)*(1-alpha))))
    return float(np.sort(scores)[k-1])
q10, q05 = conformal_q(0.10), conformal_q(0.05)
print('conformal q alpha=0.10', q10, ' alpha=0.05', q05, ' calib n', len(scores))

def accept_of(r, q=q10, tol=TOL): return (q*(r['unc']+S0))**2 <= tol
rows = []
for n in names:
    r = pred[n]; row = {'set': n, **metrics(accept_of(r), r['nmse']),
                        'coverage_bound': float(np.mean(r['nmse'] <= (q10*(r['unc']+S0))**2)),
                        'inference_ms_per_sample_batch32': float(r['ms32'])}
    rows.append(row); print(row, flush=True)

def pool(sel):
    unc = np.concatenate([pred[n]['unc'] for n in sel]); nmse = np.concatenate([pred[n]['nmse'] for n in sel])
    base = {k: np.concatenate([pred[n]['base'][k] for n in sel]) for k in ('box','distance','energy')}
    return unc, nmse, base

shift_le = [n for n in names if n.startswith('shift_') and float(n.split('_f')[1]) <= 0.25]
regimes = {}
for label, sel in [('test_id', ['test_id']), ('pooled_f_le_0.25', shift_le),
                   ('shape_noise', [n for n in names if n.startswith(('shape_','noise_'))]),
                   ('id_shape_noise', ['test_id']+[n for n in names if n.startswith(('shape_','noise_'))]),
                   ('joint', ['joint'] if 'joint' in pred else [])]:
    if not sel: continue
    unc, nmse, _ = pool(sel); regimes[label] = metrics((q10*(unc+S0))**2 <= TOL, nmse)
    print(label, regimes[label])

# Baselines at matched coverage on ID+shape+noise (oracle threshold per score, stated as such)
unc, nmse, base = pool(['test_id']+[n for n in names if n.startswith(('shape_','noise_'))])
gate_acc = (q10*(unc+S0))**2 <= TOL; cov = gate_acc.mean()
baseline_cmp = {'gate': metrics(gate_acc, nmse), 'matched_coverage': float(cov)}
for k, sc in base.items():
    thr = np.quantile(sc, cov) if cov > 0 else -np.inf
    baseline_cmp[k] = metrics(sc <= thr, nmse)
    # risk at fixed coverages
    order = np.argsort(sc)
    baseline_cmp[k]['fa_of_accepted_at_cov'] = {
        str(c): float(np.mean(nmse[order[:max(1,int(c*len(nmse)))]] > TOL)) for c in (0.5,0.7,0.9)}
order = np.argsort(unc)
baseline_cmp['gate']['fa_of_accepted_at_cov'] = {
    str(c): float(np.mean(nmse[order[:max(1,int(c*len(nmse)))]] > TOL)) for c in (0.5,0.7,0.9)}
print('baselines matched coverage', json.dumps(baseline_cmp, indent=1))

# K4 alarm ordering per parameter
k4 = {}
for par in ['power','width','chirp','beta2','gamma']:
    cells = []
    for f in [0.05,0.10,0.15,0.25,0.50,1.00]:
        n = f'shift_{par}_f{f}'
        if n in pred: cells.append((f, float(1-accept_of(pred[n]).mean()), float(np.median(pred[n]['nmse']))))
    f_fb = next((f for f, fb, _ in cells if fb >= 0.5), None)
    f_nm = next((f for f, _, md in cells if md > TOL), None)
    ok = (f_fb is not None) and (f_nm is None or f_fb <= f_nm)
    k4[par] = {'cells_f_fallback_median_nmse': cells, 'f_fallback_ge_50pct': f_fb,
               'f_median_nmse_gt_tol': f_nm, 'ordering_ok': bool(ok)}
print('K4', json.dumps(k4, indent=1))

# Tau sensitivity (predeclared; kill judgement on primary tau only)
tau_sens = {}
for tau in [3e-3, 5e-3, 1e-2, 5e-2]:
    tau_sens[str(tau)] = {}
    for label, sel in [('test_id', ['test_id']), ('pooled_f_le_0.25', shift_le)]:
        u, nm, _ = pool(sel); tau_sens[str(tau)][label] = metrics((q10*(u+S0))**2 <= tau, nm, tol=tau)

# Same-session timing: ensemble batch1/batch32 + deployment SSFM 100 steps
d = np.load('data/test_id.npz'); X, P = d['inputs'], d['params']
x1 = torch.tensor(np.stack([X[:1].real, X[:1].imag], 1), dtype=torch.float32)
p1 = (torch.tensor(P[:1], dtype=torch.float32)-pm)/ps
x32 = torch.tensor(np.stack([X[:32].real, X[:32].imag], 1), dtype=torch.float32)
p32 = (torch.tensor(P[:32], dtype=torch.float32)-pm)/ps
timing = {}
with torch.no_grad():
    for label, xx, pp, reps in [('batch1', x1, p1, 20), ('batch32', x32, p32, 10)]:
        for m in models: m(xx, pp)
        t0 = time.perf_counter()
        for _ in range(reps):
            for m in models: m(xx, pp)
        timing[label+'_ensemble_ms_per_sample'] = (time.perf_counter()-t0)/reps/len(xx)*1000
t0 = time.perf_counter()
for i in range(32): propagate(X[i], P[i,3], P[i,4], steps=100)
timing['deployment_ssfm100_ms_per_sample'] = (time.perf_counter()-t0)/32*1000
for label in ('test_id', 'pooled_f_le_0.25'):
    fb = regimes[label]['fallback_rate']
    for b in ('batch1','batch32'):
        sys_ms = timing[b+'_ensemble_ms_per_sample'] + fb*timing['deployment_ssfm100_ms_per_sample']
        timing[f'{label}_{b}_system_ms'] = sys_ms
        timing[f'{label}_{b}_speedup_vs_deployment'] = timing['deployment_ssfm100_ms_per_sample']/sys_ms
print('timing', json.dumps(timing, indent=1))

kill = {
 'K1a_id_fa_of_accepted_le_2pct': regimes['test_id']['false_accept_of_accepted'] <= 0.02,
 'K1b_pooled_fa_of_all_le_5pct_and_of_accepted_le_10pct':
     regimes['pooled_f_le_0.25']['false_accept_of_all'] <= 0.05 and
     regimes['pooled_f_le_0.25']['false_accept_of_accepted'] <= 0.10,
 'K2_frozen_batch1_id_speedup_ge_2': timing['test_id_batch1_speedup_vs_deployment'] >= 2.0,
 'K2_proposed_v13_batch32_id_speedup_ge_2': timing['test_id_batch32_speedup_vs_deployment'] >= 2.0,
 'K2_pooled_f_le_0.25_speedup_ge_1.5_batch32': timing['pooled_f_le_0.25_batch32_speedup_vs_deployment'] >= 1.5,
 'K3_id_fallback_le_25pct': regimes['test_id']['fallback_rate'] <= 0.25,
 'K4_ordering_at_least_4_of_5': sum(v['ordering_ok'] for v in k4.values()) >= 4,
}
print('KILL SUMMARY', json.dumps(kill, indent=1))
out = {'width': ck['width'], 'epochs': ck.get('epochs'), 'quick': ck.get('quick'),
       'platform': platform.platform(), 'torch': torch.__version__, 'threads': torch.get_num_threads(),
       'q_alpha_0.10': q10, 'q_alpha_0.05': q05, 'rows': rows, 'regimes': regimes,
       'baselines_id_shape_noise': baseline_cmp, 'k4': k4, 'tau_sensitivity': tau_sens,
       'timing': timing, 'kill_summary': kill}
Path('results').mkdir(exist_ok=True)
json.dump(out, open('results/evaluation.json','w'), indent=2)
with open('results/evaluation.csv','w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print('wrote results/evaluation.json/.csv')
