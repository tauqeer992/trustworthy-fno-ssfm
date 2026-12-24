"""Per-case dump + phase/energy metrics + figures. Run from fno-ssfm-clean folder after evaluate_gate."""
import csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from src.model import EnhancedFNO
ck=torch.load('results/ensemble.pt',weights_only=False); models=[]
for s in ck['members']:
    m=EnhancedFNO(width=ck['width']); m.load_state_dict(s); m.eval(); models.append(m)
pm,ps=ck['p_mean'],ck['p_std']; ev=json.load(open('results/evaluation.json')); q=ev['q_alpha_0.10']
rows=[]
for path in sorted(Path('data').glob('*.npz')):
    d=np.load(path); X,Y=d['inputs'],d['outputs']
    x=torch.tensor(np.stack([X.real,X.imag],1),dtype=torch.float32); p=(torch.tensor(d['params'],dtype=torch.float32)-pm)/ps
    preds=[]
    with torch.no_grad():
        for i in range(0,len(x),32):
            outs=[m(x[i:i+32],p[i:i+32]).numpy() for m in models]
            preds.append(np.stack([o[:,0]+1j*o[:,1] for o in outs],0))
    preds=np.concatenate(preds,1); mean=preds.mean(0)
    unc=np.sqrt(np.mean(preds.std(0)**2,1))/np.sqrt(np.mean(np.abs(mean)**2,1))
    nmse=np.sum(np.abs(mean-Y)**2,1)/np.sum(np.abs(Y)**2,1)
    accept=(q*(unc+0.005))**2<=1e-2
    phase=np.abs(np.angle(np.sum(mean*np.conj(Y),1)))
    energy_err=np.abs(np.sum(np.abs(mean)**2,1)-np.sum(np.abs(X)**2,1))/np.sum(np.abs(X)**2,1)
    for i in range(len(Y)): rows.append({'set':path.stem,'nmse':nmse[i],'unc':unc[i],'accept':bool(accept[i]),'phase_err_rad':phase[i],'energy_rel_err':energy_err[i]})
    print(path.stem,'median phase',float(np.median(phase)),'median energy err',float(np.median(energy_err)),flush=True)
with open('results/per_case.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
# figures: fallback & FA vs f per parameter
params=['power','width','chirp','beta2','gamma']; fs=[0.05,0.1,0.15,0.25,0.5,1.0]
fig,axes=plt.subplots(1,2,figsize=(10,4))
for par in params:
    fb=[]; fa=[]
    for f in fs:
        r=[x for x in rows if x['set']==f'shift_{par}_f{f}']; acc=[x for x in r if x['accept']]
        fb.append(1-len(acc)/len(r)); fa.append(np.mean([x['nmse']>1e-2 for x in acc]) if acc else 0)
    axes[0].plot(fs,fb,'o-',label=par); axes[1].plot(fs,fa,'o-',label=par)
axes[0].set(xlabel='shift f',ylabel='fallback rate'); axes[1].set(xlabel='shift f',ylabel='false accept / accepted')
for ax in axes: ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig('results/fig_shift_curves.png',dpi=200)
print('wrote results/per_case.csv results/fig_shift_curves.png')
