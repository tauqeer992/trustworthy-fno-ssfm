"""Evaluate plain-FNO ensemble gate, same protocol. Run from fno-ssfm-clean folder."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd())); sys.path.insert(0,str(Path.cwd()/'scripts'))
import numpy as np,torch
import torch.nn as nn
from src.model import SpectralConv1d
class PlainFNO(nn.Module):
    def __init__(self,width=16,modes=32,layers=4):
        super().__init__(); self.lift=nn.Conv1d(2+5+16,width,1)
        self.spec=nn.ModuleList(SpectralConv1d(width,width,modes) for _ in range(layers))
        self.loc=nn.ModuleList(nn.Conv1d(width,width,1) for _ in range(layers))
        self.proj=nn.Sequential(nn.Conv1d(width,width,1),nn.GELU(),nn.Conv1d(width,2,1))
    def forward(self,field,params):
        b,_,n=field.shape; t=torch.linspace(-1,1,n)
        ff=torch.stack([f(k*torch.pi*t) for k in range(1,9) for f in (torch.sin,torch.cos)]).unsqueeze(0).expand(b,-1,-1)
        x=self.lift(torch.cat([field,params.unsqueeze(-1).expand(-1,-1,n),ff],1))
        for s,l in zip(self.spec,self.loc): x=torch.nn.functional.gelu(s(x)+l(x))
        return self.proj(x)
ck=torch.load('results/plain_ensemble.pt',weights_only=False); models=[]
for s in ck['members']:
    m=PlainFNO(); m.load_state_dict(s); m.eval(); models.append(m)
pm,ps=ck['p_mean'],ck['p_std']
def predict(name):
    d=np.load(f'data/{name}.npz'); X,Y=d['inputs'],d['outputs']
    x=torch.tensor(np.stack([X.real,X.imag],1),dtype=torch.float32); p=(torch.tensor(d['params'],dtype=torch.float32)-pm)/ps
    preds=[]; t0=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(x),32):
            outs=[m(x[i:i+32],p[i:i+32]).numpy() for m in models]
            preds.append(np.stack([o[:,0]+1j*o[:,1] for o in outs],0))
    ms=(time.perf_counter()-t0)/len(X)*1000; preds=np.concatenate(preds,1); mean=preds.mean(0)
    unc=np.sqrt(np.mean(preds.std(0)**2,1))/np.sqrt(np.mean(np.abs(mean)**2,1))
    nmse=np.sum(np.abs(mean-Y)**2,1)/np.sum(np.abs(Y)**2,1)
    return unc,nmse,ms
unc_c,nmse_c,_=predict('calib'); s0=0.005
scores=np.sqrt(nmse_c)/(unc_c+s0); q=np.quantile(scores,np.ceil((len(scores)+1)*0.90)/len(scores))
print('plain conformal q',q)
out={'q':float(q)}
for name in ['test_id','joint','shape_supergauss','shape_double']:
    unc,nmse,ms=predict(name); accept=(q*(unc+s0))**2<=1e-2
    out[name]={'mean_nmse':float(nmse.mean()),'worst_nmse':float(nmse.max()),'fallback':float(1-accept.mean()),
               'fa_of_accepted':float(np.mean(nmse[accept]>1e-2)) if accept.any() else 0.0,'ms_per_sample':float(ms)}
    print(name,out[name])
# pooled shifts
allu=[]; alln=[]
for par in ['power','width','chirp','beta2','gamma']:
    for f in [0.05,0.1,0.15,0.25]:
        u,n,_=predict(f'shift_{par}_f{f}'); allu.append(u); alln.append(n)
unc=np.concatenate(allu); nmse=np.concatenate(alln); accept=(q*(unc+s0))**2<=1e-2
out['pooled_f_le_0.25']={'mean_nmse':float(nmse.mean()),'fallback':float(1-accept.mean()),
 'fa_of_all':float(np.mean(accept&(nmse>1e-2))),'fa_of_accepted':float(np.mean(nmse[accept]>1e-2))}
print('pooled',out['pooled_f_le_0.25'])
json.dump(out,open('results/plain_evaluation.json','w'),indent=1)
print('wrote results/plain_evaluation.json')
