"""Plain FNO baseline (no CNN residual blocks), width16, same data/seeds. Run from fno-ssfm-clean folder."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np,torch,torch.nn as nn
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
def tensor(d):
    X,Y=d['inputs'],d['outputs']
    return (torch.tensor(np.stack([X.real,X.imag],1),dtype=torch.float32),torch.tensor(np.stack([Y.real,Y.imag],1),dtype=torch.float32),torch.tensor(d['params'],dtype=torch.float32))
ap=argparse.ArgumentParser(); ap.add_argument('--quick',action='store_true'); a=ap.parse_args()
epochs=2 if a.quick else 80
x,y,p=tensor(np.load('data/train.npz')); xv,yv,pv=tensor(np.load('data/val.npz'))
pm,ps=p.mean(0),p.std(0)+1e-8; pn,pvn=(p-pm)/ps,(pv-pm)/ps; states=[]; hist=[]
for seed in range(5):
    torch.manual_seed(1000+seed); m=PlainFNO(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs); best=1e9; bs=None; bad=0; t0=time.time()
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(x))
        for i in range(0,len(x),32):
            idx=perm[i:i+32]; opt.zero_grad(); loss=torch.nn.functional.mse_loss(m(x[idx],pn[idx]),y[idx]); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad(): vl=float(torch.nn.functional.mse_loss(m(xv,pvn),yv))
        if vl<best: best,bs,bad=vl,{k:v.clone() for k,v in m.state_dict().items()},0
        else:
            bad+=1
            if bad>=15 and not a.quick: break
    states.append(bs); hist.append({'seed':seed,'best_val_mse':best,'seconds':time.time()-t0}); print(hist[-1],flush=True)
    torch.save({'members':states,'p_mean':pm,'p_std':ps,'width':16,'history':hist},'results/plain_ensemble.pt')
print('saved results/plain_ensemble.pt')
