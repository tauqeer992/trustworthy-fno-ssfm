"""Train 5 enhanced FNOs. --width 16 (recommended) or 32. --quick 2 epochs smoke."""
import argparse, json, platform, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from src.model import EnhancedFNO
def tensor(d):
    X=d['inputs']; Y=d['outputs']
    return (torch.tensor(np.stack([X.real,X.imag],1),dtype=torch.float32),
            torch.tensor(np.stack([Y.real,Y.imag],1),dtype=torch.float32),
            torch.tensor(d['params'],dtype=torch.float32))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--width',type=int,default=16); ap.add_argument('--epochs',type=int,default=80); ap.add_argument('--quick',action='store_true'); a=ap.parse_args()
    if a.quick: a.epochs=2
    tr=np.load('data/train.npz'); va=np.load('data/val.npz'); x,y,p=tensor(tr); xv,yv,pv=tensor(va)
    pm,ps=p.mean(0),p.std(0)+1e-8; pn=(p-pm)/ps; pvn=(pv-pm)/ps
    Path('results').mkdir(exist_ok=True); states=[]; hist=[]
    for seed in range(5):
        torch.manual_seed(1000+seed); m=EnhancedFNO(width=a.width); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs); best=1e9; best_state=None; bad=0; t0=time.time()
        for ep in range(a.epochs):
            m.train(); perm=torch.randperm(len(x))
            for i in range(0,len(x),32):
                idx=perm[i:i+32]; opt.zero_grad(); loss=torch.nn.functional.mse_loss(m(x[idx],pn[idx]),y[idx]); loss.backward(); opt.step()
            sched.step(); m.eval()
            with torch.no_grad(): vl=float(torch.nn.functional.mse_loss(m(xv,pvn),yv))
            if vl<best: best=vl; best_state={k:v.clone() for k,v in m.state_dict().items()}; bad=0
            else:
                bad+=1
                if bad>=15 and not a.quick: break
        assert best_state is not None, f'member {seed} produced no finite validation loss'; states.append(best_state); hist.append({'seed':seed,'best_val_mse':best,'seconds':time.time()-t0}); print(hist[-1],flush=True)
        torch.save({'members':states,'p_mean':pm,'p_std':ps,'width':a.width,'epochs':a.epochs,'quick':a.quick,'history':hist},'results/ensemble.pt')
    json.dump({'width':a.width,'epochs':a.epochs,'quick':a.quick,'platform':platform.platform(),'torch':torch.__version__,'threads':torch.get_num_threads(),'members':hist},open('results/train_history.json','w'),indent=2); print('saved results/ensemble.pt width',a.width)
if __name__=='__main__': main()
