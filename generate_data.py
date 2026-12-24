"""Frozen protocol v1.2 data. Full: ~13k cases. --quick smoke only."""
import argparse, json, platform, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.ssfm import pulse, propagate
BOX=[(0.5,2.0),(0.8,1.2),(-0.5,0.5),(-1.2,-0.8),(0.8,1.2)]
def sample(rng,n,shift=None):
    P=np.array([rng.uniform(*b,n) for b in BOX]).T
    if shift:
        j,f=shift; width=BOX[j][1]-BOX[j][0]
        if j==1: P[:,j]=BOX[j][0]-f*width-rng.uniform(0,0.05*width,n)
        elif j==3: P[:,j]=BOX[j][0]-f*width-rng.uniform(0,0.05*width,n)
        else: P[:,j]=BOX[j][1]+f*width+rng.uniform(0,0.05*width,n)
    return P
def make(rng,P,shape='gauss',noise=0.0):
    X=np.empty((len(P),1024),complex); Y=np.empty_like(X)
    for i,(p,w,c,b2,g) in enumerate(P):
        A=pulse(p,w,c,shape if shape!='mix' else ('gauss' if i%2==0 else 'sech'))
        if noise: A=A+noise*np.sqrt(np.mean(np.abs(A)**2))*(rng.standard_normal(1024)+1j*rng.standard_normal(1024))/np.sqrt(2)
        X[i]=A; Y[i]=propagate(A,b2,g,400)
    return X,Y
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--quick',action='store_true'); a=ap.parse_args()
    s=0.02 if a.quick else 1.0; out=Path('data'); out.mkdir(exist_ok=True); t0=time.time()
    sets={}
    for name,n,seed in [('train',3200,1),('val',400,2),('calib',1000,3),('test_id',1000,4)]:
        rng=np.random.default_rng(20261222+seed); P=sample(rng,max(4,int(n*s))); X,Y=make(rng,P,'mix'); sets[name]=(X,Y,P); print(name,len(P),flush=True)
    names=['power','width','chirp','beta2','gamma']
    for j in range(5):
        for f in [0.05,0.10,0.15,0.25,0.50,1.00]:
            rng=np.random.default_rng(20261300+j*10+int(f*100)); P=sample(rng,max(4,int(200*s)),(j,f)); X,Y=make(rng,P,'mix'); sets[f'shift_{names[j]}_f{f}']=(X,Y,P); print(f'shift {names[j]} f={f}',flush=True)
    rng=np.random.default_rng(20261401); P=sample(rng,max(4,int(800*s)))
    for j in range(5):
        wdt=BOX[j][1]-BOX[j][0]; P[:,j]+= (0.25*wdt if j not in(1,3) else -0.25*wdt)
    X,Y=make(rng,P,'mix'); sets['joint']=(X,Y,P)
    for shape in ['supergauss','double']:
        rng=np.random.default_rng(20261402); P=sample(rng,max(4,int(250*s))); X,Y=make(rng,P,shape); sets[f'shape_{shape}']=(X,Y,P)
    for nz in [0.01,0.05]:
        rng=np.random.default_rng(20261403); P=sample(rng,max(4,int(250*s))); X,Y=make(rng,P,'mix',nz); sets[f'noise_{nz}']=(X,Y,P)
    for name,(X,Y,P) in sets.items(): np.savez_compressed(out/f'{name}.npz',inputs=X,outputs=Y,params=P)
    json.dump({'quick':a.quick,'protocol':'v1.2','box':BOX,'ssfm_ground_truth_steps':400,'deployment_steps':100,'sets':{k:len(v[2]) for k,v in sets.items()},'seconds':time.time()-t0,'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__},open(out/'manifest.json','w'),indent=2)
    print('done',time.time()-t0,'s')
if __name__=='__main__': main()
