"""Frozen protocol solver validation + SSFM timing pilot. NumPy only.
NLSE dA/dz=-i(beta2/2)A_tt+i*gamma|A|^2A, L=2, nt=1024, t[-40,40].
Usage: python solver_validation_pilot.py [--quick]
Quick = 20 cases smoke only, numbers not results. Full = 500 cases.
"""
import argparse, json, platform, time
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--quick',action='store_true'); a=p.parse_args()
rng=np.random.default_rng(20261222); N=20 if a.quick else 500; nt=1024; t=np.linspace(-40,40,nt,endpoint=False); dt=t[1]-t[0]
w=2*np.pi*np.fft.fftfreq(nt,d=dt)
cases=[]
for i in range(N):
    P,wid,chirp,b2,g=[rng.uniform(*r) for r in [(0.5,2.0),(0.8,1.2),(-0.5,0.5),(-1.2,-0.8),(0.8,1.2)]]
    if i%2==0: A=np.sqrt(P)*np.exp(-(1+1j*chirp)*t**2/(2*wid**2))
    else: A=np.sqrt(P)/np.cosh(t/wid)*np.exp(-1j*chirp*t**2/(2*wid**2))
    cases.append((A,b2,g))
def ssfm(A,b2,g,steps):
    dz=2.0/steps; lin=np.exp(-1j*(b2/2)*w**2*dz)  # dA/dz=-i b2/2 A_tt -> FT: -i b2/2 (-w^2)=+i b2 w^2/2 ; check below
    lin=np.exp(1j*b2*w**2/2*dz)
    A=A.copy()
    for _ in range(steps):
        A=np.fft.ifft(np.fft.fft(A)*np.sqrt(lin)); A=A*np.exp(1j*g*np.abs(A)**2*dz); A=np.fft.ifft(np.fft.fft(A)*np.sqrt(lin))
    return A
refs=[ssfm(A,b2,g,1600) for A,b2,g in cases]
out={}
for steps in [25,50,100,200,400,800]:
    errs=[np.sum(np.abs(ssfm(A,b2,g,steps)-r)**2)/np.sum(np.abs(r)**2) for (A,b2,g),r in zip(cases,refs)]
    out[steps]={'worst_nmse':float(np.max(errs)),'mean_nmse':float(np.mean(errs))}
    print(steps,out[steps],flush=True)
gt=next((s for s in [400,800] if out[s]['worst_nmse']<=1e-6),1600)
dep=next((s for s in [25,50,100,200,400] if out[s]['worst_nmse']<=1e-4),None)
print('ground_truth_steps',gt,'deployment_steps',dep)
for steps in [dep or 400,gt]:
    for reps in [1,32]:
        A,b2,g=cases[0]; t0=time.perf_counter()
        for _ in range(reps): ssfm(A,b2,g,steps)
        print(f'timing steps={steps} reps={reps} ms_per_sample={(time.perf_counter()-t0)/reps*1000:.2f}')
print(platform.platform(),'python',platform.python_version(),'numpy',np.__version__)
json.dump({'quick':a.quick,'n':N,'results':out,'ground_truth_steps':gt,'deployment_steps':dep},open('solver_validation_results.json','w'),indent=2)
print('wrote solver_validation_results.json')
