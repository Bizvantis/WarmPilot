import os
import numpy as np
W=os.path.abspath(os.environ.get('WARMPILOT_WORK','work/')).replace('\\','/')+'/'   # large temporary files; absolute, so that Windows can start sim.exe
d=np.load(os.environ.get('WARMPILOT_DATA','data/azure2019_apps.npz'));ptr=d['ptr'];N=len(ptr)-1
MEM=np.where(np.isfinite(d['mem']),d['mem'],np.nanmedian(d['mem'])) if np.isfinite(d['mem']).any() else np.full(N,1024.)  # MB; equal sizes if the trace has none
FIX=[1,2,3,5,10,15,20,30,60,120,240,480];HR=[30,60,120,240,480]
SP=[(0,1),(1,2),(1,5),(2,5),(2,10),(3,20),(4,40),(5,90)]
NAMES=[f'Fixed-{k}' for k in FIX]+[f'Hybrid-{k}' for k in HR]+[f'SPES-{a}-{b}' for a,b in SP]
def load_base(f):
    x=np.fromfile(W+f,'i4').reshape(N,1+3*len(NAMES));return x[:,0],x[:,1:].reshape(N,-1,3).astype(float)
def events(S0,S1):
    m=d['minute'];c=np.concatenate([[0],np.cumsum((m>=S0)&(m<S1))]);return (c[ptr[1:]]-c[ptr[:-1]]).astype(float)
def summ(cold,waste,ev):
    ok=ev>0;r=cold[ok]/ev[ok]
    return dict(cold=cold.sum(),csr=100*cold.sum()/ev.sum(),p50=100*np.percentile(r,50),p75=100*np.percentile(r,75),
      mean=100*r.mean(),always=100*(r==1).mean(),waste=(waste*MEM).sum()/1024/60,wmin=waste.sum()/1e6)
