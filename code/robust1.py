"""Checks that need only the main model: single test days, cost at a fixed price with Holm-corrected tests,
price of background loads, control interval, memory errors, and whether the theoretical threshold is the best one."""
import sys,json,subprocess,os;sys.path.insert(0,'code')
from evaluate import *
from scipy.stats import wilcoxon
P=np.load('results/perapp.npz');EV=P['EV'];act=EV>0;w=MEM/mm;POL=['Fixed','FaasCache','SPES','LSTM','Hybrid','CostWin'];out={}
F=json.load(open('results/final.json'));SET={k:[r['setting'] for r in F['curves'][k]] for k in POL+['WP-full']}
G=lambda v:float((v*MEM).sum()/61440)
# ---- 1. cost (1) at a fixed price: every baseline gets its best setting in hindsight ----
def cost(R,K):return K*R[:,:,0]+w[:,None]*R[:,:,1]          # per application and setting, in average-memory minutes
rng=np.random.default_rng(2026);idx=np.flatnonzero(act);B=[rng.choice(idx,len(idx)) for _ in range(1000)]
out['cost']={}
for K in (20,80,320):
    cw=cost(P['WP-full'],K)[:,SET['WP-full'].index(str(K))];rows=[]
    for k in POL:
        c=cost(P[k],K);i=int(c[act].sum(0).argmin());c=c[:,i];dl=(c-cw)[act]
        red=1-cw[act].sum()/c[act].sum();b=[1-cw[s].sum()/c[s].sum() for s in B];p=wilcoxon(dl).pvalue;nz=dl[dl!=0];r=np.argsort(np.argsort(np.abs(nz)))+1.
        # sign of the mean difference, resampling applications
        bm=np.array([(c[s]-cw[s]).mean() for s in B]);rows.append(dict(policy=k,setting=SET[k][i],cost=float(c[act].sum()),wp=float(cw[act].sum()),red=float(red),ci=np.percentile(b,[2.5,97.5]).tolist(),p=float(p),
          better=float((dl>1e-9).mean()),tie=float((np.abs(dl)<=1e-9).mean()),worse=float((dl<-1e-9).mean()),median=float(np.median(dl)),rbc=float((r*np.sign(nz)).sum()/r.sum()),mean_ci=np.percentile(bm,[2.5,97.5]).tolist()))
    o=np.argsort([r['p'] for r in rows]);m=0
    for j,i in enumerate(o):m=max(m,min(1,(len(rows)-j)*rows[i]['p']));rows[i]['p_holm']=m
    out['cost'][K]=rows
    for r in rows:print(K,r,flush=True)
# ---- 2. is the theoretical threshold the best one?  price K, threshold computed for f*K ----
FAC=[.25,.5,.71,1,1.41,2,4];PR=[20,80,320];KS=sorted({round(f*K,4) for f in FAC for K in PR})
R=np.load(W+'R_thr.npy') if os.path.exists(W+'R_thr.npy') else add_static(evaluate('test','full',K=KS),'test');np.save(W+'R_thr.npy',R)
out['threshold']={K:[float((K*R[:,KS.index(round(f*K,4)),0]+w*R[:,KS.index(round(f*K,4)),1]).sum()) for f in FAC] for K in PR};out['threshold']['factors']=FAC;print(out['threshold'],flush=True)
# ---- 3. background loads priced at L minutes of the application's memory; best setting per policy ----
H=json.load(open('results/hysteresis.json'))
def tot(R,K,L):return (K*R[:,:,0]+w[:,None]*(R[:,:,1]+(L*R[:,:,2] if R.shape[2]>2 else 0)))[act].sum(0)
out['loadcost']={}
LS=[0,.25,.5,1,2,3,4,5,6,8,10]
for K in (80,):
    for k in POL+['WP-full']:out['loadcost'][k]=[float(tot(P[k],K,L).min()) for L in LS]
out['loadcost']['L']=LS
import hysteresis as hy
best=[np.inf]*len(LS);arg=[None]*len(LS)
for eta in (1,.5,.3,.1,.03,.01):
    f=W+f'R_hy_{eta}.npy';R=np.load(f) if os.path.exists(f) else hy.run(eta,[10,20,40,80,160]);np.save(W+f'R_hy_{eta}.npy',R)
    for j,L in enumerate(LS):
        t=tot(R,80,L)
        if t.min()<best[j]:best[j]=float(t.min());arg[j]=(eta,[10,20,40,80,160][int(t.argmin())])
out['loadcost']['WP-hyst']=best;out['loadcost']['WP-hyst-arg']=arg;print(out['loadcost'],flush=True)
out['inactive']={k:[G(P[k][:,i,1]),float((P[k][act][:,i,1]*MEM[act]).sum()/61440)] for k,i in {'FaasCache':3,'WP-full':6}.items()};print(out['inactive'])
json.dump(out,open('results/robust1.json','w'),indent=1)
