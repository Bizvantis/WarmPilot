"""Repeated training, unseen applications, training size, model class: trade-off curves and hazard quality."""
import sys,json;sys.path.insert(0,'code')
from evaluate import *
P=dict(np.load('results/perapp.npz'));KW=KV+[1280,2560,5120];out={};X0=(30000,50000,70000)
G=lambda R:(R[:,:,1]*MEM[:,None]).sum(0)/61440
REF={'Fixed':4,'FaasCache':3,'SPES':3,'LSTM':2,'Hybrid':3,'CostWin':6};act=np.flatnonzero(P['EV']>0);rng=np.random.default_rng(0);boot=[rng.choice(act,len(act)) for _ in range(300)]
def red(R,k,i,m=None):
    m=slice(None) if m is None else m;M=MEM[m];B=P[k][m][:,i];x=(B[:,1]*M).sum()/61440;y=B[:,0].sum();U=(R[m][:,:,1]*M[:,None]).sum(0)/61440;V=R[m][:,:,0].sum(0)
    return 1-interp(x,U,V)/y,1-interp(y,V,U)/x
VAR=['full','seed1','seed2','seed3','seed4','fold','daily','apps1','apps10','logit','mlp']
for nm in VAR:
    R=add_static(evaluate('test',nm,K=KW),'test');np.save(W+f'R_{nm}.npy',R.astype('f4'))
    out[nm]=dict(at=[interp(x,G(R),R[:,:,0].sum(0)) for x in X0],k80=[float(R[:,6,0].sum()),float(G(R)[6])],red={k:red(R,k,i) for k,i in REF.items()})
    if nm=='fold':
        for k,i in REF.items():b=np.array([red(R,k,i,s) for s in boot]);out[nm]['red'][k]=[*out[nm]['red'][k],np.nanpercentile(b[:,0],[2.5,97.5]).tolist(),np.nanpercentile(b[:,1],[2.5,97.5]).tolist()]
    print(nm,out[nm],flush=True)
# hazard quality
edges=np.concatenate([[0],10.0**np.arange(-5,-.9,.25),np.arange(.2,1.01,.1)]);nb=len(edges)-1
key=np.memmap(W+'key_test.bin','u4','r');out['quality']={}
for q in VAR+['emp','light']:
    hz=np.memmap(W+('emp_test.bin' if q=='emp' else f'haz_test_{q}.bin'),'f4','r');T=np.zeros((3,nb));ll=br=0.;H1=np.zeros(200001);H0=np.zeros(200001)
    for i in range(0,len(key),10_000_000):
        h=np.asarray(hz[i:i+10_000_000]).astype('f8');y=np.asarray(key[i:i+10_000_000])&1;b=np.digitize(h,edges[1:-1]);T+=[np.bincount(b,minlength=nb),np.bincount(b,h,nb),np.bincount(b,y,nb)]
        p=np.clip(h,1e-6,1-1e-6);ll-=np.where(y>0,np.log(p),np.log(1-p)).sum();br+=((h-y)**2).sum()
        r=((np.log(p/(1-p))+14)/28*200000).astype(int);H1+=np.bincount(r[y>0],minlength=200001);H0+=np.bincount(r[y==0],minlength=200001)
    n=len(key);auc=float((H1*(np.cumsum(H0)-H0/2)).sum()/H1.sum()/H0.sum());out['quality'][q]=dict(logloss=ll/n,brier=br/n,ece=float(np.abs(T[1]-T[2]).sum()/n),auc=auc,base=float(H1.sum()/n));print(q,out['quality'][q],flush=True)
json.dump(out,open('results/robust3.json','w'),indent=1,default=float)
