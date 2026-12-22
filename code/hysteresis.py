"""Residency hysteresis: load when K*h/(1-h)*(mbar/m) > 1, unload only when it falls below eta."""
import sys,json;sys.path.insert(0,'code')
from evaluate import *
def run(eta,K,name='full',memw=True):
    key=np.memmap(W+'key_test.bin','u4','r');hz=np.memmap(W+f'haz_test_{name}.bin','f4','r');R=np.zeros((N,len(K),3));i=0;n=len(key)
    while i<n:
        j=min(n,i+20_000_000)
        if j<n:                                   # cut at an application boundary
            a1=int(key[j-1]>>16);j=i+int(np.searchsorted(np.asarray(key[i:j])>>16,a1))
        k=np.asarray(key[i:j]);h=np.asarray(hz[i:j]);a=(k>>16).astype('i4');s=((k>>1)&32767).astype('i4');y=(k&1).astype(bool);L=len(k)
        odd=h/np.maximum(1-h,1e-9)*((mm/MEM[a]).astype('f4') if memw else 1)
        cont=np.zeros(L,bool);cont[1:]=(a[1:]==a[:-1])&(s[1:]==s[:-1]+1)
        py=np.zeros(L,bool);py[1:]=y[:-1];py|=~cont      # container exists after an invocation or a fast-path minute
        idx=np.arange(L)
        for q,c in enumerate(K):
            o=odd*c;on=o>1;off=o<eta;dec=on|off|py       # undecided minutes copy the previous state
            f=np.maximum.accumulate(np.where(dec,idx,0));w=(on|(py&~off))[f]
            R[:,q,0]+=np.bincount(a[y&~w],minlength=N);R[:,q,1]+=np.bincount(a[w&~y],minlength=N)
            pw=np.zeros(L,bool);pw[1:]=w[:-1];R[:,q,2]+=np.bincount(a[w&cont&~pw&~py],minlength=N)
        i=j
    return add_static(R,'test')
if __name__=='__main__':
    ev=events(11520,20160);o={}
    for eta in [1,.3,.1,.03,.01]:
        R=run(eta,[20,40,80,160,320,640]);o[eta]=[dict(K=c,bg=float(R[:,q,2].sum()),**{x:float(v) for x,v in summ(R[:,q,0],R[:,q,1],ev).items()}) for q,c in enumerate([20,40,80,160,320,640])]
        for r in o[eta]:print(eta,{k:round(v,3) for k,v in r.items()},flush=True)
    json.dump(o,open('results/hysteresis.json','w'),indent=1)
