"""Control interval and memory errors (main model), and every policy on each single test day."""
import sys,json,subprocess,os;sys.path.insert(0,'code')
from evaluate import *
out={};K=KV
G=lambda R:(R[:,:,1]*MEM[:,None]).sum(0)/61440
X0=(30000,50000,70000)
def at(R):return [interp(x,G(R),R[:,:,0].sum(0)) for x in X0]
# ---- the controller runs only every D minutes. While an application stays idle, its features for the coming minutes
# are known in advance, so each run plans D minutes ahead; an invocation between two runs keeps the container until the next run ----
def interval(D):
    key=np.memmap(W+'key_test.bin','u4','r');hz=np.memmap(W+'haz_test_full.bin','f4','r');R=np.zeros((N,len(KW),2));i=0;n=len(key)
    while i<n:
        j=min(n,i+20_000_000)
        if j<n:j=i+int(np.searchsorted(np.asarray(key[i:j])>>16,int(key[j-1]>>16)))
        k=np.asarray(key[i:j]);h=np.asarray(hz[i:j]);a=(k>>16).astype('i4');s=((k>>1)&32767).astype('i4');y=(k&1).astype(bool);L=len(k)
        odd=h/np.maximum(1-h,1e-9)*(mm/MEM[a]).astype('f4');cont=np.zeros(L,bool);cont[1:]=(a[1:]==a[:-1])&(s[1:]==s[:-1]+1)
        py=np.zeros(L,bool);py[1:]=y[:-1];py|=~cont;idx=np.arange(L)
        g=idx-np.maximum.accumulate(np.where(py,idx,0))+1;hold=g<=s%D          # invoked since the last run
        for q,c in enumerate(KW):
            wv=(odd*c>1)|hold
            R[:,q,0]+=np.bincount(a[y&~wv],minlength=N);R[:,q,1]+=np.bincount(a[wv&~y],minlength=N)
        i=j
    return add_static(R,'test')
KW=[5,10,20,40,80,160,320,640,1280]
out['interval']={}
for D in (1,2,3,5,10,15):R=interval(D);out['interval'][D]=at(R);print('interval',D,out['interval'][D],flush=True)
# ---- the controller sees a wrong memory size (log-normal error); accounting uses the true one ----
true=MEM.copy();import evaluate as E
out['memerr']={}
old=json.load(open('results/robust2.json'))['memerr'] if os.path.exists('results/robust2.json') else {}
for sg in (.25,.5,1.):
    if str(sg) in old:out['memerr'][sg]=old[str(sg)];continue
    v=[]
    for sd in range(3):
        E.MEM=true*np.exp(np.random.default_rng(100+sd).normal(0,sg,N));E.mm=E.MEM.mean();R=add_static(E.evaluate('test','full',K=[5,10,20,40,80,160,320,640]),'test');v.append(at(R))
    out['memerr'][sg]=v;print('memory error',sg,v,flush=True)
E.MEM=true;E.mm=true.mean()
json.dump(out,open('results/robust2.json','w'),indent=1)
