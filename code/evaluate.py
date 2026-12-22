"""Turn stored hazards into residency decisions and account for cold starts, waste and background loads."""
import sys,os;sys.path.insert(0,'code')
from common import *
KV=[1,2,5,10,20,40,80,160,320,640]
mm=MEM.mean()
def evaluate(tag,name,K=KV,memw=True,f=None,upto=None,chunk=20_000_000):
    """returns per-app arrays [N,len(K),3] excluding the fast path / never-resident parts (add_static)."""
    key=np.memmap(W+f'key_{tag}.bin','u4','r');hz=np.memmap(W+(f or f'haz_{tag}_{name}.bin'),'f4','r')
    n=min(len(key),len(hz),upto or 1<<60);R=np.zeros((N,len(K),3));pa=ps=py=-1;pw=np.zeros(len(K),bool)
    for i in range(0,n,chunk):
        k=np.asarray(key[i:min(n,i+chunk)]);h=np.asarray(hz[i:min(n,i+chunk)]);a=(k>>16).astype('i4');s=((k>>1)&32767).astype('i4');y=(k&1).astype(bool)
        odd=h/np.maximum(1-h,1e-9)*(mm/MEM[a] if memw else 1).astype('f4') if memw else h/np.maximum(1-h,1e-9)
        cont=np.empty(len(k),bool);cont[1:]=(a[1:]==a[:-1])&(s[1:]==s[:-1]+1);cont[0]=a[0]==pa and s[0]==ps+1
        prevy=np.empty(len(k),bool);prevy[1:]=y[:-1];prevy[0]=py==1
        for j,c in enumerate(K):
            w=odd*c>1
            R[:,j,0]+=np.bincount(a[y&~w],minlength=N);R[:,j,1]+=np.bincount(a[w&~y],minlength=N)
            q=np.empty(len(k),bool);q[1:]=w[:-1];q[0]=pw[j]
            R[:,j,2]+=np.bincount(a[w&cont&~q&~prevy],minlength=N);pw[j]=w[-1]
        pa,ps,py=a[-1],s[-1],int(y[-1])
    return R
def add_static(R,tag):
    st=np.fromfile(W+f'st_{tag}.bin','i4').reshape(-1,4)   # events, hot minutes, hot waste, never-resident cold
    R=R.copy();R[:,:,1]+=st[:,2:3];R[:,:,0]+=st[:,3:4];return R
def interp(x,xs,ys):
    """log-linear interpolation of cold starts ys at waste x along a policy's trade-off curve"""
    o=np.argsort(xs);xs=np.asarray(xs,float)[o];ys=np.asarray(ys,float)[o]
    return np.nan if x<xs[0] or x>xs[-1] else float(np.exp(np.interp(np.log(x),np.log(xs),np.log(ys))))
