"""Timeline of one application for the illustration figure: hazard, threshold and residency of three policies."""
import sys,json;sys.path.insert(0,'code')
from evaluate import *
key=np.memmap(W+'key_test.bin','u4','r');hz=np.memmap(W+'haz_test_full.bin','f4','r')
MIN=d['minute']
def rows_of(a):
    lo=np.searchsorted(key,np.uint32(a<<16));hi=np.searchsorted(key,np.uint32((a+1)<<16));k=np.asarray(key[lo:hi]);return ((k>>1)&32767).astype(int),np.asarray(hz[lo:hi])
def timeline(a,K=80,S0=11520,S1=20160):
    e=MIN[ptr[a]:ptr[a+1]].astype(int);act=np.zeros(20160,bool);act[e]=True;c=K*mm/MEM[a];s,h=rows_of(a);H=np.full(20160,np.nan);H[s]=h
    wp=np.zeros(20160,bool);wp[s]=h/np.maximum(1-h,1e-9)*c>1
    cs=np.concatenate([[0],np.cumsum(act)])
    g=np.zeros(20160,int);last=-1
    for t in range(20160):
        g[t]=t-last if last>=0 else 0
        if act[t]:last=t
    hot=np.array([t>=60 and cs[t]-cs[t-60]>=57 for t in range(20160)]);wp|=hot&(g>0)
    fx=(g>0)&(g<=10);cw=np.zeros(20160,bool);A,B=1,int(c+.5);hist=np.zeros(1442);tot=0;last=-1
    for t in range(20160):
        if t>=S0 and t%60==0 and tot>=4:
            sv=tot-np.cumsum(hist[1:1441]);x=sv-c*hist[1:1441];best=0;cur=0;st=1;A,B=1,0
            for i,v in enumerate(x,1):
                if cur>=0:cur=0;st=i
                cur+=v
                if cur<best:best=cur;A,B=st,i
        cw[t]=g[t]>0 and A<=g[t]<=B
        if act[t]:
            if last>=0:hist[min(t-last,1441)]+=1;tot+=1
            last=t
    return act,H,1/(1+c),dict(Fixed=fx,CostWin=cw,WarmPilot=wp)
if __name__=='__main__':
    P=dict(np.load('results/perapp.npz'));tr=d['trig'];ev=P['EV'];c=[]
    for a in np.flatnonzero((ev>150)&(ev<500)&(tr[:,1]>0)&(tr[:,0]>0)):
        m=MIN[ptr[a]:ptr[a+1]];gp=np.diff(m[m>=11520]);v,n=np.unique(gp,return_counts=True)
        if 0.1<(gp<10).mean()<.5 and v[n.argmax()] in (30,60) and .2<n.max()/len(gp)<.7:c.append(a)
    print(len(c))
    for a in c[:14]:print(a,int(ev[a]),round(MEM[a]),'cold/waste fixed',P['Fixed'][a,4,:2],'cw',P['CostWin'][a,6,:2],'wp',P['WP-full'][a,6,:2],tr[a])
