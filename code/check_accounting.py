"""Independent vectorised recomputation of fixed keep-alive, and event conservation for the hazard rows."""
import sys;sys.path.insert(0,'code')
from common import *
m=d['minute'].astype('i8');app=np.repeat(np.arange(N),np.diff(ptr));S0,S1=11520,20160
nx=np.full(len(m),10**9);s=app[1:]==app[:-1];nx[:-1][s]=m[1:][s];act=np.zeros(N,bool);act[app[m>=S0]]=True
t,r=load_base('base.bin')
for i,K in [(4,10),(8,60)]:
    w=np.maximum(0,np.minimum(np.minimum(m+K,nx-1),S1-1)-np.maximum(m+1,S0)+1)*act[app]
    prev=np.full(len(m),-10**9);prev[1:][s]=m[:-1][s];c=((m-prev)>K)&(m>=S0)
    print('Fixed',K,'cold',c.sum(),r[:,i,0].sum(),'waste',w.sum(),r[:,i,1].sum());assert c.sum()==r[:,i,0].sum() and w.sum()==r[:,i,1].sum()
k=np.memmap(W+'key_test.bin','u4','r');pos=sum(int((np.asarray(k[i:i+10**7])&1).sum()) for i in range(0,len(k),10**7));st=np.fromfile(W+'st_test.bin','i4').reshape(-1,4).sum(0)
print('row positives',pos,'+ hot',st[1]-st[2],'+ never',st[3],'=',pos+st[1]-st[2]+st[3],'events',st[0]);assert pos+st[1]-st[2]+st[3]==st[0]
