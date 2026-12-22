"""Extra models for the robustness study. Nothing here uses test days for fitting, except 'retrain',
which for every test day uses only the four days before it.
  seed1..seed4        independent training samples and model seeds
  foldA, foldB        two-fold split by application; each half is later scored by the model that never saw it
  apps1, apps10       trained on a random 1% / 10% of the applications
  day9..day14         retrained daily on the preceding four days
  logit, mlp          other model classes on the same features"""
import sys,json,time;sys.path.insert(0,'code')
from train import *
import torch
PP,PN=.25,.04
BASE=dict(objective='binary',learning_rate=.1,num_leaves=127,min_data_in_leaf=500,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,num_threads=16,verbosity=-1)
fold=np.random.default_rng(2026).permutation(N)%2
order=np.random.default_rng(2027).permutation(N)
wt=lambda y:np.where(y>0,1/PP,1/PN)*PN
def gbdt(name,X,y,seed=1,minleaf=500):
    t=time.time();D=lgb.Dataset(X,y,weight=wt(y),feature_name=FEATS,free_raw_data=True)
    m=lgb.train({**BASE,'seed':seed,'min_data_in_leaf':minleaf},D,300);m.save_model(W+f'm_{name}.txt');print(name,len(X),round(time.time()-t),'s',flush=True)
def prep(X):
    """inputs for the linear model and the network: missing-value flags, log counts, cyclic clock"""
    X=X.copy();miss=np.isnan(X[:,[6,7,10,12,13,14,19,23,24]]);X=np.nan_to_num(X)
    i=[0,15,16,17,18,30];X[:,i]=np.log1p(X[:,i]);dl=X[:,12:15];X[:,12:15]=np.sign(dl)*np.log1p(np.abs(dl))
    a=2*np.pi*X[:,27]/60;b=2*np.pi*X[:,28]/24
    near=np.abs(dl)<.5
    return np.concatenate([X,miss,np.abs(X[:,12:15]),near,np.stack([np.sin(a),np.cos(a),np.sin(b),np.cos(b)],1)],1).astype('f4')
class Net(torch.nn.Module):
    def __init__(s,d,h):
        super().__init__();s.f=torch.nn.Linear(d,1) if not h else torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.ReLU(),torch.nn.Linear(h,h),torch.nn.ReLU(),torch.nn.Linear(h,1))
    def forward(s,x):return s.f(x)[:,0]
def neural(tr,va):
    torch.set_num_threads(8);A=prep(tr[:,3:]);mu=A.mean(0);sd=A.std(0)+1e-6;A=np.clip((A-mu)/sd,-8,8);B=np.clip((prep(va[:,3:])-mu)/sd,-8,8)
    A=torch.from_numpy(A);y=torch.from_numpy(tr[:,2].copy());w=torch.from_numpy(wt(tr[:,2]).astype('f4'));B=torch.from_numpy(B);yv=torch.from_numpy(va[:,2].copy());wv=torch.from_numpy(np.where(va[:,2]>0,1/.3,1/.05).astype('f4'))
    L=torch.nn.BCEWithLogitsLoss(reduction='none')
    for name,h,ep in (('logit',0,4),('mlp',64,8)):
        torch.manual_seed(0);m=Net(A.shape[1],h);o=torch.optim.Adam(m.parameters(),2e-3);best=9;t=time.time();n=len(A);st=ep*(n//8192+1);sc=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=st)
        for e in range(ep):
            p=torch.randperm(n)
            for i in range(0,n,8192):
                q=p[i:i+8192];l=(L(m(A[q]),y[q])*w[q]).mean();o.zero_grad();l.backward();o.step();sc.step()
            with torch.no_grad():v=float((L(m(B),yv)*wv).sum()/wv.sum())
            print(name,e,v,round(time.time()-t),'s',flush=True)
            if v<best:best=v;torch.save(dict(sd=m.state_dict(),h=h,mu=mu,std=sd,d=A.shape[1]),W+f'm_{name}.pt')
if __name__=='__main__':
    for k in range(1,5):
        tr=rows(4320,10080,PP,PN,1000+k,'st_tr.bin');gbdt(f'seed{k}',tr[:,3:],tr[:,2],1000+k)
    tr=rows(4320,10080,PP,PN,7,'st_tr.bin');a=tr[:,0].astype(int)
    for q,nm in ((0,'foldA'),(1,'foldB')):i=fold[a]==q;gbdt(nm,tr[i,3:],tr[i,2])
    rank=np.empty(N,int);rank[order]=np.arange(N)
    for f,nm,ml in ((.01,'apps1',50),(.10,'apps10',100)):i=rank[a]<f*N;gbdt(nm,tr[i,3:],tr[i,2],minleaf=ml)
    va=rows(10080,11520,.3,.05,11,'st_va.bin').copy();neural(tr,va);del tr,va
    for day in range(9,15):
        e=(day-1)*1440;tr=rows(e-5760,e,PP,PN,7,'st_tr.bin');gbdt(f'day{day}',tr[:,3:],tr[:,2])
