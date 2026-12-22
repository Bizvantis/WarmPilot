"""Second trace (Azure Functions 2021): same split, same settings, same evaluation as the main experiment.
WP-transfer: the 2019 model without trigger features, unchanged. WP-refit: the same recipe fitted to days 4-7 of 2021.
LSTM: the network trained on 2019, unchanged. Memory sizes are missing in this trace, so all applications count equally.
Needs WARMPILOT_DATA=data/azure2021_apps.npz, a separate WARMPILOT_WORK folder with sim.exe (-DDOW=6) and fc.exe,
and the LSTM weights lstm2019.pt written by LSTM_SAVE=... lstm.py. Writes results/trace2021.json."""
import sys,json,subprocess,os;sys.path.insert(0,'code')
assert '2021' in os.environ['WARMPILOT_DATA']
from evaluate import *
from train import rows,FEATS
import lightgbm as lgb,torch
from scipy.stats import wilcoxon
S0,S1=11520,20160;run=lambda *a:subprocess.run([str(x) for x in a],check=True)
subprocess.run([sys.executable,'code/prepare_bins.py'],check=True)
run(W+'sim.exe','policies',W+'ptr.bin',W+'min.bin',S0,S1,W+'base.bin');run(W+'sim.exe','costwin',W+'ptr.bin',W+'min.bin',S0,S1,W+'mem.bin',W+'cw.bin')
CAP=[2,4,6,8,10,15,20,30,40,60,80]     # number of resident applications (1 GB each)
run(W+'fc.exe',W+'tptr.bin',W+'tapp.bin',W+'mem.bin',W+'fc.bin',S0,*CAP)
EV=events(S0,S1);act=EV>0;types,base=load_base('base.bin');nf,nh=len(FIX),len(HR)
fc=np.fromfile(W+'fc.bin','i4').reshape(-1,N,2).transpose(1,0,2).astype(float);cw=np.fromfile(W+'cw.bin','i4').reshape(N,10,3).astype(float)
# ---- hazard models ----
tr=rows(4320,10080,1,1,7,'st_tr.bin');va=rows(10080,11520,1,1,11,'st_va.bin');print('train rows',len(tr),'positive',int(tr[:,2].sum()))
D=lgb.Dataset(tr[:,3:],tr[:,2],feature_name=FEATS);V=lgb.Dataset(va[:,3:],va[:,2],reference=D)
refit={}
for seed in range(1,6):                # 100 = minimum leaf size already used for small samples in the paper
    refit[seed]=lgb.train(dict(objective='binary',learning_rate=.1,num_leaves=127,min_data_in_leaf=100,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,num_threads=8,seed=seed,verbosity=-1),D,300,valid_sets=[V],callbacks=[lgb.early_stopping(20,verbose=False)])
te=rows(S0,S1,1,1,1,'st_test.bin');print('test rows',len(te));y=te[:,2]
((te[:,0].astype('u4')<<16)|(te[:,1].astype('u4')<<1)|y.astype('u4')).tofile(W+'key_test.bin')
KW=KV+[1280,2560,5120];out={};A={}
def put(name,h):
    h.astype('f4').tofile(W+f'haz_test_{name}.bin');A['WP-'+name]=(add_static(evaluate('test',name,K=KW,memw=False),'test'),KW)
    p=np.clip(h,1e-6,1-1e-6);out.setdefault('hazard',{})[name]=dict(logloss=float(-np.where(y>0,np.log(p),np.log(1-p)).mean()),pred=float(h.mean()),obs=float(y.mean()))
put('transfer',lgb.Booster(model_file='results/hazard_notrig.txt').predict(te[:,3:]))
for s in refit:put('refit' if s==1 else f'refit{s}',refit[s].predict(te[:,3:]))
# ---- LSTM trained on 2019 ----
src=open('code/lstm.py').read();a=src.index('class Net');b=src.index('def loss');ns=dict(torch=torch);exec("QS=torch.tensor([.005,.01,.025,.05,.10,.25,.50,.75,.90,.95,.975,.99,.995])\n"+src[a:b],ns)
net=ns['Net']();net.load_state_dict(torch.load(W+'lstm2019.pt'))
PAIRS=[(5,7),(4,8),(3,9),(2,10),(1,11),(0,12)];L=16;m=d['minute'].astype('i8');app=np.repeat(np.arange(N),np.diff(ptr));gap=np.zeros(len(m),'i8');gap[1:]=m[1:]-m[:-1]
first=np.zeros(len(m),bool);first[ptr[:-1][np.diff(ptr)>0]]=True;gap[first]=0;lg=np.log1p(gap).astype('f4')
nxt=np.full(len(m),S1+10**6,'i8');sm=app[1:]==app[:-1];nxt[:-1][sm]=m[1:][sm];s=np.flatnonzero(nxt>S0)
k=s[:,None]-np.arange(L-1,-1,-1)[None];ok=k>ptr[app[s]][:,None];t=m[s];x=torch.from_numpy(np.where(ok,lg[np.maximum(k,0)],0).astype('f4')[:,:,None])
c=torch.from_numpy(np.stack([f(2*np.pi*(t%q)/q) for q in (1440,60) for f in (np.sin,np.cos)],1).astype('f4'))
with torch.no_grad():q=np.expm1(np.sort(net(x,c).numpy(),1).astype('f8'))
g=nxt[s]-t;ls=np.zeros((N,6,2))
for p,(i,j) in enumerate(PAIRS):
    lo=np.maximum(np.floor(q[:,i]),1);hi=np.maximum(np.ceil(q[:,j]),lo);ls[:,p,0]=np.bincount(app[s],(nxt[s]<S1)&((g<lo)|(g>hi)),N)
    ls[:,p,1]=np.bincount(app[s],np.maximum(0,np.minimum(np.minimum(hi,g-1),S1-1-t)-np.maximum(lo,S0-t)+1),N)
fm=m[first];ls[app[first][(fm>=S0)&(fm<S1)],:,0]+=1
A={'Fixed':(base[:,:nf],FIX),'FaasCache':(fc,CAP),'SPES':(base[:,nf+nh:],[f'{a}/{b}' for a,b in SP]),'LSTM':(ls,['25-75','10-90','5-95','2.5-97.5','1-99','0.5-99.5']),'Hybrid':(base[:,nf:nf+nh],HR),'CostWin':(cw,KV),**A}
hrs=lambda R:R[act][:,:,1].sum(0)/60     # application-hours of idle residency of applications active in the test period
tot=lambda R,K:(K*R[:,:,0]+R[:,:,1])[act]
out.update(apps=N,active=int(act.sum()),events=float(EV.sum()),train_rows=len(tr),test_rows=len(te))
out['curves']={k:[dict(setting=str(v),cold=float(R[act][:,i,0].sum()),waste=float(hrs(R)[i]),bg=float(R[act][:,i,2].sum()) if R.shape[2]>2 else None,p75=float(100*np.percentile(R[act][:,i,0]/EV[act],75)),mean=float(100*(R[act][:,i,0]/EV[act]).mean())) for i,v in enumerate(S)] for k,(R,S) in A.items()}
REF={'Fixed':FIX.index(10),'FaasCache':None,'SPES':3,'LSTM':2,'Hybrid':HR.index(240),'CostWin':6};idx=np.flatnonzero(act);rng=np.random.default_rng(2026);B=[rng.choice(idx,len(idx)) for _ in range(1000)]
out['match']={};out['cost']={}
for w in ('WP-transfer','WP-refit'):
    P=A[w][0];o={}
    for b,i in REF.items():
        R=A[b][0]
        if i is None:i=int(np.argmin(np.abs(hrs(R)-hrs(A['Fixed'][0])[4])))      # capacity with about the memory of the 10-minute timer
        def f(s):x=R[s,i,1].sum();yy=R[s,i,0].sum();X=P[s][:,:,1].sum(0);Y=P[s][:,:,0].sum(0);return 1-interp(x,X,Y)/yy,1-interp(yy,Y,X)/x
        z=np.array([f(q) for q in B]);dc,dw=f(idx);o[b]=dict(setting=str(A[b][1][i]),cold=float(R[act,i,0].sum()),waste=float(R[act,i,1].sum()/60),cold_red=float(dc),waste_red=float(dw),ci_c=np.nanpercentile(z[:,0],[2.5,97.5]).tolist(),ci_w=np.nanpercentile(z[:,1],[2.5,97.5]).tolist(),nan=float(np.isnan(z).mean()))
    out['match'][w]=o;out['cost'][w]={}
    for K in (20,80,320):
        cwp=tot(P,K)[:,KW.index(K)];r=[]
        for b in REF:
            T=tot(A[b][0],K);i=int(T.sum(0).argmin());c=T[:,i];pos=np.full(N,-1);pos[idx]=np.arange(len(idx));z=[1-cwp[pos[q]].sum()/c[pos[q]].sum() for q in B];dl=c-cwp
            r.append(dict(policy=b,setting=str(A[b][1][i]),cost=float(c.sum()),wp=float(cwp.sum()),red=float(1-cwp.sum()/c.sum()),ci=np.percentile(z,[2.5,97.5]).tolist(),p=float(wilcoxon(dl).pvalue),better=float((dl>1e-9).mean()),tie=float((np.abs(dl)<=1e-9).mean()),worse=float((dl<-1e-9).mean())))
        h=0
        for j,e in enumerate(sorted(r,key=lambda e:e['p'])):h=max(h,min(1,(6-j)*e['p']));e['p_holm']=h
        out['cost'][w][K]=r
out['refit_seeds']={K:[float(tot(A['WP-refit' if s==1 else f'WP-refit{s}'][0],K)[:,KW.index(K)].sum()) for s in refit] for K in (20,80,320)}
json.dump(out,open('results/trace2021.json','w'),indent=1)
for k,v in out['curves'].items():
    if not k.startswith('WP-refit') or k=='WP-refit':print(k,[(r['setting'],int(r['cold']),round(r['waste'])) for r in v])
print(out['hazard'],out['refit_seeds'])
for w in out['match']:
    print('\n'+w)
    for b,r in out['match'][w].items():print(' ',b,r['setting'],'cold -%.1f%% [%.1f,%.1f]  memory -%.1f%% [%.1f,%.1f]'%tuple(100*v for v in (r['cold_red'],*r['ci_c'],r['waste_red'],*r['ci_w'])),'nan',round(r['nan'],2))
    for K,r in out['cost'][w].items():print(' K',K,[(e['policy'],e['setting'],'%.1f%% [%.1f,%.1f] p=%.1g'%(100*e['red'],*[100*c for c in e['ci']],e['p_holm']),round(e['better'],2),round(e['worse'],2)) for e in r])
