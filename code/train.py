"""Train the pooled discrete-time hazard model. Train: days 4-7, validation: day 8."""
import sys,subprocess,time;sys.path.insert(0,'code')
from common import *
import lightgbm as lgb
NF=36
FEATS=['idle_g','h_exact','h_pm2','mass_next10','log_ge','log_total','surv','r_exact','r_le1','r_surv','r_logmean','r_logstd',
 'd_last','d_last2','d_last3','act10','act60','act360','act1440','per5','per15','per30','per60','per60_pm2','day0','day_pm2','day_pm15',
 'min_of_hour','hour','weekend','age','has_timer','has_http','has_queue','other_trig','timer_only']
assert len(FEATS)==NF
def rows(S0,S1,pp,pn,seed,stats):
    p=subprocess.run([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin',str(S0),str(S1),str(pp),str(pn),str(seed),W+stats],stdout=subprocess.PIPE,check=True)
    return np.frombuffer(p.stdout,'f4').reshape(-1,NF+3)
if __name__=='__main__':
    t=time.time()
    PP,PN=.25,.04
    tr=rows(4320,10080,PP,PN,7,'st_tr.bin');va=rows(10080,11520,.3,.05,11,'st_va.bin')
    print('train',tr.shape,'pos',tr[:,2].mean(),'val',va.shape,time.time()-t,flush=True)
    w=lambda y,a,b:np.where(y>0,1/a,1/b)
    P=dict(objective='binary',learning_rate=.1,num_leaves=127,min_data_in_leaf=500,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,num_threads=16,seed=1,verbosity=-1)
    PER=[f for f in FEATS if f.startswith(('per','day')) or f in('min_of_hour','hour','weekend')]
    HIS=[f for f in FEATS if f.startswith(('h_','r_','d_last')) or f in('mass_next10','log_ge','log_total','surv')]
    TRG=FEATS[-5:]
    V={'full':([],{}),'noperiod':(PER,{}),'nohist':(HIS,{}),'notrig':(TRG,{}),'light':([],dict(num_leaves=31,num_iterations=100))}
    import json;log={}
    for name in sys.argv[1:] or V:
        drop,ov=V[name];X=tr[:,3:].copy();Xv=va[:,3:].copy()
        for f in drop:X[:,FEATS.index(f)]=0;Xv[:,FEATS.index(f)]=0   # constant columns are never split on
        D=lgb.Dataset(X,tr[:,2],weight=w(tr[:,2],PP,PN)*PN,feature_name=FEATS)
        VD=lgb.Dataset(Xv,va[:,2],weight=w(va[:,2],.3,.05)*.05,reference=D)
        t1=time.time();q={**P,**ov};n=q.pop('num_iterations',300)
        m=lgb.train(q,D,n,valid_sets=[VD],callbacks=[lgb.early_stopping(20,verbose=False)])
        m.save_model(f'results/hazard_{name}.txt',num_iteration=m.best_iteration)
        g=m.feature_importance('gain');o=np.argsort(-g)
        log[name]=dict(val_logloss=m.best_score['valid_0']['binary_logloss'],trees=m.best_iteration,train_s=time.time()-t1,n_train=len(X),gain={FEATS[i]:100*float(g[i]/g.sum()) for i in o if g[i]>0})
        print(name,{k:v for k,v in log[name].items() if k!='gain'},flush=True)
    json.dump(log,open('results/train_log.json','w'),indent=1)
