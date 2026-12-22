import sys,json,time,os,subprocess;sys.path.insert(0,'code')
from evaluate import *
import lightgbm as lgb
P=np.load('results/perapp.npz');o=json.load(open('results/final.json'));out={}
G=lambda v:float((v*MEM).sum()/61440)
WP=P['WP-full'];wx=[G(WP[:,i,1]) for i in range(WP.shape[1])];wy=WP[:,:,0].sum(0);wb=[G(WP[:,i,2]) for i in range(WP.shape[1])]
# break-even load cost: minutes of application memory per background load at which WarmPilot's saving at equal cold starts vanishes
out['breakeven']={}
for k,i in {'Fixed':4,'Hybrid':3,'SPES':3,'FaasCache':3,'LSTM':2,'CostWin':6}.items():
    R=P[k];y=R[:,i,0].sum();x=interp(y,wy,wx);b=interp(y,wy,wb);bb=G(R[:,i,2]) if R.shape[2]>2 else 0
    out['breakeven'][k]=dict(cold=float(y),waste_base=G(R[:,i,1]),waste_wp=x,load_wp=b,load_base=bb,minutes=(G(R[:,i,1])-x)/(b-bb) if b>bb else None)
h=json.load(open('results/hysteresis.json'))
out['hyst']={e:{str(X):dict(cold=interp(X,[r['waste'] for r in v],[r['cold'] for r in v]),bg=interp(X,[r['waste'] for r in v],[r['bg'] for r in v])) for X in (60000,80000)} for e,v in h.items()}
# one control round: all idle applications of a single minute
p=subprocess.run([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin','14400','14401','1','1','1',W+'st_x.bin'],stdout=subprocess.PIPE)
x=np.frombuffer(p.stdout,'f4').reshape(-1,39);X=np.ascontiguousarray(x[:,3:]).astype('f8');out['round']=dict(rows=len(X))
for n in ['full','light']:
    m=lgb.Booster(model_file=f'results/hazard_{n}.txt')
    for th in (1,8):
        t=[]
        for _ in range(30):
            a=time.perf_counter();m.predict(X,num_threads=th);t.append(time.perf_counter()-a)
        out['round'][f'{n}_{th}t_ms']=1000*float(np.median(t))
    out['round'][n+'_MB']=os.path.getsize(f'results/hazard_{n}.txt')/1e6
json.dump(out,open('results/extra.json','w'),indent=1);print(json.dumps(out,indent=1))
for k,v in o['strata'].items():print(k,v['apps'],int(v['events']),{a:(int(b['cold']),round(b['waste']),round(b['csr'],2),round(b['app'],1)) for a,b in v.items() if isinstance(b,dict)})
for k in ['Fixed','SPES','CostWin','WP-full','WP-light','WP-noperiod','WP-nohist','WP-notrig','WP-nomem','WP-emp']:print(k,[None if a!=a else round(a) for a in o['ablation'][k]],o['logloss'].get(k[3:]))
print([(r['setting'],int(r['cold']),round(r['waste'])) for r in o['curves']['WP-full']][-3:])
