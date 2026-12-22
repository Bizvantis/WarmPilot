"""Model time of one control round against the number of idle applications. Run on an otherwise idle machine."""
import sys,subprocess,time,json;sys.path.insert(0,'code')
from evaluate import *
import lightgbm as lgb
p=subprocess.run([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin','14400','14401','1','1','1',W+'st_x.bin'],stdout=subprocess.PIPE)
X=np.frombuffer(p.stdout,'f4').reshape(-1,39)[:,3:].astype('f8');X=np.ascontiguousarray(X);out={}
for nm in ('full','light'):
    m=lgb.Booster(model_file=f'results/hazard_{nm}.txt')
    for n in (1000,5000,17102,50000,100000):
        Z=np.ascontiguousarray(np.tile(X,(n//len(X)+1,1))[:n])
        for th in (1,8):
            t=[]
            for _ in range(20):a=time.perf_counter();m.predict(Z,num_threads=th);t.append(time.perf_counter()-a)
            out[f'{nm}_{n}_{th}']=[1000*float(np.mean(t)),1000*float(np.std(t,ddof=1))];print(nm,n,th,out[f'{nm}_{n}_{th}'],flush=True)
# feature computation (C, one core): rows of one whole day, per application-minute
t=time.perf_counter();p=subprocess.Popen([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin','11520','12960','1','1','1',W+'st_x.bin'],stdout=subprocess.PIPE,bufsize=1<<24);n=0
while True:
    b=p.stdout.read(1<<24)
    if not b:break
    n+=len(b)
out['feature_us']=1e6*(time.perf_counter()-t)/(n/156);print('feature us per row (incl. replay of history)',out['feature_us']);json.dump(out,open('results/scaling.json','w'),indent=1)
