"""Stream every test app-minute through the hazard model(s); store hazards compactly.
score.py <S0> <S1> <tag> <model.txt> [...]"""
import sys,subprocess,time;sys.path.insert(0,'code')
from common import *
import lightgbm as lgb
NF=36
S0,S1,tag=sys.argv[1:4];ms=[(m.split('hazard_')[-1][:-4],lgb.Booster(model_file=m)) for m in sys.argv[4:]]
p=subprocess.Popen([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin',S0,S1,'1','1','1',W+f'st_{tag}.bin'],stdout=subprocess.PIPE,bufsize=1<<24)
fk=open(W+f'key_{tag}.bin','wb');fe=open(W+f'emp_{tag}.bin','wb');fh={n:open(W+f'haz_{tag}_{n}.bin','wb') for n,_ in ms}
n=0;t=time.time();tp=0;B=2_000_000*(NF+3)*4
while True:
    b=p.stdout.read(B)
    if not b:break
    x=np.frombuffer(b,'f4').reshape(-1,NF+3)
    ((x[:,0].astype('u4')<<16)|(x[:,1].astype('u4')<<1)|x[:,2].astype('u4')).tofile(fk)  # app,minute,label
    x[:,4].astype('f4').tofile(fe)                                                        # per-app empirical hazard
    for k,m in ms:
        t1=time.time();m.predict(x[:,3:],num_threads=16).astype('f4').tofile(fh[k]);tp+=time.time()-t1
    n+=len(x)
    if n%20_000_000<2_000_000:print(n,round(time.time()-t),'s',flush=True)
for f in [fk,fe,*fh.values()]:f.close()
assert p.wait()==0
print('rows',n,'total s',time.time()-t,'predict s',tp,'us/row',1e6*tp/n/len(ms))
