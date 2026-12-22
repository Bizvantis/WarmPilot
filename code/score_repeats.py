"""Score every test row with the extra models, in the row order of key_test.bin."""
import sys,subprocess,time;sys.path.insert(0,'code')
from train_repeats import *
L=lambda n:lgb.Booster(model_file=W+f'm_{n}.txt');P=lambda m,x:m.predict(x,num_threads=16).astype('f4')
whole={n:L(n) for n in ('seed1','seed2','seed3','seed4','apps1','apps10')};fa,fb=L('foldA'),L('foldB');dm={k:L(f'day{k}') for k in range(9,15)}
def nn(n):
    c=torch.load(W+f'm_{n}.pt',weights_only=False);m=Net(c['d'],c['h']);m.load_state_dict(c['sd']);m.eval();return m,c['mu'],c['std']
nets={n:nn(n) for n in ('logit','mlp')};torch.set_num_threads(12)
names=[*whole,'fold','daily',*nets];fh={n:open(W+f'haz_test_{n}.bin','wb') for n in names};tm={n:0. for n in names}
p=subprocess.Popen([W+'sim.exe','rows',W+'ptr.bin',W+'min.bin',W+'trig.bin','11520','20160','1','1','1',W+'st_x.bin'],stdout=subprocess.PIPE,bufsize=1<<24)
key=np.memmap(W+'key_test.bin','u4','r');B=2_000_000*(NF+3)*4;n=0;t=time.time()
while True:
    b=p.stdout.read(B)
    if not b:break
    x=np.frombuffer(b,'f4').reshape(-1,NF+3);a=x[:,0].astype('i4');s=x[:,1].astype('i4');X=x[:,3:]
    k=(a.astype('u4')<<16)|(s.astype('u4')<<1)|x[:,2].astype('u4');assert (k==key[n:n+len(k)]).all()
    def put(nm,h,t0):h.astype('f4').tofile(fh[nm]);tm[nm]+=time.time()-t0
    for nm,m in whole.items():t0=time.time();put(nm,P(m,X),t0)
    t0=time.time();h=np.empty(len(X),'f4');i=fold[a]==0;h[i]=P(fb,X[i]) if i.any() else 0;h[~i]=P(fa,X[~i]) if (~i).any() else 0;put('fold',h,t0)
    t0=time.time();h=np.empty(len(X),'f4');dd=s//1440+1
    for q in np.unique(dd):i=dd==q;h[i]=P(dm[q],X[i])
    put('daily',h,t0)
    with torch.no_grad():
        Z=prep(X)
        for nm,(m,mu,sd) in nets.items():t0=time.time();put(nm,torch.sigmoid(m(torch.from_numpy(np.clip((Z-mu)/sd,-8,8)))).numpy(),t0)
    n+=len(x);print(n,round(time.time()-t),'s',flush=True)
for f in fh.values():f.close()
assert p.wait()==0 and n==len(key);print('done',tm)
