"""Every policy on each single test day (state carried over from the earlier days). Run after score_repeats.py."""
import sys,json,subprocess,os;sys.path.insert(0,'code')
from evaluate import *
os.environ['ACTIVE_FROM']='11520';S='sim3.exe' if os.path.exists(W+'sim3.exe') else 'sim.exe'
DAYS=range(9,15);g=lambda v:(v*MEM[:,None]).sum(0)/61440;C={}
run=lambda *a:subprocess.run([W+S,*map(str,a)],stdout=subprocess.PIPE,check=True).stdout
for D in DAYS:
    a,b=(D-1)*1440,D*1440
    run('policies',W+'ptr.bin',W+'min.bin',a,b,W+'d_b.bin');run('costwin',W+'ptr.bin',W+'min.bin',a,b,W+'mem.bin',W+'d_c.bin')
    run('rows',W+'ptr.bin',W+'min.bin',W+'trig.bin',a,b,0,0,1,W+f'st_d{D}.bin')
    subprocess.run([W+'fc.exe',W+'tptr.bin',W+'tapp.bin',W+'mem.bin',W+'d_f.bin',str(a),*'900 1100 1300 1500 1700 2000 2400'.split()],check=True)
    base=np.fromfile(W+'d_b.bin','i4').reshape(N,-1)[:,1:].reshape(N,-1,3).astype(float);cw=np.fromfile(W+'d_c.bin','i4').reshape(N,10,3).astype(float);fc=np.fromfile(W+'d_f.bin','i4').reshape(-1,N,2).transpose(1,0,2).astype(float)
    q=dict(Fixed=base[:,:12],Hybrid=base[:,12:17],SPES=base[:,17:],CostWin=cw);C[D]={k:(g(v[:,:,1]),v[:,:,0].sum(0)) for k,v in q.items()};C[D]['FaasCache>=']=(g(fc[:,:,1]),fc[:,:,0].sum(0));print(D,flush=True)
for D in DAYS:                                     # FaasCache is measured from day D to the end: take differences
    x=C[D]['FaasCache>='];z=C[D+1]['FaasCache>='] if D<14 else (0,0);C[D]['FaasCache']=(x[0]-z[0],x[1]-z[1])
for D in DAYS:del C[D]['FaasCache>=']
KW=KV+[1280,2560,5120]
for nm in ('full','daily','fold'):
    key=np.memmap(W+'key_test.bin','u4','r');hz=np.memmap(W+f'haz_test_{nm}.bin','f4','r');cold=np.zeros((6,len(KW)));waste=np.zeros((6,len(KW)))
    for i in range(0,len(key),20_000_000):
        k=np.asarray(key[i:i+20_000_000]);h=np.asarray(hz[i:i+20_000_000]);a=(k>>16).astype('i4');dd=((k>>1)&32767).astype('i4')//1440-8;y=(k&1).astype(bool);odd=h/np.maximum(1-h,1e-9)*(mm/MEM[a]).astype('f4');M=MEM[a]/61440
        for j,c in enumerate(KW):
            v=odd*c>1;cold[:,j]+=np.bincount(dd[y&~v],minlength=6);z=v&~y;waste[:,j]+=np.bincount(dd[z],M[z],6)
    for D in DAYS:
        st=np.fromfile(W+f'st_d{D}.bin','i4').reshape(-1,4);C[D]['WP-'+nm]=(waste[D-9]+(st[:,2]*MEM).sum()/61440,cold[D-9]+st[:,3].sum())
tot=json.load(open('results/final.json'))['curves']      # days must add up to the six-day totals
for k in ('Fixed','Hybrid','SPES','CostWin','FaasCache','WP-full'):
    s=sum(C[D][k][1] for D in DAYS);u=np.array([r['cold'] for r in tot[k]][:len(s)]);print(k,'six-day cold starts: sum of days',s[:3],'total',u[:3],'equal' if (s[:len(u)]==u).all() else 'DIFF',float(np.abs(s[:len(u)]/u-1).max()))
out={}
REF={'Fixed':4,'Hybrid':3,'SPES':3,'FaasCache':3,'CostWin':6}
for D in DAYS:
    out[D]={k:dict(waste=float(C[D][k][0][i]),cold=float(C[D][k][1][i]),**{f'red_{n}':1-interp(C[D][k][0][i],*C[D]['WP-'+n])/float(C[D][k][1][i]) for n in ('full','daily','fold')}) for k,i in REF.items()}
    out[D]['wp']={n:dict(cold=float(C[D]['WP-'+n][1][6]),waste=float(C[D]['WP-'+n][0][6]),at8k=interp(8000,*C[D]['WP-'+n])) for n in ('full','daily','fold')};out[D]['cw_at8k']=interp(8000,*C[D]['CostWin']);out[D]['events']=float(((d['minute']>=(D-1)*1440)&(d['minute']<D*1440)).sum())
    print(D,json.dumps(out[D]))
json.dump(out,open('results/daily.json','w'),indent=1,default=float)
