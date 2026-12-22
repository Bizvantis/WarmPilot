"""Final evaluation on the held-out days 9-14. Writes results/final.json and results/perapp.npz."""
import sys,json;sys.path.insert(0,'code')
from evaluate import *
EV=events(11520,20160);types,base=load_base('base.bin')
fc=np.fromfile(W+'fc.bin','i4').reshape(-1,N,2).transpose(1,0,2).astype(float);FC=[900,1100,1300,1500,1700,2000,2400]
cw=np.fromfile(W+'cw.bin','i4').reshape(N,10,3).astype(float)
l=np.load('results/lstm.npz');ls=np.stack([l['cold'],l['waste'],l['bg']],2);LQ=['25-75','10-90','5-95','2.5-97.5','1-99','0.5-99.5']
nf=len(FIX);nh=len(HR)
A={'Fixed':(base[:,:nf],FIX),'Hybrid':(base[:,nf:nf+nh],HR),'SPES':(base[:,nf+nh:],[f'{a}/{b}' for a,b in SP]),
   'FaasCache':(fc,FC),'LSTM':(ls,LQ),'CostWin':(cw,KV)}
KW=KV+[1280,2560,5120]
for nm in ['full','light','noperiod','nohist','notrig']:
    A['WP-'+nm]=(add_static(evaluate('test',nm,K=KW),'test'),KW);print(nm,flush=True)
A['WP-nomem']=(add_static(evaluate('test','full',K=KW,memw=False),'test'),KW)
A['WP-emp']=(add_static(evaluate('test','emp',K=KW,f='emp_test.bin'),'test'),KW)
np.savez('results/perapp.npz',EV=EV,types=types,**{k:v[0].astype('f4') for k,v in A.items()})
out={'events':float(EV.sum()),'apps':int((EV>0).sum())}
G=lambda R:(R[:,:,1]*MEM[:,None]).sum(0)/1024/60
out['curves']={k:[dict(setting=str(s),bg=float(R[:,i,2].sum()) if R.shape[2]>2 else None,**{a:float(b) for a,b in summ(R[:,i,0],R[:,i,1],EV).items()}) for i,s in enumerate(S)] for k,(R,S) in A.items()}
WP=A['WP-full'][0];wx,wy=G(WP),WP[:,:,0].sum(0)
def match(R,i,mask=None,wp=WP):
    m=slice(None) if mask is None else mask
    M=MEM[m];x=(R[m][:,i,1]*M).sum()/61440;y=R[m][:,i,0].sum()
    X=(wp[m][:,:,1]*M[:,None]).sum(0)/61440;Y=wp[m][:,:,0].sum(0)
    return x,y,1-interp(x,X,Y)/y,1-interp(y,Y,X)/x
rng=np.random.default_rng(0);act=np.flatnonzero(EV>0);boot=[rng.choice(act,len(act)) for _ in range(300)]
REF={'Fixed':FIX.index(10),'Hybrid':HR.index(240),'SPES':3,'FaasCache':3,'LSTM':2,'CostWin':6}
out['match']={}
for k,i in REF.items():
    R=A[k][0];x,y,dc,dw=match(R,i);b=np.array([match(R,i,s)[2:] for s in boot])
    out['match'][k]=dict(setting=str(A[k][1][i]),waste=x,cold=y,cold_red=dc,waste_red=dw,ci_c=np.nanpercentile(b[:,0],[2.5,97.5]).tolist(),ci_w=np.nanpercentile(b[:,1],[2.5,97.5]).tolist())
    print(k,out['match'][k],flush=True)
# reductions along the whole CostWin curve, and for every ablation against the full model
out['vs_costwin']=[dict(K=KV[i],**dict(zip(['waste','cold','dc','dw'],map(float,match(cw,i))))) for i in range(10)]
out['ablation']={k:[float(interp(x,G(A[k][0]),A[k][0][:,:,0].sum(0))) for x in (30000,50000,70000)] for k in A}
# strata
last_tr=np.zeros(N,bool)
m=d['minute'];c0=np.concatenate([[0],np.cumsum(m<10080)]);seen=(c0[ptr[1:]]-c0[ptr[:-1]])>0
tr=d['trig']>0;rate=EV/6
trig=np.where(tr[:,0]&(tr.sum(1)==1),0,np.where(tr[:,1]&(tr.sum(1)==1),1,np.where(tr[:,3]&(tr.sum(1)==1),2,3)))
S={'trigger':{n:trig==i for i,n in enumerate(['HTTP only','Timer only','Queue only','Mixed / other'])},
   'rate':{'<=1/day':rate<=1,'1-10/day':(rate>1)&(rate<=10),'10-100/day':(rate>10)&(rate<=100),'100-1000/day':(rate>100)&(rate<=1000),'>1000/day':rate>1000},
   'seen':{'Seen in days 1-7':seen,'First seen after day 7':~seen}}
KI=6 # K=80, the same price for every policy that takes one
out['strata']={}
for g,dct in S.items():
    for n,mask in dct.items():
        mk=mask&(EV>0);q={'apps':int(mk.sum()),'events':float(EV[mk].sum())}
        for k,i in {**REF,'WP-full':KI}.items():
            R=A[k][0][mk];q[k]=dict(cold=float(R[:,i,0].sum()),waste=float((R[:,i,1]*MEM[mk]).sum()/61440),csr=float(100*R[:,i,0].sum()/EV[mk].sum()),app=float(100*(R[:,i,0]/EV[mk]).mean()))
        out['strata'][f'{g}|{n}']=q
# calibration and discrimination of the hazard
edges=np.concatenate([[0],10.0**np.arange(-4,-.9,.5),np.arange(.2,1.01,.1)]);B=len(edges)-1
key=np.memmap(W+'key_test.bin','u4','r');out['rows']=len(key);out['logloss']={}
for q in ['full','emp','light','noperiod','nohist','notrig']:
    hz=np.memmap(W+('emp_test.bin' if q=='emp' else f'haz_test_{q}.bin'),'f4','r');T=np.zeros((3,B));ll=0.
    for i in range(0,len(key),10_000_000):
        h=np.asarray(hz[i:i+10_000_000]);y=np.asarray(key[i:i+10_000_000])&1;b=np.digitize(h,edges[1:-1])
        T+=[np.bincount(b,minlength=B),np.bincount(b,h,B),np.bincount(b,y,B)];p=np.clip(h,1e-6,1-1e-6);ll-=np.where(y>0,np.log(p),np.log(1-p)).sum(dtype='f8')
    out['logloss'][q]=float(ll/len(key))
    if q in('full','emp'):out['cal' if q=='full' else 'cal_emp']=[dict(n=int(n),pred=float(p/n),obs=float(o/n)) for n,p,o in T.T if n>0]
st=np.fromfile(W+'st_test.bin','i4').reshape(-1,4);out['static']=dict(hot_minutes=int(st[:,1].sum()),hot_waste=int(st[:,2].sum()),never_cold=int(st[:,3].sum()))
json.dump(out,open('results/final.json','w'),indent=1);print('done')
