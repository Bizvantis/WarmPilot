"""Independent checks of the 2021 experiment: a plain minute-by-minute replay in Python of Fixed-10 and WP-transfer (K=80),
the accounting of all minutes, and the cost with charged background loads. The evaluator does not count applications that are already
resident at the first test minute as loads (the replay does), hence the one-off difference that is asserted below.
Adds 'loads' (charged background loads, with and without hysteresis) to results/trace2021.json."""
import sys,json;sys.path.insert(0,'code')
from evaluate import *
import hysteresis as hy
J=json.load(open('results/trace2021.json'));S0,S1=11520,20160;m=d['minute'];C={k:{r['setting']:r for r in v} for k,v in J['curves'].items()}
key=np.fromfile(W+'key_test.bin','u4');hz=np.fromfile(W+'haz_test_transfer.bin','f4');H={(int(k>>16),int((k>>1)&32767)):h for k,h in zip(key,hz)}
r={'fix':[0,0,0],'wp':[0,0,0]};minutes=0
for a in range(N):
    e=np.zeros(20160,bool);e[m[ptr[a]:ptr[a+1]]]=1
    if not e[S0:].any():continue
    last=None;pf=pw=False
    for s in range(S1):
        if s>=S0:
            minutes+=1;g=None if last is None else s-last
            f=g is not None and g<=10
            w=g is not None and (e[s-60:s].sum()>=57 or (g<=2880 and (a,s) in H and H[a,s]*80>1-H[a,s]))
            for n,x,p in (('fix',f,pf),('wp',w,pw)):
                r[n][0]+=e[s] and not x;r[n][1]+=x and not e[s];r[n][2]+=x and not p and not e[s-1] and not (n=='wp' and s==S0)
            pf,pw=f,w
        if e[s]:last=s
for n,c in (('fix',C['Fixed']['10']),('wp',C['WP-transfer']['80'])):
    print(n,[int(x) for x in r[n]],'stored',c['cold'],c['waste']*60,c['bg']);assert int(r[n][0])==c['cold'] and abs(r[n][1]-c['waste']*60)<1e-6 and int(r[n][2])==c['bg']
act=events(S0,S1)>0;KH=[20,40,80,160,320]
HY={w:{eta:hy.run(eta,KH,w,False)[act].sum(0) for eta in (1,.5,.3,.1,.03,.01)} for w in ('transfer','refit')}
P=['Fixed','Hybrid','SPES','CostWin','WP-transfer','WP-refit'];J['loads']={str(L):{p:min(80*c['cold']+60*c['waste']+L*c['bg'] for c in C[p].values()) for p in P} for L in (0,.25,.5,1,2,3,4,5,6)}
for L in J['loads']:
    for w in HY:J['loads'][L]['WP-'+w+'-hyst'],J['loads'][L]['eta-'+w]=min((float(80*x[0]+x[1]+float(L)*x[2]),eta) for eta,R in HY[w].items() for x in R)
for L,v in J['loads'].items():
    b=min((v[p],p) for p in P[:4]);print(L,{p:(round(x) if x>9 else x) for p,x in v.items()},'| best baseline',b[1],'| saving with hysteresis: transfer %.1f%% refit %.1f%%'%tuple(100*(1-v[f'WP-{w}-hyst']/b[0]) for w in HY))
json.dump(J,open('results/trace2021.json','w'),indent=1);print('all checks passed')
