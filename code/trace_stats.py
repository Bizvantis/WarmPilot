import sys,json;sys.path.insert(0,'code')
from common import *
m=d['minute'];app=np.repeat(np.arange(N),np.diff(ptr));o={}
for nm,a,b in (('1-3',1,3),('4-7',4,7),('8',8,8),('9-14',9,14)):
    i=(m>=(a-1)*1440)&(m<b*1440);o[nm]=dict(apps=len(np.unique(app[i])),events=int(i.sum()),inv=int(d['count'][i].sum()));print(nm,o[nm])
f=np.array([m[ptr[a]] if ptr[a+1]>ptr[a] else 99999 for a in range(N)]);print('new apps in test',int(((f>=11520)&(f<20160)).sum()),'after day7',int(((f>=10080)&(f<20160)).sum()))
tr=d['trig']>0;print('no trigger info',int((tr.sum(1)==0).sum()),'mem quantiles',np.percentile(MEM,[5,25,50,75,95]),MEM.mean())
json.dump(o,open('results/trace_stats.json','w'))
