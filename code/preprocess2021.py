"""Convert the Azure Functions 2021 trace to the format of azure2019_apps.npz.
An event is a minute in which at least one invocation of the application starts (end time minus duration).
The trace has no trigger types and no memory sizes: triggers are set to zero, memory to missing.
Usage: python -I preprocess2021.py <trace.txt> <out.npz>"""
import sys
import numpy as np
import pandas as pd
d=pd.read_csv(sys.argv[1]);t=(d.end_timestamp-d.duration).to_numpy();neg=int((t<0).sum());late=int((t>=20160*60).sum())
ok=(t>=0)&(t<20160*60);a,names=pd.factorize(d.app);n=len(names)
u,c=np.unique(a[ok].astype('i8')*20160+(t[ok]//60).astype('i8'),return_counts=True)
app=(u//20160).astype('i4');minute=(u%20160).astype('i4')
np.savez_compressed(sys.argv[2],ptr=np.searchsorted(app,np.arange(n+1)),minute=minute,count=c,trig=np.zeros((n,7),'i4'),mem=np.full(n,np.nan))
f=d.groupby(['app','func']).ngroups
print('apps',n,'functions',f,'invocations',len(d),'active minutes',len(u),'started before 0:',neg,'after day 14:',late,'last end',d.end_timestamp.max()/86400)
print('duration >60 s: %.2f%%'%(100*(d.duration>60).mean()),'quantiles',d.duration.quantile([.5,.9,.99]).tolist())
