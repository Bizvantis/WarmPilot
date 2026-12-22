"""Leakage test: replace everything from minute c onward with random activity. Features of every row
up to and including minute c must be bit-identical; only labels from c onward may change."""
import sys,subprocess,os;sys.path.insert(0,'code')
from common import *
rng=np.random.default_rng(3);m=d['minute'];pick=rng.choice(np.flatnonzero(np.diff(ptr)>50),300,False)
T=W+'ct_';trig=d['trig'].astype('i4')[pick];trig.tofile(T+'t.bin')
def run(ev,c):
    np.concatenate([[0],np.cumsum([len(e) for e in ev])]).astype('i4').tofile(T+'p.bin');np.concatenate(ev).astype('i4').tofile(T+'m.bin')
    o=subprocess.run([W+'sim.exe','rows',T+'p.bin',T+'m.bin',T+'t.bin','11520',str(c+1),'1','1','1',T+'s.bin'],stdout=subprocess.PIPE,check=True).stdout
    return np.frombuffer(o,'f4').reshape(-1,39)
tot=0
for c in [11700,13007,15555,19001]:
    ev=[m[ptr[a]:ptr[a+1]] for a in pick];a=run(ev,c)
    ev2=[np.concatenate([e[e<c],c+np.flatnonzero(rng.random(20160-c)<.3)]) for e in ev];b=run(ev2,c)
    assert a.shape==b.shape and np.array_equal(a[:,:2],b[:,:2]) and np.array_equal(a[:,3:],b[:,3:],equal_nan=True)
    i=a[:,1]==c;print('cut',c,'rows',len(a),'rows at cut',i.sum(),'labels changed at cut',int((a[i,2]!=b[i,2]).sum()));assert (a[~i,2]==b[~i,2]).all();tot+=len(a)
print('PASS: no feature depends on the current or any future minute;',tot,'rows compared')
