"""Write the binary inputs of the C programs into the work folder."""
import sys;sys.path.insert(0,'code')
from common import *
m=d['minute'];app=np.repeat(np.arange(N),np.diff(ptr));o=np.argsort(m,kind='stable')
ptr.astype('i4').tofile(W+'ptr.bin');m.astype('i4').tofile(W+'min.bin');d['trig'].astype('i4').tofile(W+'trig.bin')
app[o].astype('i4').tofile(W+'tapp.bin');np.searchsorted(m[o],np.arange(20161)).astype('i4').tofile(W+'tptr.bin');MEM.astype('f4').tofile(W+'mem.bin')
