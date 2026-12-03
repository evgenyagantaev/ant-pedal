import numpy as np, itertools
from sim import *
from multiprocessing import Pool
def f(a):
    kw,s=a
    o=run(P(T=6000,t_rev=0,**kw),s)
    x=o["frac_pedal"]
    return x[1500:].mean(), np.convolve(x,np.ones(300)/300,'valid')[1200:].std(), o["food"][1500:].mean(), o["syrup_prod"][1500:].mean()
with Pool(8) as pl:
    for c,ev,eta in itertools.product((0.1,0.2,0.4),(0.001,0.003),(0.3,1)):
        base=dict(c_syrup=c,evap=ev,eta=eta,tau_b=100)
        a3=np.array(pl.map(f,[(dict(arch=3,**base),s) for s in range(8)]))
        rate=a3[:,3].mean()
        ct=np.array(pl.map(f,[(dict(arch=3,control=True,control_rate=rate,**base),s) for s in range(8)]))
        print(base,"A3 ped %.3f±%.3f (tsd %.3f) food %.2f | ctrl %.3f±%.3f (tsd %.3f)"%(a3[:,0].mean(),a3[:,0].std(),a3[:,1].mean(),a3[:,2].mean(),ct[:,0].mean(),ct[:,0].std(),ct[:,1].mean()),flush=True)
