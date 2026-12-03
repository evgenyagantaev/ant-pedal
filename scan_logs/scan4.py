import numpy as np, itertools, sys
from sim import *
from multiprocessing import Pool
def f(a):
    kw,s=a
    o=run(P(T=3000,t_rev=0,**kw),s)
    m=slice(2000,3000)
    return o["frac_pedal"][m].mean(), o["frac_feeder"][m].mean(), o["food"][m].mean()
with Pool(8) as pl:
    for c,ev,eta in itertools.product((0.1,0.2),(0.003,0.01),(0.5,2,6)):
        base=dict(c_syrup=c,tau_b=150,eta=eta,evap=ev)
        a3=np.array(pl.map(f,[(dict(arch=3,**base),s) for s in range(8)]))
        rate=a3[:,2].mean()
        ct=np.array(pl.map(f,[(dict(arch=3,control=True,control_rate=rate,**base),s) for s in range(8)]))
        print(base,"A3 ped %.3f±%.3f food %.2f | ctrl ped %.3f±%.3f"%(a3[:,0].mean(),a3[:,0].std(),rate,ct[:,0].mean(),ct[:,0].std()),flush=True)
