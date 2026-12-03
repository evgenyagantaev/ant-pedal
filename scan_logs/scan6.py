import numpy as np, itertools
from sim import *
from multiprocessing import Pool
def f(a):
    kw,s=a
    o=run(P(T=6000,t_rev=0,**kw),s)
    x=o["frac_pedal"]
    return x[1000:].mean(), np.convolve(x,np.ones(300)/300,'valid')[700:].std(), o["food"][1000:].mean(), o["syrup_prod"][1000:].mean()
with Pool(8) as pl:
    for sd,dl,tb,eta in itertools.product((0.0,0.1),(0.01,0.05),(100,300),(1,3)):
        base=dict(syrup_decay=sd,delta=dl,alpha=0.05*dl/0.01,tau_b=tb,eta=eta)
        a3=np.array(pl.map(f,[(dict(arch=3,**base),s) for s in range(8)]))
        rate=a3[:,3].mean()
        ct=np.array(pl.map(f,[(dict(arch=3,control=True,control_rate=rate,**base),s) for s in range(8)]))
        a0=np.array(pl.map(f,[(dict(arch=0,**base),s) for s in range(4)]))
        print(base,"A3 ped %.3f±%.3f (tsd %.3f) food %.2f | ctrl %.3f±%.3f | A0 %.3f"%(a3[:,0].mean(),a3[:,0].std(),a3[:,1].mean(),a3[:,2].mean(),ct[:,0].mean(),ct[:,0].std(),a0[:,0].mean()),flush=True)
