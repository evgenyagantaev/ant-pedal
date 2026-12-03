import numpy as np, itertools, sys
sys.path.insert(0,'/workspace/ant_pedal')
from sim import *
from multiprocessing import Pool
def f(a):
    kw,s=a
    o=run(P(T=4000,t_rev=0,**kw),s)
    x=o["frac_pedal"]; sm=np.convolve(x,np.ones(250)/250,'valid')[1250-250:]
    return x[1500:].mean(), sm.std(), o["food"][1500:].mean(), o["syrup_prod"][1500:].mean(), sm.max(), sm.min()
def line(pl,name,kw):
    a=np.array(pl.map(f,[(kw,s) for s in range(8)]))
    ct=np.array(pl.map(f,[(dict(kw,control=True,control_rate=a[:,3].mean()),s) for s in range(8)]))
    print(name,{k:v for k,v in kw.items() if k!='arch'},"ped %.3f±%.3f tsd %.3f [%.3f..%.3f] food %.2f | ctrl %.3f±%.3f tsd %.3f"%(a[:,0].mean(),a[:,0].std(),a[:,1].mean(),a[:,5].mean(),a[:,4].mean(),a[:,2].mean(),ct[:,0].mean(),ct[:,0].std(),ct[:,1].mean()),flush=True)
if __name__=="__main__":
    which=sys.argv[1]
    with Pool(8) as pl:
        if which=="a":
            for ss,eta in itertools.product((2.2,2.8,3.4),(2,0.7)):
                line(pl,"3a",dict(arch=4,S_star=ss,eta=eta))
        if which=="b":
            for eb,B in itertools.product((0.5,1.0),(200,600,1500)):
                line(pl,"3b",dict(arch=5,eta=eb,budget=B))
        if which=="d":
            for arch,lam,eta in itertools.product((7,8),(0.0003,0.001),(0.3,1.0)):
                line(pl,"3c-arch%d"%arch,dict(arch=arch,S_star=2.8,lam=lam,eta=eta))
        if which=="e":
            for tb,eta in itertools.product((10,25,50),(2,6,20)):
                line(pl,"arch3-fastbase",dict(arch=3,tau_b=tb,eta=eta))
        if which=="f":
            for eta in (3,6,10):
                line(pl,"3c-fast",dict(arch=7,tau_b=10,lam=0.001,S_star=2.8,eta=eta))
            for ss,eta in itertools.product((2.4,3.0),(6,10)):
                line(pl,"3a-fast",dict(arch=4,tau_b=10,S_star=ss,eta=eta))
            for eta in (3,6):
                line(pl,"3b-fast",dict(arch=5,tau_b=10,budget=1500,eta=eta))
        if which=="g":
            for B,eta in itertools.product((400,800),(3,6)):
                line(pl,"3b-fast",dict(arch=5,tau_b=10,budget=B,eta=eta))
            line(pl,"3fast-alone",dict(arch=3,tau_b=10,eta=3))
        if which=="c":
            for ss,eb,B in itertools.product((2.2,2.8,3.4),(0.5,1.0),(600,)):
                line(pl,"3c",dict(arch=6,S_star=ss,eta=eb,budget=B))
