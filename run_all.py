import numpy as np, pickle, time
from multiprocessing import Pool
from sim import *
NS = 16
def job(a):
    name, kw, s = a
    o = run(P(snapshot=(s == 0 and name in ("ARCH3", "ARCH3_ctrl")), **kw), 1000 + s)
    return name, s, o
if __name__ == "__main__":
    t0 = time.time()
    cfgs = {"ARCH0": dict(arch=0), "ARCH1": dict(arch=1), "ARCH2": dict(arch=2), "ARCH3": dict(arch=3)}
    jobs = [(n, kw, s) for n, kw in cfgs.items() for s in range(NS)]
    with Pool(8) as pl:
        res = pl.map(job, jobs)
    R = {n: [None] * NS for n in cfgs}
    for n, s, o in res: R[n][s] = o
    # контрольный сироп: интенсивность = средняя скорость выдачи сиропа в ARCH3 до реверсала (окно 3000-4000)
    rate3 = np.mean([o["syrup_prod"][3000:4000].mean() for o in R["ARCH3"]])
    rate0 = np.mean([o["syrup_prod"][3000:4000].mean() for o in R["ARCH0"]])
    print("control rates", rate3, rate0)
    rate1 = np.mean([o["syrup_prod"][3000:4000].mean() for o in R["ARCH1"]])
    rate2 = np.mean([o["syrup_prod"][3000:4000].mean() for o in R["ARCH2"]])
    cj = [("ARCH1_ctrl", dict(arch=1, control=True, control_rate=rate1), s) for s in range(NS)] + \
         [("ARCH2_ctrl", dict(arch=2, control=True, control_rate=rate2), s) for s in range(NS)] + [("ARCH3_ctrl", dict(arch=3, control=True, control_rate=rate3), s) for s in range(NS)] + \
         [("ARCH0_ctrl", dict(arch=0, control=True, control_rate=rate0), s) for s in range(NS)]
    with Pool(8) as pl:
        res = pl.map(job, cj)
    for k in ("ARCH3_ctrl", "ARCH0_ctrl", "ARCH1_ctrl", "ARCH2_ctrl"): R[k] = [None] * NS
    for n, s, o in res: R[n][s] = o
    pickle.dump(dict(R=R, rate3=rate3, rate0=rate0, rate1=rate1, rate2=rate2, P=P()), open("results.pkl", "wb"))
    print("done", time.time() - t0)
