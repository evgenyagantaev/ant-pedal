import numpy as np, pickle, time
from multiprocessing import Pool
from sim import *
NS = 16
KEYS = ["frac_pedal", "frac_feeder", "food", "S", "syrup_prod", "G"]
VARIANTS = {   # имя -> параметры (arch: 4 = гейтинг голодом, 5 = нормировка+бюджет, 7 = регулятор усиления G)
    "ARCH3a": dict(arch=4, tau_b=100.0, S_star=2.8, eta=2.0),
    "ARCH3b": dict(arch=5, tau_b=100.0, eta=0.5, budget=1500.0),
    "ARCH3c": dict(arch=7, tau_b=10.0, eta=6.0, S_star=2.8, lam=0.001),
    "ARCH3d": dict(arch=3, tau_b=10.0, eta=3.0),
    "ARCH3e": dict(arch=4, tau_b=10.0, eta=6.0, S_star=2.4),
}
def job(a):
    name, kw, s = a
    o = run(P(**kw), 1000 + s)
    return name, s, {k: o[k] for k in KEYS}
if __name__ == "__main__":
    t0 = time.time()
    jobs = [(n, kw, s) for n, kw in VARIANTS.items() for s in range(NS)]
    with Pool(8) as pl: res = pl.map(job, jobs)
    R = {n: [None] * NS for n in VARIANTS}
    for n, s, o in res: R[n][s] = o
    rates = {n: float(np.mean([o["syrup_prod"][1500:4000].mean() for o in R[n]])) for n in VARIANTS}
    print("control rates", rates)
    cj = [(n + "_ctrl", dict(VARIANTS[n], control=True, control_rate=rates[n]), s) for n in VARIANTS for s in range(NS)]
    with Pool(8) as pl: res = pl.map(job, cj)
    for n in VARIANTS: R[n + "_ctrl"] = [None] * NS
    for n, s, o in res: R[n][s] = o
    pickle.dump(dict(R=R, rates=rates, V=VARIANTS), open("results_stab.pkl", "wb"))
    print("done", time.time() - t0)
