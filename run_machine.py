"""АРХ 4 («муравейник-машина»): основной эксперимент (педаль vs контроль, реверсал), далёкие зоны + задержка, приманки, абляция."""
import numpy as np, pickle, time
from multiprocessing import Pool
from sim_machine import *
NS = 16; NS2 = 8
KEYS = ["frac_pedal", "frac_feeder", "frac_decoy", "food", "S", "syrup_prod", "n_A", "n_H", "n_P", "n_free", "pedal_est", "ystar", "n_h_target", "lag_est", "beta_est"]
def job(a):
    name, kw, s = a
    o = run(PM(**kw), 1000 + s)
    r = {k: o[k] for k in KEYS}; r["zpl"] = o["zpl"]
    if s < 2: r["maps"] = o["maps"]
    return name, s, r
def batch(jobs, R):
    with Pool(8) as pl: res = pl.map(job, jobs, chunksize=1)
    for n, s, o in res: R.setdefault(n, {})[s] = o
if __name__ == "__main__":
    t0 = time.time(); R = {}; rates = {}
    # --- основной: T=8000, реверсал на 4000
    batch([("ARCH4", {}, s) for s in range(NS)], R)
    rates["ARCH4"] = float(np.mean([R["ARCH4"][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    print("ARCH4 syrup rate", rates["ARCH4"], time.time() - t0, flush=True)
    batch([("ARCH4_ctrl", dict(control=True, control_rate=rates["ARCH4"]), s) for s in range(NS)], R)
    # --- далеко + задержка (T=4000, без реверсала); Lm=12 (до 120 тиков лага)
    cfg = {"near": dict(), "far": dict(zone_dist=15), "lag60": dict(delay=60), "far_lag60": dict(zone_dist=15, delay=60)}
    jobs = []
    for n, kw in cfg.items(): jobs += [("X_" + n, dict(T=4000, t_rev=0, Lm=12, **kw), s) for s in range(NS2)]
    batch(jobs, R)
    jobs = []
    for n, kw in cfg.items():
        rt = float(np.mean([R["X_" + n][s]["syrup_prod"][1500:4000].mean() for s in range(NS2)])); rates["X_" + n] = rt
        jobs += [("X_" + n + "_ctrl", dict(T=4000, t_rev=0, Lm=12, control=True, control_rate=rt, **kw), s) for s in range(NS2)]
    batch(jobs, R)
    print("X done", time.time() - t0, flush=True)
    # --- приманки и абляция
    batch([("decoy2", dict(T=4000, t_rev=0, decoys=2), s) for s in range(NS2)] +
          [("noint", dict(T=4000, t_rev=0, probes=False, dither_on=False), s) for s in range(NS2)] +
          [("noprobe", dict(T=4000, t_rev=0, probes=False), s) for s in range(NS2)] +
          [("nodither", dict(T=4000, t_rev=0, dither_on=False), s) for s in range(NS2)], R)
    pickle.dump(dict(R=R, rates=rates, NS=NS, NS2=NS2), open("results_machine.pkl", "wb"))
    print("done", time.time() - t0)
