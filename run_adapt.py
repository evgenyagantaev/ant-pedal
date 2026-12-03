"""Адаптивное исследование (АРХ 4a/4b): 4 варианта x (педаль+реверсал, контроль, «мёртвая педаль», «педаль переехала»), сиды 1000-1015."""
import numpy as np, pickle, time
from multiprocessing import Pool
from sim_machine import *
NS = 16
KEYS = ["frac_pedal", "frac_feeder", "food", "syrup_prod", "n_A", "n_H", "n_free", "pedal_est", "ystar", "conf", "dith_amp", "sur_flag"]
VAR = {"cur": {}, "noint": dict(probes=False, dither_on=False), "a4a": dict(adapt=1), "a4b": dict(adapt=2), "a4b_nd": dict(adapt=2, decay=False)}
def job(a):
    name, kw, s = a
    o = run(PM(**kw), 1000 + s)
    r = {k: o[k].astype(np.float32) if k not in ("pedal_est", "ystar") else o[k].astype(np.int16) for k in KEYS}
    r["zpl"] = o["zpl"]; r["sur_events"] = o["sur_events"]
    return name, s, r
def batch(jobs, R):
    with Pool(8) as pl: res = pl.map(job, jobs, chunksize=1)
    for n, s, o in res: R.setdefault(n, {})[s] = o
if __name__ == "__main__":
    t0 = time.time(); R = {}; rates = {}
    batch([(f"{v}", kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    print("main", time.time() - t0, rates, flush=True)
    batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    print("ctrl", time.time() - t0, flush=True)
    batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    pickle.dump(dict(R=R, rates=rates, NS=NS), open("results_adapt.pkl", "wb"))
    print("done", time.time() - t0)
