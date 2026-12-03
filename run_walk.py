"""Мир без остановок (sim_walk). python3 run_walk.py [база_сидов] [файл] [варианты через запятую]
Батареи: педаль+реверсал на 4000, контроль (случайный сироп с той же средней скоростью), мёртвая педаль, педаль переехала, дальняя педаль (zone_dist=15)."""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim_walk import *
NS = 16
BASE = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1000
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_walk.pkl"
KEYS = ["frac_pedal", "frac_feeder", "food", "n_A", "n_H", "n_P", "n_free", "pedal_est", "conf", "dith_amp", "n_h_target", "qema", "syrup_prod", "n_cand"]
C4 = dict(reg_ff=True, garr_res=-1.0, ki=0.1)
VAR = {"4b": dict(adapt=2), "4c": dict(adapt=2, **C4),
       "4b_trace": dict(adapt=2, sensor="trace"), "4c_trace": dict(adapt=2, sensor="trace", **C4),
       "4b_pass": dict(adapt=2, feeder_wait=False, q_ref=10.0), "4c_pass": dict(adapt=2, feeder_wait=False, **C4),
       "4b_nodith": dict(adapt=2, dither_on=False), "4b_noprobe": dict(adapt=2, probes=False),
       "4b_noint": dict(adapt=2, dither_on=False, probes=False),
       "4b_allvis": dict(adapt=2, vis_class="all"), "4c_allvis": dict(adapt=2, vis_class="all", **C4)}
if __name__ == "__main__" and len(sys.argv) > 3: VAR = {k: v for k, v in VAR.items() if k in sys.argv[3].split(",")}
def job(a):
    name, kw, s = a
    o = run(PW(**kw), BASE + s)
    r = {k: o[k].astype(np.float32) if k != "pedal_est" else o[k].astype(np.int16) for k in KEYS}
    r["zpl"] = o["zpl"]; r["sur_events"] = o["sur_events"]; r["nest_pl"] = o["nest_pl"]
    for k_ in ("n_mis", "n_quor"):
        if k_ in o: r[k_] = o[k_]
    if s < 2: r["maps"] = o["maps"]
    return name, s, r
def batch(jobs, R):
    with Pool(8) as pl: res = pl.map(job, jobs, chunksize=1)
    for n, s, o in res: R.setdefault(n, {})[s] = o
if __name__ == "__main__":
    t0 = time.time(); R = {}; rates = {}
    batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    print("main", round(time.time() - t0), rates, flush=True)
    batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    print("ctrl", round(time.time() - t0), flush=True)
    batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    print("dead/move", round(time.time() - t0), flush=True)
    batch([(f"{v}_far", dict(zone_dist=15, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    pickle.dump(dict(R=R, rates=rates, NS=NS, base=BASE), open(OUT, "wb"))
    print("done", round(time.time() - t0), flush=True)
