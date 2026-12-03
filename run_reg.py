"""АРХ 4c: регулятор сборщиков. Варианты x (педаль+реверсал, контроль, мёртвая педаль, педаль переехала). python3 run_reg.py [база_сидов] [имя_файла]"""
import numpy as np, pickle, time, sys
from multiprocessing import Pool
from sim_machine import *
NS = 16
BASE = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_reg.pkl"
KEYS = ["frac_pedal", "food", "n_A", "n_H", "n_free", "pedal_est", "ystar", "conf", "dith_amp", "sur_flag", "n_h_target", "qema", "n_ff", "dem_A", "syrup_prod"]
VAR = {"4b": dict(adapt=2),
       "gain": dict(adapt=2, k_up=0.75, k_h=0.15),
       "res": dict(adapt=2, garr_res=0.30),
       "4c": dict(adapt=2, garr_res=0.30, reg_ff=True, ki=0.1),
       "4c_35": dict(adapt=2, garr_res=0.35, reg_ff=True, ki=0.1),
       "4c_25": dict(adapt=2, garr_res=0.25, reg_ff=True, ki=0.1),
       "4c_auto": dict(adapt=2, garr_res=-1.0, reg_ff=True, ki=0.1)}
if len(sys.argv) > 3: VAR = {k: v for k, v in VAR.items() if k in sys.argv[3].split(",")}
def job(a):
    name, kw, s = a
    o = run(PM(**kw), BASE + s)
    r = {k: o[k].astype(np.float32) if k not in ("pedal_est", "ystar") else o[k].astype(np.int16) for k in KEYS}
    r["zpl"] = o["zpl"]; r["sur_events"] = o["sur_events"]
    return name, s, r
def batch(jobs, R):
    with Pool(8) as pl: res = pl.map(job, jobs, chunksize=1)
    for n, s, o in res: R.setdefault(n, {})[s] = o
if __name__ == "__main__":
    t0 = time.time(); R = {}; rates = {}
    batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    print("main", time.time() - t0, rates, flush=True)
    batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R)
    pickle.dump(dict(R=R, rates=rates, NS=NS, base=BASE), open(OUT, "wb"))
    print("done", time.time() - t0)
