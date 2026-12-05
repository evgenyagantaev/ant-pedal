"""ЛЕСТНИЦА, ступень 1: зал разведки вместо идеальных логов (hall=True).
python3 run_ladder1.py <набор: fresh|noise|abl> <база_сидов> <файл.pkl> [батареи: main,ctrl,dead]
База v1 (5A.2, окно 0–8) та же, что в run_5a2.py; ступень 1 = v1 + HALL1 (параметры из sim_walk.py, подобраны на сидах 1000–1015)."""
import sys, time, pickle, numpy as np
from multiprocessing import Pool
import sim_walk as S
NS = 32
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
def P1(**kw): return dict(B, sensor="path", K=60, **kw)                        # 5A.1
def C(**kw): return dict(B, sensor="path", decision="contrast", **kw)          # v1 = 5A.2, окно 0–8
def H(**kw): return C(**dict(S.HALL1, **kw))                                   # ступень 1
SETS = {
    "fresh": {"p60": P1(), "c2": C(), "h1": H()},
    # реплика «сдвиг генератора»: те же сиды, выброшено 1/2/3 случайных числа в начале — мера шума одного прогона на сид
    "noise": {"c2_r1": C(rng_burn=1), "c2_r2": C(rng_burn=2), "h1_r1": H(rng_burn=1), "h1_r2": H(rng_burn=2), "h1_r3": H(rng_burn=3)},
    "abl": {"h1_k1": H(k_hall=1), "h1_k2": H(k_hall=2), "h1_k5": H(k_hall=5), "h1_k8": H(k_hall=8),
            "h1_n0": H(pi_d=0.0, pi_a=0.0, pi_j=0.0), "h1_n20": H(pi_d=0.2, pi_a=20.0, pi_j=2.0),
            "h1_th5": H(tau_h=5.0), "h1_th50": H(tau_h=50.0), "h1_th200": H(tau_h=200.0),
            "h1_own": H(hall_scout="own")},
}
KEYS = ["frac_pedal", "frac_feeder", "food", "n_A", "n_H", "n_free", "pedal_est", "syrup_prod", "n_cand", "conf"]
def job(a):
    name, kw, s = a
    o = S.run(S.PW(**kw), s)
    r = {k: o[k].astype(np.int16) if k == "pedal_est" else o[k].astype(np.float32) for k in KEYS}
    r["zpl"] = o["zpl"]; r["nest_pl"] = o["nest_pl"]; r["sur_events"] = o["sur_events"]
    for k_ in ("n_mis", "n_quor", "n_marks"):
        if k_ in o: r[k_] = o[k_]
    return name, s, r
def batch(jobs, R, base):
    with Pool(8) as pl: res = pl.map(job, [(n, kw, base + s) for n, kw, s in jobs], chunksize=1)
    for n, s, o in res: R.setdefault(n, {})[s - base] = o
if __name__ == "__main__":
    name, base, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    bats = sys.argv[4].split(",") if len(sys.argv) > 4 else ["main", "ctrl", "dead"]
    VAR = SETS[name]; R = {}; rates = {}; t0 = time.time()
    def save(): pickle.dump(dict(R=R, rates=rates, NS=NS, base=base), open(out, "wb"))
    batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R, base)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    save(); print("main", round(time.time() - t0), rates, flush=True)
    if "ctrl" in bats: batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R, base); save(); print("ctrl", round(time.time() - t0), flush=True)
    if "dead" in bats: batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R, base); save(); print("dead", round(time.time() - t0), flush=True)
