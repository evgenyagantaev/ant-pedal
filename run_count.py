"""Правила подсчёта посещений (rule3 против прежнего) и 4b против 4c в мире без остановок. python3 run_count.py <база_сидов> <файл.pkl>"""
import sys, time, pickle, numpy as np
import run_walk as W
C4 = dict(reg_ff=True, garr_res=-1.0, ki=0.1)
OLD = dict(vis_class="noncarrier")
W.VAR = {"4b_old": dict(adapt=2, **OLD), "4b_new": dict(adapt=2),
         "4c_old": dict(adapt=2, **OLD, **C4), "4c_new": dict(adapt=2, **C4),
         "4b_new_pass": dict(adapt=2, feeder_wait=False, q_ref=10.0), "4c_new_pass": dict(adapt=2, feeder_wait=False, q_ref=10.0, **C4),
         "4c_new_nodith": dict(adapt=2, dither_on=False, **C4), "4c_new_trace": dict(adapt=2, sensor="trace", **C4),
         "4c_new_noint": dict(adapt=2, dither_on=False, probes=False, **C4), "4c_new_jit": dict(adapt=2, duty_jit=250, **C4)}
if __name__ == "__main__":
    VAR = W.VAR; R = {}; rates = {}; t0 = time.time(); NS = W.NS
    out = sys.argv[2] if len(sys.argv) > 2 else "results_count.pkl"
    def save(): pickle.dump(dict(R=R, rates=rates, NS=NS, base=W.BASE), open(out, "wb"))
    W.batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    save(); print("main", round(time.time() - t0), flush=True)
    W.batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("ctrl", round(time.time() - t0), flush=True)
    W.batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("dead", round(time.time() - t0), flush=True)
    W.batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("move", round(time.time() - t0), flush=True)
    W.batch([(f"{v}_far", dict(zone_dist=15, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("done", round(time.time() - t0), flush=True)
