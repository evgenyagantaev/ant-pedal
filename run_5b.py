"""АРХ 5B: python3 run_5b.py <набор: abl|fresh> <база_сидов> <файл.pkl> [батареи: main,ctrl,dead]
Параметры 5B подбирались только на сидах 1000–1015 (tune_5b.py, tune_5b.log). Камера недоступна (_NoCamera), перестановочного теста нет."""
import sys, time, pickle, numpy as np
import run_walk as W
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
def P1(**kw): return dict(B, sensor="path", K=60, **kw)                # 5A.1
def C(**kw): return dict(B, sensor="path", decision="contrast", **kw)  # 5A.2
F5 = dict(B, sensor="path", decision="prop", beta=2.0, p_max=0.8, tau_q=150.0, pay_check=True, revote=False,
          lift_floor=0.05, p_thr=0.15, k0p=40.0, gamma_p=5.0)            # итоговая 5B (подбор на сидах 1000–1015)
def F(**kw): return dict(F5, **kw)
ABL = {"b5_nopay": F(pay_check=False, revote=True, revote_mode="gain"), "b5_nopay_prop": F(pay_check=False, revote=True, revote_mode="prop"),
       "b5_nopay_nov": F(pay_check=False, revote=False), "b5_nopher": F(pher=False), "b5_globq": F(quorum_mode="global", q_quorum=5),
       "b5_nopher_globq": F(pher=False, quorum_mode="global", q_quorum=5), "b5_noexcl": F(excl_own=False), "b5_encall": F(enc_free_only=False),
       "b5_needprop": F(q_need_prop=True), "b5_q1": F(q_loc=1.0), "b5_q3": F(q_loc=3.0), "b5_k0p20": F(k0p=20.0), "b5_k0p80": F(k0p=80.0)}
SETS = {"abl": dict({"b5": F5}, **ABL),
        "fresh": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C(), "c8": C(lag_b=8, M_mat=18), "b5": F5},
        "fresh_abl": {k: ABL[k] for k in ("b5_nopay", "b5_nopay_nov", "b5_nopher", "b5_globq")}}
if __name__ == "__main__":
    name, base, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    bats = sys.argv[4].split(",") if len(sys.argv) > 4 else ["main", "ctrl", "dead"]
    VAR = SETS[name]; W.BASE = base; NS = W.NS; R = {}; rates = {}; t0 = time.time()
    def save(): pickle.dump(dict(R=R, rates=rates, NS=NS, base=base), open(out, "wb"))
    W.KEYS = W.KEYS + ["sur_flag"] if "sur_flag" not in W.KEYS else W.KEYS
    W.batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    save(); print("main", round(time.time() - t0), flush=True)
    if "ctrl" in bats: W.batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("ctrl", round(time.time() - t0), flush=True)
    if "dead" in bats: W.batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("dead", round(time.time() - t0), flush=True)
