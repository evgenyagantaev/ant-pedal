"""АРХ 5A.2: решение без перестановочного теста и без рядов — счётчики контраста + кворум (decision="contrast").
python3 run_5a2.py <набор: tune|final> <база_сидов> <файл.pkl> [батареи через запятую: main,ctrl,dead,move,far]
База та же, что у 5A.1: 4c без проб и дизера, сборщики не ждут (конфигурация HTML), сенсор «память пути», окно K=60 (только у 5A.1)."""
import sys, time, pickle, numpy as np
import run_walk as W
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
def P1(**kw): return dict(B, sensor="path", K=60, **kw)           # 5A.1 ★
def C(**kw): return dict(B, sensor="path", decision="contrast", **kw)   # 5A.2
ABL = {"q3": C(q_quorum=3), "q4": C(q_quorum=4), "q7": C(q_quorum=7), "q9": C(q_quorum=9),
       "tc150": C(tau_c=150.0), "tc250": C(tau_c=250.0), "tc800": C(tau_c=800.0),
       "b03": C(beta=0.3), "b06": C(beta=0.6), "b2": C(beta=2.0), "b3": C(beta=3.0, p_max=0.8), "b0": C(beta=0.0),
       "lagb8": C(lag_b=8, M_mat=18), "lagb10": C(lag_b=10, M_mat=20), "lagb15": C(lag_b=15, M_mat=25), "lagb30": C(lag_b=30, M_mat=35), "lagb60": C(lag_b=60, M_mat=40),
       "noyield": C(y_min=0.0), "yage250": C(y_age=250), "bb03": C(bias_belief=0.3), "Tq5": C(T_q=5), "Tq40": C(T_q=40),
       "k0_5": C(k0=5.0), "k0_100": C(k0=100.0), "taq100": C(tau_q=100.0), "taq1000": C(tau_q=1000.0),
       "clk05": C(clk_sigma=0.05), "clk10": C(clk_sigma=0.10), "H100": C(path_mem=100), "H400": C(path_mem=400)}
ABL_S = {k: ABL[k] for k in ("q3","q7","tc150","tc800","b03","b3","noyield","lagb30","lagb10","k0_100")}
# fresh: перепроверка окна «еда после визита» (M_mat = lag_b + 10). c2 — текущее умолчание 0–8;
# прежнее умолчание 0–15 задаётся явно: lagb15=C(lag_b=15, M_mat=25).
SETS = {"core": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C()}, "abl": dict({"c2": C()}, **ABL_S), "tune": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C()},
        "final": dict({"cam_K60": dict(B, K=60), "p60": P1(), "c2": C()}, **ABL),
        "fresh": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C(),
                  "lagb15": C(lag_b=15, M_mat=25), "lagb10": C(lag_b=10, M_mat=20), "lagb12": C(lag_b=12, M_mat=22)}}
if __name__ == "__main__":
    name, base, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    bats = sys.argv[4].split(",") if len(sys.argv) > 4 else ["main", "ctrl", "dead", "move", "far"]
    VAR = SETS[name]; W.BASE = base; NS = W.NS; R = {}; rates = {}; t0 = time.time()
    def save(): pickle.dump(dict(R=R, rates=rates, NS=NS, base=base), open(out, "wb"))
    W.KEYS = W.KEYS + ["sur_flag"] if "sur_flag" not in W.KEYS else W.KEYS
    W.batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    save(); print("main", round(time.time() - t0), flush=True)
    if "ctrl" in bats: W.batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("ctrl", round(time.time() - t0), flush=True)
    if "dead" in bats: W.batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("dead", round(time.time() - t0), flush=True)
    if "move" in bats: W.batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("move", round(time.time() - t0), flush=True)
    if "far" in bats: W.batch([(f"{v}_far", dict(zone_dist=15, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("done", round(time.time() - t0), flush=True)
