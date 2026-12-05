"""АРХ 5C: прогоны. python3 run_5c.py <набор: fresh|abl> <база_сидов> <файл.pkl> [батареи через запятую: main,ctrl,dead]
fresh — сравнение на свежих сидах (5000–5031, по 16 за запуск: базы 5000 и 5016); abl — абляции на сидах настройки 1000–1015.
5C.2: fresh2 — свежие сиды 6000–6031 (базы 6000 и 6016), abl2 — абляции исправлений 5C.2 на сидах настройки 1000–1015.
Параметры 5C подбирались только на сидах 1000–1015 (tune_5c.py, журнал — tune_5c_log.md).
Убеждение для сравнения: «блок с самым большим гарнизоном (≥5 вахтёров)» — у всех вариантов (gar_est); у базовых ещё и их собственная pedal_est."""
import sys, time, pickle, numpy as np
from multiprocessing import Pool
import sim_walk, sim_5c
from sim_5c import OLD5C, ALL4
NS = 16
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
def P1(**kw): return dict(B, sensor="path", K=60, **kw)                 # 5A.1
def C(**kw): return dict(B, sensor="path", decision="contrast", **kw)   # 5A.2 (v1, окно 0–8)
def F5(**kw): return dict(_5c=True, **kw)                               # 5C
def F5o(**kw): return F5(**dict(OLD5C, **kw))                           # старый 5C + изменение (прежние абляции)
ABL = {"c5_nosat": F5o(sat_scent=False), "c5_formark": F5o(forager_mark=True), "c5_reg": F5o(feeder_mode="registry"),
       "c5_globq": F5o(quorum_mode="global"), "c5_nocheck": F5o(check="none"), "c5_central": F5o(check="central"),
       "c5_pi0": F5o(pi_d=0.0, pi_a=0.0, pi_j=0.0), "c5_pi10": F5o(pi_d=0.10, pi_a=10.0, pi_j=0.5), "c5_pi20": F5o(pi_d=0.20, pi_a=20.0, pi_j=1.0),
       "c5_nolat": F5o(lat=False), "c5_noexcl": F5o(excl_feeder=False), "c5_notand": F5o(p_tand=0.0), "c5_k3": F5o(k_mark=3), "c5_encall": F5o(enc_who="noncol")}
# 5C.2: c52 — умолчания PC (включены (а2) уход голодного вахтёра и (в) «пустая» метка ∝ голоду); c5 — старый 5C; c52all — все четыре исправления
ABL2 = {"c52_no_a2": F5(hunger_leave=False), "c52_no_c": F5(ext_mode="const"), "c52_plus_a1": F5(hunger_explore=True),
        "c52_plus_b": F5(gain_mark=True), "c52_plus_d": F5(solo=True),
        "c52all": F5(**ALL4), "c52all_no_a1": F5(**dict(ALL4, hunger_explore=False)), "c52all_no_a2": F5(**dict(ALL4, hunger_leave=False)),
        "c52all_no_b": F5(**dict(ALL4, gain_mark=False)), "c52all_no_c": F5(**dict(ALL4, ext_mode="const")), "c52all_no_d": F5(**dict(ALL4, solo=False))}
SETS = {"fresh": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C(), "c5": F5(**OLD5C)},
        "abl": dict({"c5": F5(**OLD5C)}, **ABL),
        "fresh2": {"cam_K60": dict(B, K=60), "p60": P1(), "c2": C(), "c5": F5(**OLD5C), "c52": F5(), "c52all": F5(**ALL4)},
        "abl2": dict({"c52": F5(), "c5": F5(**OLD5C)}, **ABL2),
        # (б) поверх 5C.2 — лучшая строка абляций на сидах настройки; добавлена к проверке на свежих сидах до того, как смотрели свежие результаты
        "fresh2x": {"c52b": F5(gain_mark=True)},
        # пол шума: та же модель, другой поток случайностей (сожжено 1 или 2 случайных числа в начале), сиды настройки
        "noise": {"c52": F5(), "c52_r1": F5(rng_burn=1), "c52_r2": F5(rng_burn=2), "c52_r3": F5(rng_burn=3),
                  "c5": F5(**OLD5C), "c5_r1": F5(**OLD5C, rng_burn=1), "c5_r2": F5(**OLD5C, rng_burn=2), "c5_r3": F5(**OLD5C, rng_burn=3)}}
KEYS = ["frac_pedal", "frac_feeder", "food", "n_A", "n_H", "n_P", "n_free", "pedal_est", "gar_est", "gar_n", "syrup_prod", "n_cand", "conf"]
def job(a):
    name, kw, s = a; kw = dict(kw)
    if kw.pop("_5c", False):
        o = sim_5c.run(sim_5c.PC(**kw), s); o["gar_est"] = o["pedal_est"]; o["own_est"] = o["pedal_est"]; extra = ("hall_est", "G")
    else:
        o = sim_walk.run(sim_walk.PW(**kw), s); extra = ()
    r = {k: o[k].astype(np.int16) if k in ("pedal_est", "gar_est", "hall_est") else o[k].astype(np.float32) for k in KEYS + list(extra)}
    r["zpl"] = o["zpl"]; r["nest_pl"] = o["nest_pl"]
    for k_ in ("n_mis", "n_quor", "n_valid", "n_fail", "n_drop", "n_att", "n_tand", "n_hmis", "n_solo", "n_hleave"):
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
