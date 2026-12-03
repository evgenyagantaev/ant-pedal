"""Быстрая проверка АРХ 3 (и 0, 3c) в мире без остановок: sim.run(P(walk=True)). Сиды 1000-1015."""
import numpy as np, pickle, sys
from multiprocessing import Pool
from sim import P, run
NS = 16; BASE = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1000
ARCH = {"АРХ 0": 0, "АРХ 3": 3, "3c": 7}
def job(a):
    name, kw, s = a; o = run(P(**kw), BASE + s)
    return name, s, {k: o[k].astype(np.float32) for k in ("frac_pedal", "frac_feeder", "food", "syrup_prod", "frac_left", "frac_right")}
if __name__ == "__main__":
    R = {}
    import os
    if "table" in sys.argv: R = pickle.load(open("results_walk_arch3.pkl", "rb"))
    for ph in (() if R else ("main", "ctrl")):
        jobs = []
        for an, a in ARCH.items():
            for ww in (True, False):
                n = f"{an}|{'ждут' if ww else 'на ходу'}"
                kw = dict(arch=a, walk=True, walk_wait=ww)
                if a == 7: kw.update(tau_b=10.0)
                if ph == "ctrl":
                    rate = float(np.mean([R[n][s]["syrup_prod"][1500:4000].mean() for s in range(NS)])); kw.update(control=True, control_rate=rate); n += "|ctrl"
                jobs += [(n, kw, s) for s in range(NS)]
        with Pool(8) as p:
            for n, s, o in p.map(job, jobs, chunksize=1): R.setdefault(n, {})[s] = o
    if "table" not in sys.argv: pickle.dump(R, open("results_walk_arch3.pkl", "wb"))
    def ci(x): x = np.array(x); return f"{x.mean():.3f} ± {1.96*x.std(ddof=1)/np.sqrt(len(x)):.3f}"
    from stats_util import welch_t
    L = ["| Вариант | ожидание в кормушке | доля на педали до реверсала | контроль | t | после реверсала | контроль | t | еды/тик | еды/тик, контроль |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in [k for k in R if not k.endswith("ctrl")]:
        a = [R[n][s]["frac_pedal"][1500:4000].mean() for s in range(NS)]; ac = [R[n+"|ctrl"][s]["frac_pedal"][1500:4000].mean() for s in range(NS)]
        b = [R[n][s]["frac_pedal"][5500:].mean() for s in range(NS)]; bc = [R[n+"|ctrl"][s]["frac_pedal"][5500:].mean() for s in range(NS)]
        f = [R[n][s]["food"][1500:4000].mean() for s in range(NS)]; fc = [R[n+"|ctrl"][s]["food"][1500:4000].mean() for s in range(NS)]
        an, w = n.split("|")
        L.append(f"| {an} | {w} | {ci(a)} | {ci(ac)} | {welch_t(a, ac):.1f} | {ci(b)} | {ci(bc)} | {welch_t(b, bc):.1f} | {ci(f)} | {ci(fc)} |")
    open("results_walk_arch3.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
