"""Проверка на новых сидах (2000–2015): гиперпараметр hyst_n подбирался на сидах 1000–1015, здесь — независимая проверка cur vs 4b."""
import numpy as np, pickle, time
from multiprocessing import Pool
from sim_machine import *
NS = 16
VAR = {"cur": {}, "a4b": dict(adapt=2)}
def job(a):
    name, kw, s = a
    o = run(PM(**kw), 2000 + s)
    return name, s, {k: o[k] for k in ("frac_pedal", "food", "pedal_est", "n_A", "syrup_prod")} | {"zpl": o["zpl"], "sur": o["sur_events"]}
def fs(m, t0, need):
    r = 0
    for t in range(t0, len(m)):
        r = r + 1 if m[t] else 0
        if r >= need: return t - need + 1 - t0
if __name__ == "__main__":
    R = {}
    def batch(jobs):
        with Pool(8) as pl: res = pl.map(job, jobs, chunksize=1)
        for n, s, o in res: R.setdefault(n, {})[s] = o
    batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)])
    rates = {v: float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)])) for v in VAR}
    batch([(v + "_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)])
    batch([(v + "_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)])
    lines = ["# Проверка на новых сидах 2000–2015 (гиперпараметры подбирались на 1000–1015)\n", "| Вариант | доля на педали до | еды/тик до | убеждение верно до | открытие | переобучение | ложная педаль в контроле | мёртвая: заметила, тиков (медиана) |", "|---|---|---|---|---|---|---|---|"]
    for v in VAR:
        fp = np.mean([R[v][s]["frac_pedal"][1500:4000].mean() for s in range(NS)]); fo = np.mean([R[v][s]["food"][1500:4000].mean() for s in range(NS)])
        z = lambda s, k, kk: R[kk][s]["zpl"][k]
        bel = np.mean([(R[v][s]["pedal_est"][1500:4000] == z(s, 0, v)).mean() for s in range(NS)])
        d = [fs(R[v][s]["pedal_est"] == z(s, 0, v), 0, 200) for s in range(NS)]; r = [fs(R[v][s]["pedal_est"] == z(s, 1, v), 4000, 200) for s in range(NS)]
        cfp = np.mean([(R[v + "_ctrl"][s]["pedal_est"][1500:] >= 0).mean() for s in range(NS)])
        nt = [fs(R[v + "_dead"][s]["pedal_est"] != R[v + "_dead"][s]["zpl"][0], 4000, 100) for s in range(NS) if (R[v + "_dead"][s]["pedal_est"][3900:4000] == R[v + "_dead"][s]["zpl"][0]).mean() > 0.9]
        g = lambda a: f"{np.median([x for x in a if x is not None]):.0f} ({sum(x is not None for x in a)}/{len(a)})"
        lines.append(f"| {v} | {fp:.3f} | {fo:.2f} | {100*bel:.0f} % | {g(d)} | {g(r)} | {100*cfp:.1f} % | {g(nt)} |")
    open("results_adapt_validate.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
