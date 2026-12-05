"""Рисунок АРХ 5C.2: python3 fig_5c2.py results_5c2_fresh_a.pkl results_5c2_fresh_b.pkl
fig_5c2_bars.png — свежие сиды 6000–6031: старый 5C, 5C.2 (а2+в), 5C.2 + (б), 5C.2 со всеми четырьмя исправлениями, против 5A.2 v1 и 5A.1
(убеждение = блок с самым большим гарнизоном, у всех одинаково); справа — распределение еды/тик по сидам (видно бимодальность и «голодные» прогоны)."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}; base = None
for fn in sys.argv[1:]:
    D = pickle.load(open(fn, "rb")); base = D["base"] if base is None else base
    for v, d in D["R"].items():
        for s, o in d.items(): R.setdefault(v, {})[D["base"] + s - base] = o
V = ["p60", "c2", "c5", "c52", "c52b", "c52all"]; LAB = ["5A.1", "5A.2 v1", "5C старый", "5C.2", "5C.2 + (б)", "5C.2 все 4"]; COL = ["#2a6fdb", "#1f9d55", "#8e44ad", "#d35400", "#c0392b", "#e67e22"]
def m(v, f): return np.array([f(o) for o in R[v].values()])
def first(x):
    i = np.flatnonzero(x); return i[0] if len(i) else 4000
met = [("верное убеждение до, %", lambda o: 100 * (o["gar_est"][1500:4000] == o["zpl"][0]).mean(), ""),
       ("верное убеждение после, %", lambda o: 100 * (o["gar_est"][5500:] == o["zpl"][1]).mean(), ""),
       ("еда/тик до", lambda o: o["food"][1500:4000].mean(), ""),
       ("обнаружение, тиков (медиана)", lambda o: first(o["gar_est"][:4000] == o["zpl"][0]), "med"),
       ("ложная педаль в контроле, %", None, "")]
fig, ax = plt.subplots(1, len(met) + 1, figsize=(3.0 * (len(met) + 1), 3.6))
for a, (t, f, kind) in zip(ax, met):
    for k, v in enumerate(V):
        x = np.array([100 * (o["gar_est"][1500:] >= 0).mean() for o in R[v + "_ctrl"].values()]) if f is None else m(v, f)
        if kind == "med": y = np.median(x); lo, hi = np.percentile(x, [25, 75])
        else: y = x.mean(); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); lo, hi = y - e, y + e
        a.bar(k, y, color=COL[k]); a.errorbar(k, y, yerr=[[y - lo], [hi - y]], color="k", capsize=3)
    a.set_xticks(range(len(V))); a.set_xticklabels(LAB, rotation=45, ha="right", fontsize=8); a.set_title(t, fontsize=9)
a = ax[-1]; rng = np.random.default_rng(0)
for k, v in enumerate(V):
    x = m(v, lambda o: o["food"][1500:4000].mean()); a.scatter(k + rng.uniform(-0.2, 0.2, len(x)), x, s=10, color=COL[k])
a.axhline(0.7, color="r", lw=0.8, ls="--"); a.text(len(V) - 0.5, 0.75, "голод < 0.7", color="r", fontsize=7, ha="right")
a.set_xticks(range(len(V))); a.set_xticklabels(LAB, rotation=45, ha="right", fontsize=8); a.set_title("еда/тик до смены, по сидам", fontsize=9)
n = len(R["c52"])
fig.suptitle(f"АРХ 5C.2 против старого 5C и базовых: свежие сиды {base}–{base + n - 1}; среднее ± 95% ДИ (медианы — с IQR)", fontsize=10)
fig.tight_layout(); fig.savefig("fig_5c2_bars.png", dpi=110); print("ok")
