"""Рисунки АРХ 5C: python3 fig_5c.py results_5c_fresh_a.pkl results_5c_fresh_b.pkl
fig_5c_bars.png — сравнение на свежих сидах 5000–5031 (убеждение = блок с самым большим гарнизоном, у всех одинаково);
fig_5c_halls.png — пример залов (сид настройки 1002): контраст, «был тут», «сытость», зал кормушек, запах гарнизона, до и после смены."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sim_5c
R = {}; base = None
for fn in sys.argv[1:]:
    D = pickle.load(open(fn, "rb")); base = D["base"] if base is None else base
    for v, d in D["R"].items():
        for s, o in d.items(): R.setdefault(v, {})[D["base"] + s - base] = o
V = ["cam_K60", "p60", "c2", "c5"]; LAB = ["камера K=60", "5A.1", "5A.2 v1", "5C"]
def m(v, f): return np.array([f(o) for o in R[v].values()])
def first(x):
    i = np.flatnonzero(x); return i[0] if len(i) else 4000
met = [("верное убеждение до, %", lambda o: 100 * (o["gar_est"][1500:4000] == o["zpl"][0]).mean(), ""),
       ("верное убеждение после, %", lambda o: 100 * (o["gar_est"][5500:] == o["zpl"][1]).mean(), ""),
       ("еда/тик до", lambda o: o["food"][1500:4000].mean(), ""), ("еда/тик после", lambda o: o["food"][5500:].mean(), ""),
       ("обнаружение, тиков (медиана)", lambda o: first(o["gar_est"][:4000] == o["zpl"][0]), "med"),
       ("переобучение, тиков (медиана)", lambda o: first(o["gar_est"][4000:] == o["zpl"][1]), "med"),
       ("ложная педаль в контроле, %", None, "")]
fig, ax = plt.subplots(1, len(met), figsize=(3.0 * len(met), 3.4))
for a, (t, f, kind) in zip(ax, met):
    for k, v in enumerate(V):
        if f is None: x = np.array([100 * (o["gar_est"][1500:] >= 0).mean() for o in R[v + "_ctrl"].values()])
        else: x = m(v, f)
        if kind == "med":
            y = np.median(x); lo, hi = np.percentile(x, [25, 75])
        else:
            y = x.mean(); e = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); lo, hi = y - e, y + e
        a.bar(k, y, color=["#999", "#2a6fdb", "#1f9d55", "#8e44ad"][k]); a.errorbar(k, y, yerr=[[y - lo], [hi - y]], color="k", capsize=3)
    a.set_xticks(range(len(V))); a.set_xticklabels(LAB, rotation=45, ha="right", fontsize=8); a.set_title(t, fontsize=9)
fig.suptitle(f"АРХ 5C против базовых: свежие сиды {base}–{base + len(R['c5']) - 1}; среднее ± 95% ДИ (медианы — с IQR)", fontsize=10)
fig.tight_layout(); fig.savefig("fig_5c_bars.png", dpi=110)
# пример залов
o = sim_5c.run(sim_5c.PC(), 1002); H = {t: x for t, *x in [(h[0],) + h[1:] for h in o["maps"]]}
fig, ax = plt.subplots(2, 5, figsize=(14, 6))
for r, t in enumerate([3800, 7800]):
    c_, Vm, Sm, F, GS = H[t]
    for k, (x, ttl, cm) in enumerate([(c_, "контраст сытости c", "RdBu_r"), (Vm, "зал разведки: «был тут» V", "Greys"), (Sm, "зал разведки: «сытость» S", "Greens"),
                                      (F, "зал кормушек F", "Blues"), (GS, "запах гарнизона на земле", "YlOrBr")]):
        a = ax[r, k]; y = x.reshape(9, 9).copy(); y[4, 4] = np.nan
        lim = np.nanmax(np.abs(y)) or 1; a.imshow(y, cmap=cm, vmin=-lim if cm == "RdBu_r" else 0, vmax=lim)
        ped = int(o["zpl"][0 if t < 4000 else 1]); fd = int(o["zpl"][1 if t < 4000 else 0])
        for pl, col in ((ped, "#1f9d55"), (fd, "#d4a017")): a.add_patch(plt.Rectangle((pl % 9 - 0.5, pl // 9 - 0.5), 1, 1, fill=False, ec=col, lw=2.5))
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{ttl}, t={t}", fontsize=9)
fig.suptitle("Залы гнезда в 5C (сид настройки 1002): зелёная рамка — педаль, жёлтая — кормушка; сверху — до смены ролей, снизу — после; центр — гнездо", fontsize=10)
fig.tight_layout(); fig.savefig("fig_5c_halls.png", dpi=100); print("ok")
