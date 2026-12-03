"""Рисунки АРХ 5A.2. python3 fig_5a2.py [results_5a2_val.pkl]"""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from labels_5a2 import NAMES
D = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else "results_5a2_val.pkl", "rb")); R = D["R"]; NS = D["NS"]
def first(m, a=0):
    i = np.flatnonzero(m[a:]); return int(i[0]) if len(i) else None
def met(v):
    disc, bel, rel, food, cv, fp, mv = [], [], [], [], [], [], []
    for s in range(NS):
        o = R[v][s]; pe = o["pedal_est"]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1])
        d = first(pe[:4000] == z0); disc.append(4000 if d is None else d); bel.append((pe[1500:4000] == z0).mean())
        r = first(pe[4000:] == z1); rel.append(4000 if r is None else r); food.append(o["food"][1500:4000].mean())
        m = np.convolve(o["frac_pedal"], np.ones(50) / 50, "valid")[1500:3950]; cv.append(m.std() / max(m.mean(), 1e-9))
        if v + "_ctrl" in R: fp.append((R[v + "_ctrl"][s]["pedal_est"][1500:] >= 0).mean())
        if v + "_move" in R:
            o = R[v + "_move"][s]; x = first(o["pedal_est"][4000:] == int(o["zpl"][2])); mv.append(4000 if x is None else x)
    return dict(disc=disc, rel=rel, food=food, cv=cv, bel=bel, fp=fp, mv=mv)
G = [("cam_K60", "камера\nK=60"), ("p60", "5A.1 ★"), ("c2", "5A.2 ★")]
ms = [met(v) for v, _ in G]; x = np.arange(len(G))
fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
w = .38
ax[0].bar(x - w / 2, [np.median(m["disc"]) for m in ms], w, label="обнаружение (медиана)", color="C0"); ax[0].bar(x + w / 2, [np.median(m["rel"]) for m in ms], w, label="переобучение после реверсала", color="C1")
ax[0].set_title("скорость, тиков"); ax[0].legend(fontsize=7)
ax[1].bar(x - w / 2, [np.mean(m["bel"]) * 100 for m in ms], w, color="C2", label="верное убеждение, %"); ax[1].bar(x + w / 2, [np.mean(m["fp"]) * 100 for m in ms], w, color="C3", label="ложная педаль в контроле, %"); ax[1].set_title("надёжность, %"); ax[1].legend(fontsize=7)
ax[2].bar(x, [np.mean(m["food"]) for m in ms], .5, color="C4"); ax[2].set_title("еда за тик"); ax[2].set_ylim(0, 2.8)
ax[3].bar(x, [np.median(m["mv"]) for m in ms], .5, color="C5"); ax[3].set_title("педаль переехала на другую зону: нашла за, тиков (медиана)")
for a in ax: a.set_xticks(x); a.set_xticklabels([l for _, l in G]); a.grid(alpha=.3, axis="y")
fig.suptitle("АРХ 5A.2 против 5A.1 и камеры, проверочные сиды 2000–2015"); fig.tight_layout(); fig.savefig("fig_5a2_bars.png", dpi=110); plt.close(fig)
# абляции
ab = [k for k in R if not any(k.endswith(x) for x in ("_ctrl", "_dead", "_move", "_far")) and k not in ("cam_K60", "p60")]
rows = [(NAMES.get(k, k).replace("5A.2: ", "").replace("5A.2 ★ (контраст + кворум, без теста и рядов)", "5A.2 ★"), met(k)) for k in ab]
rows.sort(key=lambda r: (r[0] != "5A.2 ★", r[0]))
fig, ax = plt.subplots(1, 4, figsize=(17, max(6, .28 * len(rows) + 1.5)), sharey=True); y = np.arange(len(rows))
for a, (key, ttl, fn, col) in zip(ax, [("disc", "обнаружение, медиана, тиков", np.median, "C0"), ("rel", "переобучение, медиана, тиков", np.median, "C1"), ("bel", "верное убеждение до реверсала, %", lambda z: np.mean(z) * 100, "C2"), ("fp", "ложная педаль в контроле, %", lambda z: np.mean(z) * 100, "C3")]):
    a.barh(y, [fn(m[key]) for _, m in rows], color=col); a.set_title(ttl, fontsize=9); a.grid(alpha=.3, axis="x")
ax[0].set_yticks(y); ax[0].set_yticklabels([n for n, _ in rows], fontsize=8); ax[0].invert_yaxis()
fig.suptitle("АРХ 5A.2: абляции (проверочные сиды 2000–2015)"); fig.tight_layout(); fig.savefig("fig_5a2_ablation.png", dpi=110); plt.close(fig)
# пример прогона: доля на педали, еда, убеждение и карта контраста в конце первой фазы
o = R["c2"][0]; fig = plt.figure(figsize=(15, 6.5)); g = fig.add_gridspec(2, 2, width_ratios=[2, 1])
a = fig.add_subplot(g[0, 0]); a.plot(np.convolve(o["frac_pedal"], np.ones(50) / 50, "same"), color="C2"); a.set_ylabel("доля на педали"); a.axvline(4000, color="k", ls=":")
a2 = fig.add_subplot(g[1, 0], sharex=a); a2.plot(np.convolve(o["food"], np.ones(100) / 100, "same"), color="C1"); a2.set_ylabel("еда/тик"); pe = o["pedal_est"].astype(float); pe[pe < 0] = np.nan
a3 = a2.twinx(); a3.plot(pe, ".", ms=2, color="C3"); a3.set_ylabel("блок, который колония считает педалью"); a2.axvline(4000, color="k", ls=":"); a2.set_xlabel("тик (на 4000 педаль и кормушка поменялись)")
ax = fig.add_subplot(g[:, 1]); t_, l_, _, ys_, pe_, have_ = [m for m in o["maps"] if m[0] == 1000][0]
im = ax.imshow(np.where(have_, l_, np.nan).reshape(9, 9), cmap="RdBu_r", vmin=-1, vmax=1); fig.colorbar(im, ax=ax, label="контраст (в долях фона)")
ax.set_title(f"карта контраста, тик {t_}; педаль считается в {pe_ // 9, pe_ % 9}"); fig.tight_layout(); fig.savefig("fig_5a2_example.png", dpi=110)
