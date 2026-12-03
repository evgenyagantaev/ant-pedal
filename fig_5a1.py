"""Рисунки АРХ 5A.1. python3 fig_5a1.py (нужны results_5a1_val.pkl и прогон ~1 мин для рисунка покрытия)"""
import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from multiprocessing import Pool
from sim_walk import PW, run
D = pickle.load(open("results_5a1_val.pkl", "rb")); R = D["R"]; NS = D["NS"]
def first(m, a=0):
    i = np.flatnonzero(m[a:]); return int(i[0]) if len(i) else None
def met(v):
    disc, bel, rel, food, cv = [], [], [], [], []
    for s in range(NS):
        o = R[v][s]; pe = o["pedal_est"]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1])
        d = first(pe[:4000] == z0); disc.append(4000 if d is None else d); bel.append((pe[1500:4000] == z0).mean())
        r = first(pe[4000:] == z1); rel.append(4000 if r is None else r); food.append(o["food"][1500:4000].mean())
        m = np.convolve(o["frac_pedal"], np.ones(50) / 50, "valid")[1500:3950]; cv.append(m.std() / max(m.mean(), 1e-9))
    return dict(disc=disc, rel=rel, food=food, cv=cv)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
groups = [("cam", "камера\nK=120"), ("cam_K60", "камера\nK=60"), ("p120", "5A.1\nK=120"), ("p60", "5A.1 ★\nK=60"), ("p60_none", "сырые\nотчёты")]
mem = [("p60_H50", "память\n50"), ("p60_H100", "100"), ("p60", "200 ★"), ("p60_H400", "400")]
clk = [("p60", "часы\nточные"), ("p60_clk03", "3%"), ("p60_clk05", "5%"), ("p60_clk10", "10%")]
for a, (G, tt) in zip(ax, [(groups, "камера против 5A.1"), (mem, "длина памяти пути, тиков"), (clk, "ошибка собственных часов муравья")]):
    ms = [met(v) for v, _ in G]; x = np.arange(len(G)); w = .38
    a.bar(x - w / 2, [np.median(m["disc"]) for m in ms], w, label="обнаружение, тиков (медиана)", color="C0")
    a.bar(x + w / 2, [np.median(m["rel"]) for m in ms], w, label="переобучение после реверсала (медиана)", color="C1")
    for i, m in enumerate(ms): a.text(i, 60, f"еда\n{np.mean(m['food']):.2f}", ha="center", fontsize=8, color="w")
    a.set_xticks(x); a.set_xticklabels([l for _, l in G], fontsize=8); a.set_title(tt); a.grid(alpha=.3, axis="y"); a.set_ylim(0, 4000)
ax[0].legend(fontsize=7, loc="upper left"); ax[0].set_ylabel("тиков (4000 = не нашла)")
fig.suptitle("АРХ 5A.1, проверочные сиды 2000–2015"); fig.tight_layout(); fig.savefig("fig_5a1_bars.png", dpi=110); plt.close(fig)
# покрытие отчётами по возрасту блока времени
def job(a):
    H, s = a
    o = run(PW(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0, sensor="path", K=60, path_mem=H, T=2500), 3000 + s); return H, o["cov"]
if __name__ == "__main__":
    with Pool(8) as pl: res = pl.map(job, [(H, s) for H in (50, 100, 200, 400) for s in range(6)])
    fig, ax = plt.subplots(figsize=(7, 4.2)); nb = 250
    for H in (50, 100, 200, 400):
        c = np.mean([r for h, r in res if h == H], 0)[:nb][::-1]       # c[0] — самый свежий блок
        age = np.arange(nb) * 10 + 5; ax.plot(age[:60], c[1:61] if False else c[:60], label=f"память {H}")
    ax.axhline(.8, color="k", ls="--", lw=.8); ax.text(330, .82, "порог cov_min = 0.8", fontsize=8)
    ax.set_xlabel("возраст блока времени, тиков назад"); ax.set_ylabel("доля отчитавшихся (отчёты / «ворота»)"); ax.set_title("Покрытие отчётами: сколько ушедших муравьёв уже сдали память")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("fig_5a1_coverage.png", dpi=110)
