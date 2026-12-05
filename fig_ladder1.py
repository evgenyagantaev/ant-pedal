"""Рисунок ступени 1: слева — v1, 5A.1, ступень 1 (4 реализации того же сида) на сидах 7000–7031; справа — абляции ступени 1. python3 fig_ladder1.py"""
import pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}
for f in ("results_ladder1_fresh.pkl", "results_ladder1_noise.pkl", "results_ladder1_abl.pkl"):
    D = pickle.load(open(f, "rb")); R.update(D["R"]); NS = D["NS"]
def m(v, a, b, which):
    x = []
    for s in range(NS):
        o = R[v][s]; z = int(o["zpl"][which]); x.append((o["pedal_est"][a:b] == z).mean())
    return np.array(x)
def food(v): return np.array([R[v][s]["food"][1500:4000].mean() for s in range(NS)])
def ci(x): return 1.96 * x.std(ddof=1) / np.sqrt(len(x))
def ctrl(v): return np.array([(R[v + "_ctrl"][s]["pedal_est"][1500:] >= 0).mean() for s in range(NS)])
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.5]))
L = [("p60", "5A.1"), ("c2", "v1"), ("c2_r1", "v1 р1"), ("c2_r2", "v1 р2"), ("h1", "ст.1"), ("h1_r1", "ст.1 р1"), ("h1_r2", "ст.1 р2"), ("h1_r3", "ст.1 р3")]
col = ["#888", "#2a6fdb", "#2a6fdb", "#2a6fdb", "#e8731a", "#e8731a", "#e8731a", "#e8731a"]
x = np.arange(len(L)); w = 0.38
for k, (a, b, lab) in enumerate([(1500, 4000, "до смены"), (5500, 8000, "после")]):
    y = [m(v, a, b, 0 if k == 0 else 1) for v, _ in L]
    ax[0].bar(x + (k - 0.5) * w, [100 * v.mean() for v in y], w, yerr=[100 * ci(v) for v in y], color=col, alpha=0.5 + 0.5 * (1 - k), edgecolor="k", label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels([n for _, n in L], rotation=40); ax[0].set_ylabel("верное убеждение, % тиков"); ax[0].set_title("Свежие сиды 7000–7031 (р1–р3 — сдвиг генератора)\nсветлее — до смены, темнее — после"); ax[0].set_ylim(0, 105)
ax[1].bar(x - w / 2, [food(v).mean() for v, _ in L], w, yerr=[ci(food(v)) for v, _ in L], color=col, edgecolor="k", label="еда/тик до смены")
ax[1].bar(x + w / 2, [100 * ctrl(v).mean() if v + "_ctrl" in R else np.nan for v, _ in L], w, color="none", edgecolor="k", hatch="//", label="ложная педаль в контроле, %")
ax[1].set_xticks(x); ax[1].set_xticklabels([n for _, n in L], rotation=40); ax[1].set_title("Еда за тик (сплошные) и ложная педаль в контроле, %\n(штриховка; там, где контроль не считали, пусто)"); ax[1].legend(fontsize=7)
A = [("h1", "k=3 ★"), ("h1_k1", "k=1"), ("h1_k2", "k=2"), ("h1_k5", "k=5"), ("h1_k8", "k=8"), ("h1_n0", "шум 0"), ("h1_n20", "шум 20%"), ("h1_th5", "τ=5"), ("h1_th50", "τ=50"), ("h1_th200", "τ=200"), ("h1_own", "свои пятна")]
xa = np.arange(len(A))
for k, (a, b, lab) in enumerate([(1500, 4000, "до"), (5500, 8000, "после")]):
    y = [m(v, a, b, 0 if k == 0 else 1) for v, _ in A]
    ax[2].bar(xa + (k - 0.5) * w, [100 * v.mean() for v in y], w, yerr=[100 * ci(v) for v in y], color="#e8731a", alpha=1 - 0.5 * k, edgecolor="k", label=lab)
ax[2].axhline(100 * m("c2", 1500, 4000, 0).mean(), color="#2a6fdb", ls="--", label="v1 до"); ax[2].set_xticks(xa); ax[2].set_xticklabels([n for _, n in A], rotation=40)
ax[2].set_title("Абляции ступени 1 (одна реализация на сид; разброс реплик ±10 п.п.)"); ax[2].legend(fontsize=8); ax[2].set_ylim(0, 105)
plt.tight_layout(); plt.savefig("fig_ladder1.png", dpi=110)
