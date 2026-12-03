"""Рисунок 5B: python3 fig_5b.py results_5b_fresh_all.pkl fig_5b_bars.png (сиды 4000–4031)"""
import sys, pickle, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.argv = [sys.argv[0], sys.argv[1], "/tmp/_x.md", "x"]
exec(open("analyze_5b.py").read().split("SS, WK, CT = {}, {}, {}")[0])
V5 = [v for v in ["cam_K60", "p60", "c2", "c8", "b5", "b5_nopay_nov", "b5_nopher", "b5_globq"] if v in R]
short = {"cam_K60": "камера", "p60": "5A.1", "c2": "5A.2 0–15", "c8": "5A.2 0–8", "b5": "5B", "b5_nopay_nov": "5B без\nпроверки отдачи", "b5_nopher": "5B без\nферомона", "b5_globq": "5B\nглоб. кворум"}
S = {v: stats_main(v)[0] for v in V5}; C = {v: ctrl_stats(v)[0] for v in V5}
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
def bar(a, f, title, scale=1.0):
    m = [np.mean(f(v)) * scale for v in V5]; e = [1.96 * np.std(f(v), ddof=1) / np.sqrt(len(f(v))) * scale for v in V5]
    a.bar(range(len(V5)), m, yerr=e, color=["#888", "#4a7", "#37c", "#37c", "#e63", "#fa8", "#fa8", "#fa8"][:len(V5)], capsize=3); a.set_xticks(range(len(V5))); a.set_xticklabels([short[v] for v in V5], rotation=45, ha="right", fontsize=8); a.set_title(title, fontsize=10)
bar(ax[0], lambda v: [x if x is not None else 4000 for x in S[v]["disc"]], "обнаружение, тиков (не нашли = 4000)")
bar(ax[1], lambda v: S[v]["bel2"], "верное убеждение после реверсала, %", 100)
bar(ax[2], lambda v: S[v]["food2"], "еда за тик после реверсала")
bar(ax[3], lambda v: C[v], "ложная педаль в контроле, % тиков", 100)
plt.tight_layout(); plt.savefig(sys.argv[2] if False else "fig_5b_bars.png", dpi=110)
