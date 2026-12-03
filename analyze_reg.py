import numpy as np, pickle, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
PK = sys.argv[1] if len(sys.argv) > 1 else "results_reg.pkl"
PKA = sys.argv[2] if len(sys.argv) > 2 else "results_reg_auto.pkl"
TAB = sys.argv[3] if len(sys.argv) > 3 else "results_reg_table.md"
FIG = (len(sys.argv) <= 4) or sys.argv[4] == "figs"
d = pickle.load(open(PK, "rb")); R0 = d["R"]; NS = d["NS"]; BASE = d["base"]
ren = {"4c": "4cf", "4c_35": "4cf35", "4c_25": "4cf25"}; R = {}
for k, v in R0.items():
    suf_ = ""
    for sf in ("_ctrl", "_dead", "_move"):
        if k.endswith(sf): suf_ = sf; k = k[:-len(sf)]; break
    R[ren.get(k, k) + suf_] = v
da = pickle.load(open(PKA, "rb"))["R"]
for k, v in da.items(): R[k.replace("4c_auto", "4c")] = v
V = [v for v in ["4b", "gain", "res", "4cf", "4cf25", "4c"] if v in R]
lab = {"4b": "4b (как было)", "gain": "только низкое усиление (×0.5)", "res": "только резерв вахты 0.30", "4cf": "резерв 0.30 + упреждение + поправка (фикс. резерв)", "4cf25": "то же, резерв 0.25", "4c": "4c (авто-раздел пула + упреждение + поправка)"}
short = {"4b": "4b", "gain": "низкое\nусил.", "res": "резерв", "4cf": "4c\nфикс 0.30", "4cf25": "4c\nфикс 0.25", "4c": "4c\nавто"}
col = {"4b": "tab:blue", "gain": "tab:orange", "res": "tab:olive", "4cf": "tab:pink", "4cf25": "tab:brown", "4c": "tab:red"}
PRE, POST = slice(1500, 4000), slice(5500, 8000)
def A(n, k): return np.array([R[n][s][k] for s in range(NS)])
def ZP(n): return [R[n][s]["zpl"] for s in range(NS)]
def ma(x, w): return np.convolve(x, np.ones(w) / w, mode="valid")
def welch_perm(x, y, n=20000):
    f = lambda a, b: (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-18)
    t = f(x, y); rng = np.random.default_rng(0); z = np.concatenate([x, y]); c = 0
    for _ in range(n):
        rng.shuffle(z); c += abs(f(z[:len(x)], z[len(x):])) >= abs(t)
    return t, (c + 1) / (n + 1)
def fs(m, t0, need):
    r = 0
    for t in range(t0, len(m)):
        r = r + 1 if m[t] else 0
        if r >= need: return t - need + 1 - t0
    return None
def med(v):
    g = [x for x in v if x is not None]
    return "—" if not g else f"{np.median(g):.0f} ({np.percentile(g,25):.0f}–{np.percentile(g,75):.0f}), {len(g)}/{len(v)}"
ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
def spec_amp(x, lo=100, hi=300):
    x = np.asarray(x, float); x = x - x.mean(); n = len(x); w = np.hanning(n)
    F = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); per = 1 / np.maximum(np.fft.rfftfreq(n), 1e-9); m = (per >= lo) & (per <= hi)
    return F[m].max(), per[m][np.argmax(F[m])], F, per
out = [f"# Результаты: регулятор сборщиков (АРХ 4c), сиды {BASE}–{BASE+NS-1}\n",
       f"N=100, T=8000, реверсал на t=4000, {NS} прогонов. Контроль — случайный пуассоновский сироп той же интенсивности, что у варианта в окне 1500–4000. ± — σ по прогонам.\n"]
M = {}
out += ["\n## 1. Доля на педали, еда, колебания\n", "σ/среднее — скользящее среднее доли на педали (окно 50) на тиках до реверсала, когда колония верит в верную педаль (с +200 тиков после открытия). "
        "Амплитуда 100–300 — высота спектрального пика доли на педали (1500–4000) в диапазоне периодов 100–300 тиков (доля муравьёв); период — где пик. σ(n_h) — размах числа сборщиков.\n",
        "| Вариант | на педали до | еды/тик до | σ/среднее | ампл. 100–300 | период пика | σ(n_h) | на педали после | еды/тик после |", "|---|---|---|---|---|---|---|---|---|"]
true0 = {v: [R[v][s]["pedal_est"] == R[v][s]["zpl"][0] for s in range(NS)] for v in V}
true1 = {v: [R[v][s]["pedal_est"] == R[v][s]["zpl"][1] for s in range(NS)] for v in V}
disc = {v: [fs(true0[v][s], 0, 200) for s in range(NS)] for v in V}
rel = {v: [fs(true1[v][s], 4000, 200) for s in range(NS)] for v in V}
osc = {}
for v in V:
    fp = A(v, "frac_pedal"); fo = A(v, "food"); cv, am, pe, nsd = [], [], [], []
    for s in range(NS):
        m50 = ma(fp[s].astype(float), 50); t0 = (disc[v][s] if disc[v][s] is not None else 0) + 200
        idx = np.arange(t0, 3950); idx = idx[true0[v][s][idx + 25]]
        if len(idx) > 100: cv.append(m50[idx].std() / m50[idx].mean())
        a_, p_, _, _ = spec_amp(fp[s, PRE]); am.append(a_); pe.append(p_); nsd.append(A(v, "n_h_target")[s, PRE].std())
    osc[v] = dict(cv=np.array(cv), amp=np.array(am), per=np.array(pe), nsd=np.array(nsd))
    M[v] = dict(fp=fp[:, PRE].mean(1), fo=fo[:, PRE].mean(1), fp2=fp[:, POST].mean(1), fo2=fo[:, POST].mean(1))
    out.append(f"| {lab[v]} | {ms(M[v]['fp'])} | {ms(M[v]['fo'])} | {ms(osc[v]['cv'])} | {ms(osc[v]['amp'])} | {np.median(osc[v]['per']):.0f} | {np.mean(osc[v]['nsd']):.1f} | {ms(M[v]['fp2'])} | {ms(M[v]['fo2'])} |")
out.append("\nРазличие с 4b (перестановочный Уэлч; доля до / еда до / σ/среднее / амплитуда 100–300):\n")
for v in V[1:]:
    ps = [welch_perm(a, b)[1] for a, b in [(M[v]["fp"], M["4b"]["fp"]), (M[v]["fo"], M["4b"]["fo"]), (osc[v]["cv"], osc["4b"]["cv"]), (osc[v]["amp"], osc["4b"]["amp"])]]
    out.append(f"- {lab[v]}: доля Δ={M[v]['fp'].mean()-M['4b']['fp'].mean():+.3f} (p={ps[0]:.2g}); еда Δ={M[v]['fo'].mean()-M['4b']['fo'].mean():+.2f} (p={ps[1]:.2g}); σ/ср. Δ={osc[v]['cv'].mean()-osc['4b']['cv'].mean():+.3f} (p={ps[2]:.2g}); амплитуда Δ={osc[v]['amp'].mean()-osc['4b']['amp'].mean():+.3f} (p={ps[3]:.2g})")
out += ["\n## 2. Убеждение, открытие, переобучение, контроль\n", "| Вариант | убеждение верно до | после | открытие, тиков | переобучение, тиков | ложная педаль в контроле (доля времени) | прогонов с устойчивой ложной | доля на педали в контроле | свободных муравьёв в среднем |", "|---|---|---|---|---|---|---|---|---|"]
for v in V:
    b1 = np.array([x[PRE].mean() for x in true0[v]]); b2 = np.array([x[POST].mean() for x in true1[v]])
    pe = A(v + "_ctrl", "pedal_est"); fr = (pe[:, 1500:] >= 0).mean(1); anyfp = sum(1 for s in range(NS) if fs(pe[s] >= 0, 0, 200) is not None)
    out.append(f"| {lab[v]} | {100*b1.mean():.0f} % | {100*b2.mean():.0f} % | {med(disc[v])} | {med(rel[v])} | {100*fr.mean():.1f} % | {anyfp}/{NS} | {A(v+'_ctrl','frac_pedal')[:, PRE].mean():.3f} | {A(v,'n_free')[:, PRE].mean():.1f} |")
dead = {}
out += ["\n## 3. Мёртвая педаль и переезд педали (t=4000)\n", "«Заметила» — с какого момента ≥100 тиков подряд колония не верит в старую педаль; «нашла новую» — ≥200 тиков подряд верит в новый блок. Только прогоны, где до события колония верила в старую педаль.\n"]
for mode, name in [("dead", "мёртвая педаль"), ("move", "педаль переехала в другой блок")]:
    out += [f"\n### {name}\n", "| Вариант | прогонов с найденной педалью | заметила, тиков | " + ("нашла новую, тиков |" if mode == "move" else "еды/тик 6000–8000 / до |"), "|---|---|---|---|"]
    for v in V:
        k = f"{v}_{mode}"; pe = A(k, "pedal_est"); z = ZP(k); fo = A(k, "food")
        ok = [s for s in range(NS) if (pe[s][3900:4000] == z[s][0]).mean() > 0.9]
        notice = [fs(pe[s] != z[s][0], 4000, 100) for s in ok]
        last = med([fs(pe[s] == z[s][2], 4000, 200) for s in ok]) if mode == "move" else f"{np.mean([fo[s,6000:].mean() for s in ok]):.2f} / {np.mean([fo[s,2500:4000].mean() for s in ok]):.2f}"
        dead[(v, mode)] = (ok, notice)
        out.append(f"| {lab[v]} | {len(ok)}/{NS} | {med(notice)} | {last} |")
open(TAB, "w").write("\n".join(out) + "\n"); print("\n".join(out))
if not FIG: sys.exit()
# ---------------- рисунки
SHOW = [v for v in ["4b", "4c"] if v in V]
S1 = 1
fig, ax = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
for i, v in enumerate(SHOW):
    a = ax[i]; fp = ma(A(v, "frac_pedal")[S1].astype(float), 25); a.plot(np.arange(len(fp)) + 12, fp, color=col[v], lw=1.1)
    pe = R[v][S1]["pedal_est"]; z = R[v][S1]["zpl"]; bel = (pe == z[0]) | (pe == z[1])
    a.fill_between(np.arange(len(pe)), 0, 0.7, where=bel, color="tab:green", alpha=0.10, step="mid")
    a.axvline(4000, color="gray", ls=":"); a.set_ylim(0, 0.7); a.set_ylabel("доля на педали"); a.set_title(lab[v] + ": доля на педали (зелёная заливка — колония верит в верную педаль)", fontsize=10, loc="left")
for i, v in enumerate(SHOW):
    ax[2].plot(A(v, "n_h_target")[S1], color=col[v], lw=1, label=f"{lab[v]}: сборщики")
    ax[2].plot(A(v, "n_A")[S1], color=col[v], lw=1, ls="--", alpha=0.7, label=f"{lab[v]}: вахта")
ax[2].set_ylabel("муравьёв"); ax[2].legend(fontsize=7, ncol=2); ax[2].set_title("число сборщиков (сплошная) и вахта на педали (пунктир)", fontsize=10, loc="left")
for v in V: ax[3].plot(np.arange(7901) + 50, ma(A(v, "frac_pedal").mean(0), 100), color=col[v], label=lab[v], lw=1.2)
ax[3].axvline(4000, color="gray", ls=":"); ax[3].set_ylim(0, 0.4); ax[3].legend(fontsize=7, ncol=3, loc="lower right"); ax[3].set_xlabel("такт"); ax[3].set_ylabel("среднее по прогонам")
ax[3].set_title("среднее по прогонам (скользящее среднее 100)", fontsize=10, loc="left")
plt.tight_layout(); plt.savefig("fig1_traces_reg.png", dpi=110); plt.close()
# спектр
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for v in V:
    Fs = []
    for s in range(NS):
        a_, p_, F, per = spec_amp(A(v, "frac_pedal")[s, PRE]); Fs.append(F)
    Fm = np.mean(Fs, 0); m = (per >= 40) & (per <= 800)
    ax[0].plot(per[m], Fm[m], color=col[v], label=lab[v], lw=1.5)
ax[0].axvspan(100, 300, color="gray", alpha=0.12); ax[0].set_xscale("log"); ax[0].set_xlabel("период, тиков"); ax[0].set_ylabel("средняя амплитуда спектра доли на педали"); ax[0].legend(fontsize=7); ax[0].set_title("спектр колебаний на педали (до реверсала), серая полоса — период 100–300", fontsize=10)
ax[1].bar(range(len(V)), [osc[v]["amp"].mean() for v in V], yerr=[osc[v]["amp"].std() / np.sqrt(NS) for v in V], color=[col[v] for v in V], capsize=3)
ax[1].set_xticks(range(len(V))); ax[1].set_xticklabels([short[v] for v in V], fontsize=8); ax[1].set_title("высота пика в периодах 100–300 (усы — ст. ошибка)", fontsize=10)
plt.tight_layout(); plt.savefig("fig2_spectrum_reg.png", dpi=110); plt.close()
# столбики
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5)); ax = ax.ravel(); x = np.arange(len(V))
def bar(a, vals, title, ylab, fmt="{:.2f}"):
    a.bar(x, [np.mean(v) for v in vals], yerr=[np.std(v) / np.sqrt(len(v)) for v in vals], color=[col[v] for v in V], capsize=3)
    for i, v in enumerate(vals): a.text(i, np.mean(v), fmt.format(np.mean(v)), ha="center", va="bottom", fontsize=8)
    a.set_xticks(x); a.set_xticklabels([short[v] for v in V], fontsize=8); a.set_title(title, fontsize=10); a.set_ylabel(ylab)
bar(ax[0], [M[v]["fo"] for v in V], "приход еды (до реверсала)", "еды/тик")
bar(ax[1], [osc[v]["cv"] for v in V], "размах колебаний на педали, σ/среднее", "σ/среднее")
bar(ax[2], [[x[PRE].mean() for x in true0[v]] for v in V], "убеждение верно (доля времени)", "доля")
bar(ax[3], [[(R[v + "_ctrl"][s]["pedal_est"][1500:] >= 0).mean() for s in range(NS)] for v in V], "ложные срабатывания в контроле", "доля", "{:.3f}")
bar(ax[4], [[(r if r is not None else 4000) for r in rel[v]] for v in V], "переобучение после реверсала (тиков)", "тиков", "{:.0f}")
bar(ax[5], [[(r if r is not None else 2000) for r in dead[(v, "dead")][1]] for v in V], "мёртвая педаль: заметила через (тиков)", "тиков", "{:.0f}")
plt.suptitle("Регулятор сборщиков: сводка (столбики — среднее по прогонам, усы — ст. ошибка)", fontsize=12); plt.tight_layout(); plt.savefig("fig3_bars_reg.png", dpi=110); plt.close()
print("figs ok")
