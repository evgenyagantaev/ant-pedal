"""Анализ мира без остановок. python3 analyze_walk.py results_walk.pkl results_walk_table.md [figs|nofigs]"""
import numpy as np, pickle, sys
from stats_util import perm_p
D = pickle.load(open(sys.argv[1], "rb")); R = D["R"]; NS = D["NS"]
OUT = sys.argv[2]; FIGS = len(sys.argv) < 4 or sys.argv[3] == "figs"
NB = 9
NAMES = {"4b_old": "4b, прежний подсчёт", "4b_new": "4b, новый подсчёт", "4c_old": "4c, прежний подсчёт", "4c_new": "4c, новый подсчёт",
         "4b_new_pass": "4b, новый, без ожидания", "4c_new_pass": "4c, новый, без ожидания", "4c_new_nodith": "4c новый, без дизера",
         "4c_new_trace": "4c новый, память пути", "4c_new_noint": "4c новый, без проб и дизера", "4c_new_jit": "4c новый, смены разнесены (разброс 250)"}
V = [v for v in NAMES if v in R]
def trail_blocks(o):
    nest = int(o["nest_pl"]); r = nest // NB; out = set()
    for z in o["zpl"][:2]:
        z = int(z); a, b = sorted((z % NB, nest % NB))
        if z // NB == r: out |= {r * NB + c for c in range(a + 1, b)}
    return out
def spec_peak(x, a=1500, b=4000):
    y = x[a:b] - x[a:b].mean(); F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) * 4 / len(y); fr = np.fft.rfftfreq(len(y)); m = (fr >= 1 / 300) & (fr <= 1 / 100); return F[m].max()
def first(mask, t0=0):
    i = np.flatnonzero(mask[t0:]); return int(i[0]) if len(i) else None
def kind_of(pl, o, true_pl):
    if pl in trail_blocks(o): return "trail"
    zp = [int(z) for z in o["zpl"]]
    if pl in zp: return "zone"
    if abs(pl // NB - true_pl // NB) <= 1 and abs(pl % NB - true_pl % NB) <= 1: return "near"
    return "other"
def stats_main(v, suf=""):
    rr = R[v + suf]; S = {k: [] for k in ["disc", "bel", "rel", "bel2", "food", "food2", "frac", "cv", "wrong", "wr_trail", "ncand", "pk", "pkf"]}; wk = {}
    for s in range(NS):
        o = rr[s]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1]); pe = o["pedal_est"]
        S["disc"].append(first(pe[:4000] == z0)); S["bel"].append((pe[1500:4000] == z0).mean())
        rl = first(pe[4000:] == z1); S["rel"].append(rl); S["bel2"].append((pe[5500:] == z1).mean())
        S["food"].append(o["food"][1500:4000].mean()); S["food2"].append(o["food"][5500:].mean()); S["frac"].append(o["frac_pedal"][1500:4000].mean())
        m = np.convolve(o["frac_pedal"], np.ones(50) / 50, "valid")[1500:3950]; S["cv"].append(m.std() / max(m.mean(), 1e-9))
        truth = np.r_[np.full(4000, z0), np.full(len(pe) - 4000, z1)]
        w = (pe >= 0) & (pe != truth); w[:1500] = False; w[4000:4500] = False   # первые 500 тиков после реверсала не считаем (старое убеждение законно)
        S["wrong"].append(w.sum() / (len(pe) - 2000))
        ks = [kind_of(int(p), o, int(t)) for p, t in zip(pe[w], truth[w])]
        S["wr_trail"].append(sum(k == "trail" for k in ks) / (len(pe) - 2000))
        for p_, k_ in zip(pe[w], ks): wk[(int(p_), k_)] = wk.get((int(p_), k_), 0) + 1
        S["ncand"].append(o["n_cand"][1500:].mean()); S["pk"].append(spec_peak(o["frac_pedal"])); S["pkf"].append(spec_peak(o["food"]))
    return S, wk
def ctrl_stats(v):
    rr = R[v + "_ctrl"]; fp = []; wk = {}
    for s in range(NS):
        o = rr[s]; pe = o["pedal_est"]; m = pe[1500:] >= 0; fp.append(m.mean())
        for p_ in pe[1500:][m]: k_ = kind_of(int(p_), o, int(o["zpl"][0])); wk[(int(p_), k_)] = wk.get((int(p_), k_), 0) + 1
    return fp, wk
def dead_stats(v):
    rr = R[v + "_dead"]; nt = []; fb = []; fd = []
    for s in range(NS):
        o = rr[s]; pe = o["pedal_est"]; z0 = int(o["zpl"][0])
        if pe[3990] != z0: nt.append(None)
        else: nt.append(first(pe[4000:] != z0))
        fb.append((pe[5000:] >= 0).mean()); fd.append(o["food"][5000:].mean())
    return nt, fb, fd
def move_stats(v):
    rr = R[v + "_move"]; rl = []; bl = []
    for s in range(NS):
        o = rr[s]; pe = o["pedal_est"]; z2 = int(o["zpl"][2]); rl.append(first(pe[4000:] == z2)); bl.append((pe[5500:] == z2).mean())
    return rl, bl
def med(x):
    y = [a for a in x if a is not None]; return (f"{np.median(y):.0f}" if y else "—") + (f" ({len(y)}/{len(x)})" if len(y) < len(x) else "")
def mci(x, d=2):
    x = np.array(x, float); return f"{x.mean():.{d}f} ± {1.96 * x.std(ddof=1) / np.sqrt(len(x)):.{d}f}"
def pct(x): return f"{100 * np.mean(x):.1f}%"
L = [f"## Мир без остановок: сиды {D['base']}–{D['base'] + NS - 1}, T=8000, реверсал на 4000\n",
     "Обнаружение и переобучение — медиана тиков (в скобках — сколько прогонов из 16 вообще нашли, если не все). «Ложное убеждение» — доля тиков 1500–8000 (без 500 тиков сразу после реверсала), когда колония уверена в педали не там; «из них след» — когда это блок тропы между гнездом и зоной.\n",
     "| Вариант | обнаружение, тиков | верное убеждение до/после | переобучение после реверсала | еда/тик до/после | доля на клетках педали | σ/среднее | пик спектра 100–300 тиков (доля на педали / еда) | ложное убеждение (из них след) | кандидатов с данными |", "|---|---|---|---|---|---|---|---|---|---|"]
SS = {}
for v in V:
    S, wk = stats_main(v); SS[v] = S
    L.append(f"| {NAMES[v]} | {med(S['disc'])} | {pct(S['bel'])} / {pct(S['bel2'])} | {med(S['rel'])} | {np.mean(S['food']):.2f} / {np.mean(S['food2']):.2f} | {np.mean(S['frac']):.3f} | {np.mean(S['cv']):.2f} | {np.mean(S['pk']):.3f} / {np.mean(S['pkf']):.2f} | {pct(S['wrong'])} ({pct(S['wr_trail'])}) | {np.mean(S['ncand']):.0f} |")
L += ["\n### Контроль, мёртвая педаль, педаль переехала, дальняя педаль\n",
      "| Вариант | контроль: доля тиков с ложной педалью | мёртвая педаль: заметила за, тиков | после смерти уверена в чём-то | еда после смерти | педаль переехала: нашла новую за, тиков | верно после переезда | дальняя (15): обнаружение | дальняя: верно до/после | дальняя: еда до |", "|---|---|---|---|---|---|---|---|---|---|"]
CT = {}; DS = {}; MS = {}; FS = {}
for v in V:
    fp, wk = ctrl_stats(v); CT[v] = (fp, wk); nt, fb, fd = dead_stats(v); DS[v] = nt; rl, bl = move_stats(v); MS[v] = rl
    F, _ = stats_main(v, "_far"); FS[v] = F
    L.append(f"| {NAMES[v]} | {pct(fp)} | {med(nt)} | {pct(fb)} | {np.mean(fd):.2f} | {med(rl)} | {pct(bl)} | {med(F['disc'])} | {pct(F['bel'])} / {pct(F['bel2'])} | {np.mean(F['food']):.2f} |")
L.append("\n### Какие блоки колония ошибочно принимала за педаль (основная батарея + контроль; блок (строка, столбец), тип, тиков суммарно по 16 прогонам)\n")
for v in V:
    _, wk = stats_main(v); _, wc = CT[v]
    def fmt(d): return ", ".join(f"({p // NB},{p % NB}) {k} {n}" for (p, k), n in sorted(d.items(), key=lambda x: -x[1])[:5]) or "нет"
    L.append(f"- {NAMES[v]}: основная — {fmt(wk)}; контроль — {fmt(wc)}")
def mw(a, b):
    a = [x if x is not None else 4000 for x in a]; b = [x if x is not None else 4000 for x in b]
    return perm_p(a, b, n=5000)
def mw_mean(a, b): return perm_p(a, b, stat="mean", n=5000)
L.append("\n### Сравнения (перестановочный тест; «не нашли» = 4000 тиков)\n")
for a, b in [("4b_new", "4b_old"), ("4c_new", "4c_old"), ("4c_new", "4b_new"), ("4c_old", "4b_old"), ("4c_new_pass", "4c_new"), ("4c_new_nodith", "4c_new"), ("4c_new_trace", "4c_new"), ("4c_new_jit", "4c_new")]:
    if a in R and b in R:
        L.append(f"- {NAMES[a]} против {NAMES[b]}: обнаружение {med(SS[a]['disc'])} против {med(SS[b]['disc'])}; верное до {pct(SS[a]['bel'])} против {pct(SS[b]['bel'])}; еда {np.mean(SS[a]['food']):.2f} против {np.mean(SS[b]['food']):.2f} (p={mw_mean(SS[a]['food'], SS[b]['food']):.3g}); "
                 f"σ/ср. {np.mean(SS[a]['cv']):.2f} против {np.mean(SS[b]['cv']):.2f} (p={mw_mean(SS[a]['cv'], SS[b]['cv']):.3g}); пик {np.mean(SS[a]['pk']):.3f} против {np.mean(SS[b]['pk']):.3f} (p={mw_mean(SS[a]['pk'], SS[b]['pk']):.3g}); переобучение {med(SS[a]['rel'])} против {med(SS[b]['rel'])} (p={mw(SS[a]['rel'], SS[b]['rel']):.3g})")
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L))
if FIGS:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sm = lambda x, w=60: np.convolve(x, np.ones(w) / w, "same")
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    one = 0
    for v, c in [("4b_old", "C7"), ("4b_new", "C0"), ("4c_new", "C1")]:
        if v in R:
            ax[0, 0].plot(range(1000, 4000), sm(R[v][one]["frac_pedal"])[1000:4000], c, label=NAMES[v])
            ax[1, 0].plot(range(1000, 4000), sm(R[v][one]["food"], 100)[1000:4000], c)
    ax[0, 0].set_title(f"один прогон (сид {D['base'] + one}): доля колонии на клетках педали"); ax[0, 0].legend(fontsize=8); ax[1, 0].set_title("еда в гнездо за тик")
    for v, c in [("4b_new", "C0"), ("4c_new", "C1"), ("4c_new_nodith", "C2")]:
        if v not in R: continue
        P_ = []
        for s_ in range(NS):
            y = R[v][s_]["frac_pedal"][1500:4000]; y = y - y.mean(); F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) * 4 / len(y); P_.append(F)
        fr = np.fft.rfftfreq(2500); m = (fr > 1 / 600) & (fr < 1 / 40)
        ax[0, 1].plot(1 / fr[m], np.mean(P_, 0)[m], c, label=NAMES[v])
    ax[0, 1].axvspan(100, 300, color="y", alpha=.15); ax[0, 1].set_xscale("log"); ax[0, 1].set_xlabel("период, тиков"); ax[0, 1].set_title("средний спектр доли на педали (амплитуда)"); ax[0, 1].legend(fontsize=8)
    VV = [v for v in NAMES if v in R]
    ax[1, 1].boxplot([SS[v]["pk"] for v in VV], showmeans=True); ax[1, 1].set_xticks(range(1, len(VV) + 1)); ax[1, 1].set_xticklabels(VV, rotation=45, ha="right", fontsize=7); ax[1, 1].set_title("пик спектра 100–300 тиков по сидам")
    for a in ax.ravel(): a.grid(alpha=.3)
    fig.suptitle("Автоколебания: регулятор 4b против 4c, новый подсчёт проходов"); fig.tight_layout(); fig.savefig("fig1_oscillation_count.png", dpi=110); plt.close(fig)
    # корреляционные карты: прежний и новый подсчёт
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for a, v in zip(ax, ["4b_old", "4c_new"]):
        mp = [m for m in R[v][0]["maps"] if 2000 <= m[0] <= 3800]; q = np.mean([m[1] / max(m[2], 1e-6) for m in mp], 0); tst = mp[-1][5]
        im = a.imshow(np.where(tst, q, np.nan).reshape(NB, NB), cmap="RdBu_r", vmin=-1.2, vmax=1.2); a.set_title(NAMES[v] + f", сид {D['base']}", fontsize=9)
        o = R[v][0]
        for z, lab in [(o["zpl"][0], "A"), (o["zpl"][1], "B"), (o["nest_pl"], "гн")]: a.text(int(z) % NB, int(z) // NB, lab, ha="center", va="center", weight="bold")
    fig.colorbar(im, ax=ax, shrink=.8, label="корреляция / порог"); fig.savefig("fig2_corrmap_count.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    print("figs ok")
