"""Анализ мира без остановок. python3 analyze_walk.py results_walk.pkl results_walk_table.md [figs|nofigs]"""
import numpy as np, pickle, sys
from stats_util import perm_p
D = pickle.load(open(sys.argv[1], "rb")); R = D["R"]; NS = D["NS"]
OUT = sys.argv[2]; FIGS = len(sys.argv) < 4 or sys.argv[3] == "figs"
NB = 9
NAMES = {"4b": "4b, камера", "4c": "4c, камера", "4b_trace": "4b, отчёт по памяти пути", "4c_trace": "4c, отчёт по памяти пути",
         "4b_pass": "4b, камера, без ожидания в кормушке", "4c_pass": "4c, камера, без ожидания в кормушке",
         "4b_nodith": "4b без дизера", "4b_noprobe": "4b без проб", "4b_noint": "4b без проб и без дизера",
         "4b_allvis": "4b, считаются все (и несущие, и сборщики)", "4c_allvis": "4c, считаются все"}
V = [v for v in NAMES if v in R]
def trail_blocks(o):
    nest = int(o["nest_pl"]); r = nest // NB; out = set()
    for z in o["zpl"][:2]:
        z = int(z); a, b = sorted((z % NB, nest % NB))
        if z // NB == r: out |= {r * NB + c for c in range(a + 1, b)}
    return out
def first(mask, t0=0):
    i = np.flatnonzero(mask[t0:]); return int(i[0]) if len(i) else None
def kind_of(pl, o, true_pl):
    if pl in trail_blocks(o): return "trail"
    zp = [int(z) for z in o["zpl"]]
    if pl in zp: return "zone"
    if abs(pl // NB - true_pl // NB) <= 1 and abs(pl % NB - true_pl % NB) <= 1: return "near"
    return "other"
def stats_main(v, suf=""):
    rr = R[v + suf]; S = {k: [] for k in ["disc", "bel", "rel", "bel2", "food", "food2", "frac", "cv", "wrong", "wr_trail", "ncand"]}; wk = {}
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
        S["ncand"].append(o["n_cand"][1500:].mean())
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
     "| Вариант | обнаружение, тиков | верное убеждение до/после | переобучение после реверсала | еда/тик до/после | доля на клетках педали | σ/среднее | ложное убеждение (из них след) | кандидатов с данными |", "|---|---|---|---|---|---|---|---|---|"]
SS = {}
for v in V:
    S, wk = stats_main(v); SS[v] = S
    L.append(f"| {NAMES[v]} | {med(S['disc'])} | {pct(S['bel'])} / {pct(S['bel2'])} | {med(S['rel'])} | {np.mean(S['food']):.2f} / {np.mean(S['food2']):.2f} | {np.mean(S['frac']):.3f} | {np.mean(S['cv']):.2f} | {pct(S['wrong'])} ({pct(S['wr_trail'])}) | {np.mean(S['ncand']):.0f} |")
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
# абляция: тесты
def mw(a, b, alt="two-sided"):
    a = [x if x is not None else 4000 for x in a]; b = [x if x is not None else 4000 for x in b]
    return perm_p(a, b, n=5000)
L.append("\n### Абляция (перестановочный тест разности медиан; «не нашли» = 4000 тиков)\n")
for ab in ["4b_nodith", "4b_noprobe", "4b_noint"]:
    if ab in R:
        L.append(f"- {NAMES[ab]} против 4b: переобучение {med(SS[ab]['rel'])} против {med(SS['4b']['rel'])}, p={mw(SS[ab]['rel'], SS['4b']['rel']):.3g}; "
                 f"мёртвая педаль {med(DS[ab])} против {med(DS['4b'])}, p={mw(DS[ab], DS['4b']):.3g}; переезд {med(MS[ab])} против {med(MS['4b'])}, p={mw(MS[ab], MS['4b']):.3g}; еда до {np.mean(SS[ab]['food']):.2f} против {np.mean(SS['4b']['food']):.2f}")
for a, b in [("4b_allvis", "4b"), ("4c_allvis", "4c"), ("4b_trace", "4b"), ("4c_trace", "4c"), ("4b_pass", "4b"), ("4c_pass", "4c"), ("4c", "4b")]:
    if a in R and b in R:
        L.append(f"- {NAMES[a]} против {NAMES[b]}: обнаружение {med(SS[a]['disc'])} против {med(SS[b]['disc'])} (p={mw(SS[a]['disc'], SS[b]['disc']):.3g}); верное до {pct(SS[a]['bel'])} против {pct(SS[b]['bel'])}; ложное {pct(SS[a]['wrong'])} против {pct(SS[b]['wrong'])}; еда {np.mean(SS[a]['food']):.2f} против {np.mean(SS[b]['food']):.2f}")
L.append(f"\nСкорость сиропа для контроля (средняя по батарее, t=1500–4000): " + ", ".join(f"{v} {D['rates'][v]:.2f}" for v in V))
pre = []
for v in ["4b", "4c"]:
    if v in R: pre.append(f"{v}: {np.mean([R[v][s]['syrup_prod'][:600].mean() for s in range(NS)]):.3f}/тик")
L.append("Фоновое капанье сиропа от случайно пробегающих до обнаружения педали (t=0–600): " + ", ".join(pre))
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L))
if FIGS:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sm = lambda x, w=100: np.convolve(x, np.ones(w) / w, "same")
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    for v, c in [("4b", "C0"), ("4c", "C1"), ("4b_trace", "C2"), ("4b_pass", "C3"), ("4b_allvis", "C7")]:
        if v not in R: continue
        fpm = np.mean([R[v][s]["frac_pedal"] for s in range(NS)], 0); fd = np.mean([R[v][s]["food"] for s in range(NS)], 0)
        bel = np.mean([R[v][s]["pedal_est"] == np.r_[np.full(4000, R[v][s]["zpl"][0]), np.full(4000, R[v][s]["zpl"][1])] for s in range(NS)], 0)
        ax[0].plot(sm(fpm), c, label=NAMES[v]); ax[1].plot(sm(fd), c); ax[2].plot(sm(bel, 20), c)
    fpc = np.mean([R["4b_ctrl"][s]["frac_pedal"] for s in range(NS)], 0); ax[0].plot(sm(fpc), "k--", label="контроль (случайный сироп), 4b")
    ax[1].plot(sm(np.mean([R["4b_ctrl"][s]["food"] for s in range(NS)], 0)), "k--")
    ax[0].set_ylabel("доля колонии\nна клетках педали"); ax[1].set_ylabel("еда в гнездо/тик"); ax[2].set_ylabel("доля прогонов\nс верной педалью")
    for a in ax: a.axvline(4000, color="g", ls=":"); a.grid(alpha=.3)
    ax[0].legend(fontsize=8, ncol=2); ax[2].set_xlabel("тик (реверсал на 4000)")
    fig.suptitle("Мир без остановок: никто не стоит, сироп от всех на клетках педали, средние по 16 сидам"); fig.tight_layout(); fig.savefig("fig1_traces_walk.png", dpi=110); plt.close(fig)
    # карты корреляций: камера (не несущие) против «все»
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
    for a, (v, ttl) in zip(ax, [("4b", "камера: не несущие, не сборщики"), ("4b_allvis", "камера: все муравьи (с тропой)"), ("4b_trace", "отчёт по памяти пути")]):
        if v not in R: continue
        mp = [m for m in R[v][0]["maps"] if 2000 <= m[0] <= 3800]
        q = np.mean([m[1] / max(m[2], 1e-6) for m in mp], 0); tst = mp[-1][5]
        img = np.where(tst, q, np.nan).reshape(NB, NB)
        im = a.imshow(img, cmap="RdBu_r", vmin=-1.2, vmax=1.2); a.set_title(ttl + f"\n{v}, сид {D['base']}, t=2000–3800", fontsize=9)
        o = R[v][0]
        for z, lab in [(o["zpl"][0], "A"), (o["zpl"][1], "B"), (o["nest_pl"], "гн")]: a.text(int(z) % NB, int(z) // NB, lab, ha="center", va="center", fontsize=10, weight="bold")
        for tb in trail_blocks(o): a.add_patch(plt.Rectangle((tb % NB - .5, tb // NB - .5), 1, 1, fill=False, ec="orange", lw=2))
        a.set_xticks(range(NB)); a.set_yticks(range(NB))
    fig.colorbar(im, ax=ax, shrink=.8, label="корреляция / порог значимости (>1 — значимо)")
    fig.suptitle("Корреляция «прохождения через блок → еда» по всем 81 блокам (оранжевая рамка — блоки тропы)", fontsize=10)
    fig.savefig("fig2_corrmap_walk.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    # абляция
    VV = [v for v in ["4b", "4b_nodith", "4b_noprobe", "4b_noint", "4c", "4b_trace", "4b_pass", "4b_allvis"] if v in R]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
    def box(a, data, ttl):
        dd = [[x if x is not None else 4000 for x in d] for d in data]
        a.boxplot(dd, showmeans=True); a.set_xticks(range(1, len(VV) + 1)); a.set_xticklabels(VV, rotation=50, ha="right", fontsize=8); a.set_title(ttl, fontsize=9); a.grid(alpha=.3)
    box(ax[0], [SS[v]["rel"] for v in VV], "переобучение после реверсала, тиков\n(4000 = не переобучилась)")
    box(ax[1], [DS[v] for v in VV], "мёртвая педаль: заметила за, тиков")
    box(ax[2], [MS[v] for v in VV], "педаль переехала: нашла за, тиков")
    box(ax[3], [SS[v]["food"] for v in VV], "еда/тик до реверсала")
    fig.suptitle("Нужны ли пробы и дизер в мире без остановок (16 сидов)"); fig.tight_layout(); fig.savefig("fig3_ablation_walk.png", dpi=110); plt.close(fig)
    print("figs ok")
