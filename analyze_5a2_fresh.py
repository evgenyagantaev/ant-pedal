"""Богатый отчёт по независимой перепроверке окна 5A.2.
python3 analyze_5a2_fresh.py results_5a2_fresh.pkl results_5a2_fresh.md
Не импортирует analyze_5a2.py (тот выполняется при импорте)."""
import numpy as np, pickle, sys
from stats_util import perm_p
from labels_5a2 import NAMES as LAB

D = pickle.load(open(sys.argv[1], "rb")); R = D["R"]; NS = D["NS"]; BASE = D["base"]
OUT = sys.argv[2]
NB = 9
ORDER = ["cam_K60", "p60", "c2", "lagb8", "lagb10", "lagb12"]
NAMES = {k: LAB.get(k, k) for k in ORDER if k in R}
V = [k for k in ORDER if k in R]


def trail_blocks(o):
    nest = int(o["nest_pl"]); r = nest // NB; out = set()
    for z in o["zpl"][:2]:
        z = int(z); a, b = sorted((z % NB, nest % NB))
        if z // NB == r: out |= {r * NB + c for c in range(a + 1, b)}
    return out


def spec_peak(x, a=1500, b=4000):
    y = x[a:b] - x[a:b].mean(); F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) * 4 / len(y)
    fr = np.fft.rfftfreq(len(y)); m = (fr >= 1 / 300) & (fr <= 1 / 100); return F[m].max()


def first(mask, t0=0):
    i = np.flatnonzero(mask[t0:]); return int(i[0]) if len(i) else None


def kind_of(pl, o, true_pl):
    if pl in trail_blocks(o): return "trail"
    zp = [int(z) for z in o["zpl"]]
    nr, nc = int(o["nest_pl"]) // NB, int(o["nest_pl"]) % NB
    if pl in zp: return "zone"
    if abs(pl // NB - nr) <= 1 and abs(pl % NB - nc) <= 1: return "nest-adj"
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
        w = (pe >= 0) & (pe != truth); w[:1500] = False; w[4000:4500] = False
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


def found(x):
    return [a for a in x if a is not None]


def med(x):
    y = found(x)
    return (f"{np.median(y):.0f}" if y else "—") + (f" ({len(y)}/{len(x)})" if len(y) < len(x) else "")


def mean_ci(x, d=2, scale=1.0, pct=False):
    x = np.array(x, float) * scale
    if len(x) == 0: return "—"
    se = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    if pct:
        return f"{x.mean():.{d}f} ± {se:.{d}f}%"
    return f"{x.mean():.{d}f} ± {se:.{d}f}"


def med_iqr(x):
    y = found(x)
    if not y: return "—"
    q = np.percentile(y, [25, 50, 75])
    s = f"{q[1]:.0f} [{q[0]:.0f}–{q[2]:.0f}]"
    if len(y) < len(x): s += f" ({len(y)}/{len(x)})"
    return s


def pct(x):
    return f"{100 * np.mean(x):.1f}%"


def fill4000(x):
    return [a if a is not None else 4000 for a in x]


def mw(a, b):
    return perm_p(fill4000(a), fill4000(b), n=5000)


def mw_mean(a, b):
    return perm_p(a, b, stat="mean", n=5000)


L = [
    f"## 5A.2: независимая перепроверка окна «еда после визита» на сидах {BASE}–{BASE + NS - 1}\n",
    "Это не настройка, а проверка вне выборки. Окно 0–10 тиков нашлось абляцией на проверочных сидах 2000–2015 "
    "(4.9% ложной педали в контроле, 99.9% верного убеждения, обнаружение 605 тиков) и могло быть подгонкой под те же сиды. "
    "Здесь сиды 3000+ раньше не использовались. Другие параметры не трогались.\n",
    "Варианты: (a) 5A.2 окно 0–10 (`lag_b=10`, `M_mat=20` — ровно как в абляции); "
    "(b) 5A.2 окно 0–15, тогдашнее умолчание (`lag_b=15`, `M_mat=25`); "
    "(c) 5A.1 память пути, K=60; (d) камера K=60 как эталон. "
    "Соседние окна 0–8 и 0–12 (`M_mat = lag_b + 10`, то же правило, что у 0–10 и у тогдашнего умолчания 0–15) проверяют, плато это или удачная точка. "
    "После этой проверки и второй (сиды 4000–4031) умолчание сменили на 0–8; таблица сохраняет тогдашние подписи.\n",
    f"T=8000, реверсал на 4000, {NS} прогонов. Обнаружение и переобучение в первой таблице — медиана тиков "
    f"(в скобках — сколько прогонов из {NS} вообще нашли, если не все). Во второй таблице — среднее ± 95% ДИ "
    "(для времён «не нашли» = 4000) и медиана [IQR] только по тем прогонам, где событие случилось. "
    "«Ложное убеждение» — доля тиков 1500–8000 (без 500 тиков сразу после реверсала), когда колония уверена в педали не там; "
    "«из них след» — когда это блок тропы между гнездом и зоной.\n",
    "| Вариант | обнаружение, тиков | верное убеждение до/после | переобучение после реверсала | еда/тик до/после | доля на клетках педали | σ/среднее | пик спектра 100–300 тиков (доля на педали / еда) | ложное убеждение (из них след) | кандидатов с данными |",
    "|---|---|---|---|---|---|---|---|---|---|",
]

SS, WK = {}, {}
for v in V:
    S, wk = stats_main(v); SS[v] = S; WK[v] = wk
    L.append(f"| {NAMES[v]} | {med(S['disc'])} | {pct(S['bel'])} / {pct(S['bel2'])} | {med(S['rel'])} | {np.mean(S['food']):.2f} / {np.mean(S['food2']):.2f} | {np.mean(S['frac']):.3f} | {np.mean(S['cv']):.2f} | {np.mean(S['pk']):.3f} / {np.mean(S['pkf']):.2f} | {pct(S['wrong'])} ({pct(S['wr_trail'])}) | {np.mean(S['ncand']):.0f} |")

L += [
    "\n### Средние и разброс (основная батарея)\n",
    "| Вариант | обнаружение, среднее ± 95% ДИ (не нашли = 4000) | обнаружение, медиана [IQR] | верное до, % | верное после, % | переобучение, среднее ± 95% ДИ | переобучение, медиана [IQR] | еда до | еда после | σ/среднее | ложное убеждение, % |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for v in V:
    S = SS[v]
    L.append(
        f"| {NAMES[v]} | {mean_ci(fill4000(S['disc']), 0)} | {med_iqr(S['disc'])} | "
        f"{mean_ci(S['bel'], 1, 100, True)} | {mean_ci(S['bel2'], 1, 100, True)} | "
        f"{mean_ci(fill4000(S['rel']), 0)} | {med_iqr(S['rel'])} | "
        f"{mean_ci(S['food'], 2)} | {mean_ci(S['food2'], 2)} | {mean_ci(S['cv'], 2)} | "
        f"{mean_ci(S['wrong'], 1, 100, True)} |"
    )

L += [
    "\n### Контроль, мёртвая педаль, педаль переехала, дальняя педаль\n",
    "| Вариант | контроль: доля тиков с ложной педалью | контроль, среднее ± 95% ДИ | мёртвая педаль: заметила за, тиков | после смерти уверена в чём-то | еда после смерти | педаль переехала: нашла новую за, тиков | верно после переезда | дальняя (15): обнаружение | дальняя: верно до/после | дальняя: еда до |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
CT, DS, MS, FS, FB, FD, BL = {}, {}, {}, {}, {}, {}, {}
for v in V:
    fp, wk = ctrl_stats(v) if v + "_ctrl" in R else ([0.0] * NS, {})
    CT[v] = (fp, wk)
    if v + "_dead" in R:
        nt, fb, fd = dead_stats(v); DS[v] = nt; FB[v] = fb; FD[v] = fd
    else:
        nt, fb, fd = [None] * NS, [0.0] * NS, [0.0] * NS; DS[v] = nt; FB[v] = fb; FD[v] = fd
    if v + "_move" in R:
        rl, bl = move_stats(v); MS[v] = rl; BL[v] = bl
    else:
        rl, bl = [None] * NS, [0.0] * NS; MS[v] = rl; BL[v] = bl
    if v + "_far" in R:
        F, _ = stats_main(v, "_far")
    else:
        F = {k: [None] * NS if k in ("disc",) else [0.0] * NS for k in ["disc", "bel", "bel2", "food"]}
    FS[v] = F
    L.append(
        f"| {NAMES[v]} | {pct(fp)} | {mean_ci(fp, 1, 100, True)} | {med(nt)} | {pct(fb)} | {np.mean(fd):.2f} | "
        f"{med(rl)} | {pct(bl)} | {med(F['disc'])} | {pct(F['bel'])} / {pct(F['bel2'])} | {np.mean(F['food']):.2f} |"
    )

L.append(f"\n### Какие блоки колония ошибочно принимала за педаль (основная батарея + контроль; блок (строка, столбец), тип, тиков суммарно по {NS} прогонам)\n")
for v in V:
    def fmt(d):
        return ", ".join(f"({p // NB},{p % NB}) {k} {n}" for (p, k), n in sorted(d.items(), key=lambda x: -x[1])[:5]) or "нет"
    L.append(f"- {NAMES[v]}: основная — {fmt(WK[v])}; контроль — {fmt(CT[v][1])}")

# Comparisons: requested pairs plus neighbors vs default and vs 0-10
pairs = [
    ("lagb10", "c2"), ("lagb10", "p60"), ("lagb10", "cam_K60"),
    ("c2", "p60"), ("c2", "cam_K60"), ("p60", "cam_K60"),
    ("lagb8", "lagb10"), ("lagb12", "lagb10"), ("lagb8", "c2"), ("lagb12", "c2"),
    ("lagb8", "lagb12"),
]
L.append("\n### Сравнения (перестановочный тест; «не нашли» = 4000 тиков)\n")
for a, b in pairs:
    if a in SS and b in SS:
        L.append(
            f"- {NAMES[a]} против {NAMES[b]}: обнаружение {med(SS[a]['disc'])} против {med(SS[b]['disc'])} (p={mw(SS[a]['disc'], SS[b]['disc']):.3g}); "
            f"верное до {pct(SS[a]['bel'])} против {pct(SS[b]['bel'])} (p={mw_mean(SS[a]['bel'], SS[b]['bel']):.3g}); "
            f"еда {np.mean(SS[a]['food']):.2f} против {np.mean(SS[b]['food']):.2f} (p={mw_mean(SS[a]['food'], SS[b]['food']):.3g}); "
            f"σ/ср. {np.mean(SS[a]['cv']):.2f} против {np.mean(SS[b]['cv']):.2f} (p={mw_mean(SS[a]['cv'], SS[b]['cv']):.3g}); "
            f"переобучение {med(SS[a]['rel'])} против {med(SS[b]['rel'])} (p={mw(SS[a]['rel'], SS[b]['rel']):.3g})"
            + (f"; ложная педаль в контроле {pct(CT[a][0])} против {pct(CT[b][0])} (p={mw_mean(CT[a][0], CT[b][0]):.3g})" if a in CT and b in CT else "")
        )

# Per-seed discovery and control false-pedal for the window variants, to judge plateau
L.append("\n### По сидам: обнаружение (тиков) и ложная педаль в контроле\n")
L.append("| сид | " + " | ".join(f"{NAMES[v]}: обнар. / ложн. контр." for v in V) + " |")
L.append("|" + "|".join(["---"] * (1 + len(V))) + "|")
for s in range(NS):
    cells = []
    for v in V:
        d = SS[v]["disc"][s]
        ds = "—" if d is None else str(d)
        fp = f"{100 * CT[v][0][s]:.1f}%" if v in CT else "—"
        cells.append(f"{ds} / {fp}")
    L.append(f"| {BASE + s} | " + " | ".join(cells) + " |")

open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
