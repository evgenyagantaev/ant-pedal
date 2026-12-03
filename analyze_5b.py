"""Отчёт АРХ 5B: python3 analyze_5b.py <results.pkl> <out.md> "<заголовок>"
Не импортирует analyze_5a2.py (тот выполняется при импорте)."""
import numpy as np, pickle, sys
from stats_util import perm_p
from labels_5b import NAMES as LAB

D = pickle.load(open(sys.argv[1], "rb")); R = D["R"]; NS = D["NS"]; BASE = D["base"]
OUT = sys.argv[2]; TITLE = sys.argv[3] if len(sys.argv) > 3 else 'АРХ 5B'
NB = 9
ORDER = ["cam_K60", "p60", "c2", "c8", "b5", "b5_nopay", "b5_nopay_prop", "b5_nopay_nov", "b5_nopher", "b5_globq", "b5_nopher_globq", "b5_noexcl", "b5_encall", "b5_needprop", "b5_q1", "b5_q3", "b5_k0p20", "b5_k0p80"]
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



SS, WK, CT = {}, {}, {}
for v in V:
    S, wk = stats_main(v); SS[v] = S; WK[v] = wk
    CT[v] = ctrl_stats(v) if v + "_ctrl" in R else ([0.0] * NS, {})
def longep(fp): return int(sum(x > 0.4 for x in fp))
L = [f"## {TITLE}\n", f"Сиды {BASE}–{BASE + NS - 1} ({NS} прогонов), T=8000, реверсал на 4000. «Не нашли» = 4000 тиков. Среднее ± 95% ДИ; «длинных ложных эпизодов» — прогонов, где ложная педаль держалась >40% тиков контроля.\n",
     "| Вариант | обнаружение, медиана [IQR] | верное убеждение до / после | переобучение, медиана [IQR] | еда/тик до | еда/тик после | σ/среднее | ложная педаль в контроле, среднее ± ДИ | медиана | длинных эпизодов | мёртвая педаль: заметила за, тиков |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
DS = {}
for v in V:
    S = SS[v]; fp = CT[v][0]
    nt = dead_stats(v)[0] if v + "_dead" in R else [None] * NS; DS[v] = nt
    L.append(f"| {NAMES[v]} | {med_iqr(S['disc'])} | {mean_ci(S['bel'], 1, 100, True)} / {mean_ci(S['bel2'], 1, 100, True)} | {med_iqr(S['rel'])} | {mean_ci(S['food'], 2)} | {mean_ci(S['food2'], 2)} | {mean_ci(S['cv'], 2)} | "
             f"{mean_ci(fp, 1, 100, True)} | {100 * np.median(fp):.1f}% | {longep(fp)}/{NS} | {med(nt) if v + '_dead' in R else '—'} |")
L.append("\n### Какие блоки колония ошибочно принимала за педаль (основная батарея и контроль; (строка, столбец), тип, тиков суммарно)\n")
for v in V:
    def fmt(d): return ", ".join(f"({p // NB},{p % NB}) {k} {n}" for (p, k), n in sorted(d.items(), key=lambda x: -x[1])[:5]) or "нет"
    L.append(f"- {NAMES[v]}: основная — {fmt(WK[v])}; контроль — {fmt(CT[v][1])}")
    tot = sum(CT[v][1].values()) or 1
    kinds = {}
    for (p_, k_), n in CT[v][1].items(): kinds[k_] = kinds.get(k_, 0) + n
    L.append("  - контроль по типам блока: " + (", ".join(f"{k} {100 * n / tot:.0f}%" for k, n in sorted(kinds.items(), key=lambda x: -x[1])) or "нет"))
pairs = [("b5", "c2"), ("b5", "c8"), ("b5", "p60"), ("b5", "cam_K60"), ("c2", "p60"), ("b5_nopay", "b5"), ("b5_nopay_nov", "b5"), ("b5_nopher", "b5"), ("b5_globq", "b5")]
L.append("\n### Сравнения (перестановочный тест; «не нашли» = 4000 тиков)\n")
for a, b in pairs:
    if a in SS and b in SS:
        L.append(f"- {NAMES[a]} против {NAMES[b]}: обнаружение {med(SS[a]['disc'])} против {med(SS[b]['disc'])} (p={mw(SS[a]['disc'], SS[b]['disc']):.3g}); верное до {pct(SS[a]['bel'])} против {pct(SS[b]['bel'])} (p={mw_mean(SS[a]['bel'], SS[b]['bel']):.3g}); "
                 f"еда {np.mean(SS[a]['food']):.2f} против {np.mean(SS[b]['food']):.2f} (p={mw_mean(SS[a]['food'], SS[b]['food']):.3g}); переобучение {med(SS[a]['rel'])} против {med(SS[b]['rel'])} (p={mw(SS[a]['rel'], SS[b]['rel']):.3g})"
                 + (f"; ложная педаль в контроле {pct(CT[a][0])} против {pct(CT[b][0])} (p={mw_mean(CT[a][0], CT[b][0]):.3g})" if a in CT and b in CT else ""))
L.append("\n### По сидам: обнаружение / ложная педаль в контроле\n")
L.append("| сид | " + " | ".join(NAMES[v] for v in V) + " |"); L.append("|" + "|".join(["---"] * (1 + len(V))) + "|")
for s in range(NS):
    L.append(f"| {BASE + s} | " + " | ".join(f"{'—' if SS[v]['disc'][s] is None else SS[v]['disc'][s]} / {100 * CT[v][0][s]:.1f}%" for v in V) + " |")
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L))
