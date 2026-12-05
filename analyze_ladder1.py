"""Отчёт по ступени 1 лестницы (зал разведки вместо логов).
python3 analyze_ladder1.py <выход.md> <заголовок> <a.pkl> [b.pkl ...]   (варианты из всех pkl складываются)"""
import numpy as np, pickle, sys
from stats_util import perm_p
NB = 9
OUT, TITLE = sys.argv[1], sys.argv[2]
R = {}; NS = None; BASE = None
for f in sys.argv[3:]:
    D = pickle.load(open(f, "rb")); R.update(D["R"]); NS = D["NS"]; BASE = D["base"]
NAMES = {"p60": "5A.1 (коррелятор + перестановочный тест, K=60)", "c2": "v1 = 5A.2 (логи, окно 0–8)", "h1": "**ступень 1: зал разведки** ★",
         "c2_r1": "v1, сдвиг генератора 1", "c2_r2": "v1, сдвиг генератора 2",
         "h1_r1": "ступень 1, сдвиг генератора 1", "h1_r2": "ступень 1, сдвиг генератора 2", "h1_r3": "ступень 1, сдвиг генератора 3",
         "h1_k1": "k=1 (метит 1 последний блок)", "h1_k2": "k=2", "h1_k5": "k=5", "h1_k8": "k=8",
         "h1_n0": "интегратор пути без шума", "h1_n20": "шум интегратора 20% (поворот 20°, дрожание 2 клетки)",
         "h1_th5": "испарение τ_h=5", "h1_th50": "τ_h=50", "h1_th200": "τ_h=200", "h1_own": "разведчик идёт только в свои пятна (как в v1, но память k блоков)"}
V = [k for k in NAMES if k in R]

def trail_blocks(o):
    nest = int(o["nest_pl"]); r = nest // NB; out = set()
    for z in o["zpl"][:2]:
        z = int(z); a, b = sorted((z % NB, nest % NB))
        if z // NB == r: out |= {r * NB + c for c in range(a + 1, b)}
    return out
def kind_of(pl, o, true_pl):
    if pl in trail_blocks(o): return "тропа"
    nr, nc = int(o["nest_pl"]) // NB, int(o["nest_pl"]) % NB
    if pl in [int(z) for z in o["zpl"]]: return "зона"
    if abs(pl // NB - nr) <= 1 and abs(pl % NB - nc) <= 1: return "у гнезда"
    if abs(pl // NB - true_pl // NB) <= 1 and abs(pl % NB - true_pl % NB) <= 1: return "сосед педали"
    return "прочее"
def first(mask):
    i = np.flatnonzero(mask); return int(i[0]) if len(i) else None
def runs(mask):
    m = np.r_[0, mask.astype(int), 0]; d = np.diff(m); return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
def stats_main(v):
    S = {k: [] for k in ["disc", "bel", "bel2", "rel", "food", "food2", "cv", "wrong", "starv1", "starv2", "mis", "marks"]}; wk = {}
    for s in range(NS):
        o = R[v][s]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1]); pe = o["pedal_est"]
        S["disc"].append(first(pe[:4000] == z0)); S["bel"].append((pe[1500:4000] == z0).mean())
        S["rel"].append(first(pe[4000:] == z1)); S["bel2"].append((pe[5500:] == z1).mean())
        S["food"].append(o["food"][1500:4000].mean()); S["food2"].append(o["food"][5500:].mean())
        S["starv1"].append(o["food"][1500:4000].mean() < 0.7); S["starv2"].append(o["food"][5500:].mean() < 0.7)
        m = np.convolve(o["frac_pedal"], np.ones(50) / 50, "valid")[1500:3950]; S["cv"].append(m.std() / max(m.mean(), 1e-9))
        truth = np.r_[np.full(4000, z0), np.full(len(pe) - 4000, z1)]
        w = (pe >= 0) & (pe != truth); w[:1500] = False; w[4000:4500] = False; S["wrong"].append(w.sum() / (len(pe) - 2000))
        for p_, t_ in zip(pe[w], truth[w]): k_ = kind_of(int(p_), o, int(t_)); wk[k_] = wk.get(k_, 0) + 1
        S["mis"].append(o.get("n_mis", 0)); S["marks"].append(o.get("n_marks", 0))
    return S, wk
def ctrl_stats(v):
    fp, lg, wk, mis = [], [], {}, []
    for s in range(NS):
        o = R[v + "_ctrl"][s]; pe = o["pedal_est"][1500:]; m = pe >= 0; fp.append(m.mean())
        rr = runs(m); lg.append(int(rr.max()) if len(rr) else 0)
        for p_ in pe[m]: k_ = kind_of(int(p_), o, int(o["zpl"][0])); wk[k_] = wk.get(k_, 0) + 1
        mis.append(o.get("n_mis", 0))
    return fp, lg, wk, mis
def dead_stats(v):
    nt, fd = [], []
    for s in range(NS):
        o = R[v + "_dead"][s]; pe = o["pedal_est"]; z0 = int(o["zpl"][0])
        nt.append(None if pe[3990] != z0 else first(pe[4000:] != z0)); fd.append(o["food"][5000:].mean())
    return nt, fd
found = lambda x: [a for a in x if a is not None]
fill = lambda x: [a if a is not None else 4000 for a in x]
def med(x):
    y = found(x); return (f"{np.median(y):.0f}" if y else "—") + (f" ({len(y)}/{len(x)})" if len(y) < len(x) else "")
def mci(x, d=1, sc=100.0):
    x = np.array(x, float) * sc; se = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return f"{x.mean():.{d}f} ± {se:.{d}f}"
pct = lambda x: f"{100 * np.mean(x):.1f}%"
def wkfmt(d):
    n = sum(d.values()); return ", ".join(f"{k} {100 * c / n:.0f}%" for k, c in sorted(d.items(), key=lambda x: -x[1])) if n else "нет"

SS, CT, DS = {}, {}, {}
for v in V:
    SS[v] = stats_main(v)
    if v + "_ctrl" in R: CT[v] = ctrl_stats(v)
    if v + "_dead" in R: DS[v] = dead_stats(v)
L = [f"## {TITLE}: сиды {BASE}–{BASE + NS - 1}\n",
     f"T=8000, смена педали на 4000, {NS} прогонов на вариант. «Голодный» — прогон с едой < 0.7 за тик (до смены: тики 1500–4000; после: 5500–8000). "
     "Верное убеждение до — доля тиков 1500–4000, когда колония считает педалью настоящую; после — тики 5500–8000. Ложное — уверена в педали не там (без 500 тиков после смены). "
     "Контроль: сироп капает случайно с той же средней скоростью, педали нет; ложная педаль — доля тиков 1500–8000 с каким-либо убеждением; «самый длинный» — самый длинный непрерывный эпизод.\n",
     "| вариант | обнаружение, медиана | верное до / после | переобучение, медиана | еда/тик до / после | голодных до / после | σ/среднее | ложное убеждение | вылазок разведчиков |",
     "|---|---|---|---|---|---|---|---|---|"]
for v in V:
    S, _ = SS[v]
    L.append(f"| {NAMES[v]} | {med(S['disc'])} | {pct(S['bel'])} / {pct(S['bel2'])} | {med(S['rel'])} | {np.mean(S['food']):.2f} / {np.mean(S['food2']):.2f} | "
             f"{sum(S['starv1'])} / {sum(S['starv2'])} | {np.mean(S['cv']):.2f} | {pct(S['wrong'])} | {np.mean(S['mis']):.0f} |")
L += ["\n### Средние ± 95% ДИ\n", "| вариант | верное до, % | верное после, % | еда до | еда после | обнаружение (не нашли = 4000) |", "|---|---|---|---|---|---|"]
for v in V:
    S, _ = SS[v]
    L.append(f"| {NAMES[v]} | {mci(S['bel'])} | {mci(S['bel2'])} | {mci(S['food'], 2, 1)} | {mci(S['food2'], 2, 1)} | {mci(fill(S['disc']), 0, 1)} |")
if CT or DS:
    L += ["\n### Контроль и сломанная педаль\n", "| вариант | ложная педаль в контроле, среднее ± ДИ, % | медиана по прогонам, % | самый длинный эпизод, медиана / макс., тиков | прогонов с эпизодом > 500 тиков | где | вылазок в контроле | сломанная педаль: заметила за, медиана | еда после поломки |", "|---|---|---|---|---|---|---|---|---|"]
    for v in V:
        c = CT.get(v); d = DS.get(v)
        cs = f"{mci(c[0])} | {100 * np.median(c[0]):.1f} | {np.median(c[1]):.0f} / {max(c[1])} | {sum(x > 500 for x in c[1])} | {wkfmt(c[2])} | {np.mean(c[3]):.0f}" if c else "— | — | — | — | — | —"
        ds = f"{med(d[0])} | {np.mean(d[1]):.2f}" if d else "— | —"
        L.append(f"| {NAMES[v]} | {cs} | {ds} |")
L.append("\n### Где колония ошибочно держала педаль в основной батарее\n")
for v in V: L.append(f"- {NAMES[v]}: {wkfmt(SS[v][1])}")
pairs = [(a, b) for a in V for b in ("c2", "p60") if a != b and b in SS and (a == "h1" or (a == "c2" and b == "p60"))]
L.append("\n### Сравнения (перестановочный тест)\n")
for a, b in pairs:
    A, B_ = SS[a][0], SS[b][0]
    s_ = (f"- {NAMES[a]} против {NAMES[b]}: верное до {pct(A['bel'])} против {pct(B_['bel'])} (p={perm_p(A['bel'], B_['bel'], stat='mean', n=5000):.3g}); "
          f"после {pct(A['bel2'])} против {pct(B_['bel2'])} (p={perm_p(A['bel2'], B_['bel2'], stat='mean', n=5000):.3g}); "
          f"еда {np.mean(A['food']):.2f} против {np.mean(B_['food']):.2f} (p={perm_p(A['food'], B_['food'], stat='mean', n=5000):.3g}); "
          f"обнаружение {med(A['disc'])} против {med(B_['disc'])} (p={perm_p(fill(A['disc']), fill(B_['disc']), n=5000):.3g})")
    if a in CT and b in CT: s_ += f"; ложная педаль в контроле {pct(CT[a][0])} против {pct(CT[b][0])} (p={perm_p(CT[a][0], CT[b][0], stat='mean', n=5000):.3g})"
    L.append(s_)
L.append("\n### По сидам: верное до / после, еда до\n")
L.append("| сид | " + " | ".join(NAMES[v].replace("*", "") for v in V) + " |"); L.append("|" + "|".join(["---"] * (1 + len(V))) + "|")
for s in range(NS):
    L.append(f"| {BASE + s} | " + " | ".join(f"{100 * SS[v][0]['bel'][s]:.0f} / {100 * SS[v][0]['bel2'][s]:.0f} / {SS[v][0]['food'][s]:.2f}" for v in V) + " |")
open(OUT, "w").write("\n".join(L) + "\n"); print("\n".join(L[:12 + len(V)]))
