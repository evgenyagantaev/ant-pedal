"""Подбор 5C ТОЛЬКО на сидах настройки 1000–1015. python3 tune_5c.py '<dict-конфиг>' [...]
Печатает: обнаружение (медиана), верное до/после, еда до/после, ложная педаль в контроле, вахта/сборщики."""
import sys, re, numpy as np, time

def parse(a):
    d = {}
    for part in re.split(r",\s*(?=\w+\s*=)", a.strip()):
        if part.strip(): k, v = part.split("=", 1); d[k.strip()] = eval(v)
    return d
from multiprocessing import Pool
from sim_5c import PC, run
SEEDS = list(range(1000, 1016))
def first(m):
    i = np.flatnonzero(m); return int(i[0]) if len(i) else None
def job(a):
    kw, s, ctrl = a
    o = run(PC(**dict(kw, control=True, control_rate=ctrl)) if ctrl else PC(**kw), s)
    pe = o["pedal_est"]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1])
    if ctrl: return dict(fp=float((pe[1500:] >= 0).mean()))
    return dict(disc=first(pe[:4000] == z0), b1=float((pe[1500:4000] == z0).mean()), b2=float((pe[5500:] == z1).mean()), rel=first(pe[4000:] == z1),
                f1=float(o["food"][1500:4000].mean()), f2=float(o["food"][5500:].mean()), rate=float(o["syrup_prod"][1500:4000].mean()),
                A=float(o["n_A"][1500:4000].mean()), H=float(o["n_H"][1500:4000].mean()), P=float(o["n_P"][1500:4000].mean()),
                wr=float(((pe >= 0) & (pe != np.r_[np.full(4000, z0), np.full(4000, z1)]))[np.r_[1500:4000, 4500:8000]].mean()))
def evalc(kw, pool, ctrl=True):
    R = pool.map(job, [(kw, s, 0) for s in SEEDS])
    rate = float(np.mean([r["rate"] for r in R])); res = {}
    f4 = lambda x: [a if a is not None else 4000 for a in x]
    res["disc"] = np.median(f4([r["disc"] for r in R])); res["rel"] = np.median(f4([r["rel"] for r in R]))
    for k in ("b1", "b2", "f1", "f2", "A", "H", "P", "wr"): res[k] = np.mean([r[k] for r in R])
    if ctrl:
        C = pool.map(job, [(kw, s, rate) for s in SEEDS]); fp = [c["fp"] for c in C]
        res["fp"] = np.mean(fp); res["fp_long"] = int(sum(x > 0.4 for x in fp))
    return res
if __name__ == "__main__":
    with Pool(8) as pool:
        for a in sys.argv[1:]:
            t0 = time.time(); kw = parse(a); r = evalc(kw, pool)
            print(f"{a:60s} disc {r['disc']:.0f} rel {r['rel']:.0f} bel {100*r['b1']:.1f}/{100*r['b2']:.1f} wrong {100*r['wr']:.1f} food {r['f1']:.2f}/{r['f2']:.2f} A/H/P {r['A']:.0f}/{r['H']:.0f}/{r['P']:.0f} | ctrl {100*r['fp']:.1f}% long {r['fp_long']}  ({time.time()-t0:.0f}s)", flush=True)
