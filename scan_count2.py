import numpy as np, sys
from multiprocessing import Pool
import scan_count as S
from sim_walk import *
C4 = S.C4
C = {}
for nm, kw in (("4b", {}), ("4c", C4)):
    for tag, ex in (("nodith", dict(dither_on=False)), ("noint", dict(dither_on=False, probes=False)), ("nodith_jit250", dict(dither_on=False, duty_jit=250)), ("base", {})):
        C[f"{nm}|rule3|wait|{tag}"] = dict(vis_class="rule3", feeder_wait=True, **kw, **ex)
for q in (2.0, 6.0, 10.0, 15.0): C[f"4c|rule3|pass|q{q:g}"] = dict(vis_class="rule3", feeder_wait=False, q_ref=q, **C4)
for q in (6.0, 10.0, 15.0): C[f"4b|rule3|pass|q{q:g}"] = dict(vis_class="rule3", feeder_wait=False, q_ref=q)
S.C = C
if __name__ == "__main__":
    jobs = [(n, kw, s) for n, kw in C.items() for s in range(8)]
    with Pool(8) as p: res = p.map(S.job, jobs, chunksize=1)
    for n in C:
        r = [x[1] for x in res if x[0] == n]; g = lambda k: np.mean([x[k] for x in r])
        print(f"{n:34s} disc {np.median([x['disc'] for x in r]):5.0f} bel {g('bel'):.2f} food {g('food'):.2f} cv {g('cv'):.2f} peak {g('sp'):.3f} peak_food {g('spf'):.3f}", flush=True)
