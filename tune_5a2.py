"""Быстрая настройка АРХ 5A.2 на сидах 1000+: python3 tune_5a2.py "{'beta':0.3}" "{'k0':100}" ... (основная батарея, T=8000, реверсал на 4000)"""
import sys, os, numpy as np
from multiprocessing import Pool
from sim_walk import PW, run
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
NS = 16; BASE = int(os.environ.get("BASE", 1000))
def job(a):
    kw, s = a
    import os
    if os.environ.get("CTRL"):
        o = run(PW(**B, sensor="path", K=60, decision="contrast", T=8000, t_rev=4000, control=True, control_rate=2.2, **kw), BASE + s)
        return dict(fp=(o["pedal_est"][1500:] >= 0).mean())
    o = run(PW(**B, sensor="path", K=60, decision="contrast", T=8000, t_rev=4000, **kw), BASE + s)
    pe = o["pedal_est"]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1]); f = lambda m: int(np.flatnonzero(m)[0]) if m.any() else None
    truth = np.r_[np.full(4000, z0), np.full(len(pe) - 4000, z1)]; w = (pe >= 0) & (pe != truth); w[:1500] = False; w[4000:4500] = False
    return dict(disc=f(pe[:4000] == z0), bel=(pe[1500:4000] == z0).mean(), rel=f(pe[4000:] == z1), bel2=(pe[5500:] == z1).mean(), food=o["food"][1500:4000].mean(), food2=o["food"][5500:].mean(), wrong=w.sum() / 6000)
if __name__ == "__main__":
    cfgs = [eval(a) for a in sys.argv[1:]]
    with Pool(8) as pl:
        for kw in cfgs:
            r = pl.map(job, [(kw, s) for s in range(NS)])
            if os.environ.get("CTRL"): print(kw, "ctrl false %.3f" % np.mean([x["fp"] for x in r]), flush=True); continue
            md = lambda k: (np.median([x[k] if x[k] is not None else 9999 for x in r]))
            print(kw, "disc med", md("disc"), "found", sum(x["disc"] is not None for x in r), "bel %.2f" % np.mean([x["bel"] for x in r]), "rel med", md("rel"), "found", sum(x["rel"] is not None for x in r), "bel2 %.2f" % np.mean([x["bel2"] for x in r]), "food %.2f/%.2f" % (np.mean([x["food"] for x in r]), np.mean([x["food2"] for x in r])), "wrong %.2f" % np.mean([x["wrong"] for x in r]), flush=True)
