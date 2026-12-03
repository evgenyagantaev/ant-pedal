"""Настройка АРХ 5B на сидах 1000–1015 (только настроечные!): python3 tune_5b.py "{'beta':2}" ... ; основная батарея (T=8000, реверсал на 4000) + контроль.
База 5B: B5 (общие параметры) + то, что передано в словаре. Пишет строку на конфигурацию и дописывает в tune_5b.log."""
import sys, os, numpy as np
from multiprocessing import Pool
from sim_walk import PW, run
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
B5 = dict(B, sensor="path", decision="prop", beta=2.0, p_max=0.8, tau_q=150.0)
NS = 16; BASE = int(os.environ.get("BASE", 1000))
def job(a):
    kw, s = a
    oc = run(PW(**dict(B5, **kw), T=8000, t_rev=4000, control=True, control_rate=2.2), BASE + s)
    o = run(PW(**dict(B5, **kw), T=8000, t_rev=4000), BASE + s)
    pe = o["pedal_est"]; z0, z1 = int(o["zpl"][0]), int(o["zpl"][1]); f = lambda m: int(np.flatnonzero(m)[0]) if m.any() else None
    truth = np.r_[np.full(4000, z0), np.full(len(pe) - 4000, z1)]; w = (pe >= 0) & (pe != truth); w[:1500] = False; w[4000:4500] = False
    return dict(fp=(oc["pedal_est"][1500:] >= 0).mean(), disc=f(pe[:4000] == z0), bel=(pe[1500:4000] == z0).mean(), rel=f(pe[4000:] == z1), bel2=(pe[5500:] == z1).mean(), food=o["food"][1500:4000].mean(), food2=o["food"][5500:].mean(), wrong=w.sum() / 6000)
if __name__ == "__main__":
    cfgs = [eval(a) for a in sys.argv[1:]]
    with Pool(8) as pl:
        for kw in cfgs:
            r = pl.map(job, [(kw, s) for s in range(NS)])
            md = lambda k: (np.median([x[k] if x[k] is not None else 9999 for x in r]))
            line = f"{kw} disc med {md('disc'):.0f} found {sum(x['disc'] is not None for x in r)} bel {np.mean([x['bel'] for x in r]):.2f} rel med {md('rel'):.0f} found {sum(x['rel'] is not None for x in r)} bel2 {np.mean([x['bel2'] for x in r]):.2f} food {np.mean([x['food'] for x in r]):.2f}/{np.mean([x['food2'] for x in r]):.2f} wrong {np.mean([x['wrong'] for x in r]):.2f} ctrlfalse {np.mean([x['fp'] for x in r])*100:.1f}% (med {np.median([x['fp'] for x in r])*100:.1f}, long {sum(x['fp']>0.4 for x in r)})"
            print(line, flush=True); open("tune_5b.log", "a").write(line + "\n")
