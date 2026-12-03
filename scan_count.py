import numpy as np, sys
from multiprocessing import Pool
from sim_walk import *
C4 = dict(reg_ff=True, garr_res=-1.0, ki=0.1)
def spec(x, a=1500, b=4000):
    y = x[a:b] - x[a:b].mean(); F = np.abs(np.fft.rfft(y * np.hanning(len(y)))) * 4 / len(y); fr = np.fft.rfftfreq(len(y))
    m = (fr >= 1 / 300) & (fr <= 1 / 100); return F[m].max()
base = dict(adapt=2, t_rev=0, T=4000)
C = {}
for rule in ("noncarrier", "rule3"):
    for jit in (50, 250):
        for nm, kw in (("4b", {}), ("4c", C4)):
            for wait in (True, False):
                C[f"{nm}|{rule}|jit{jit}|{'wait' if wait else 'pass'}"] = dict(vis_class=rule, duty_jit=jit, feeder_wait=wait, **({"q_ref": 10.0} if (nm == "4b" and not wait) else {}), **kw)
if len(sys.argv) > 1: C = {k: v for k, v in C.items() if any(f in k for f in sys.argv[1].split(","))}
NS = 8
def job(a):
    n, kw, s = a; o = run(PW(**{**base, **kw}), 1000 + s); z = o["zpl"][0]; pe = o["pedal_est"]
    fd = np.argmax(pe == z) if (pe == z).any() else -1
    m = o["frac_pedal"][1500:]; 
    return n, dict(disc=fd, bel=(pe[1500:] == z).mean(), food=o["food"][1500:].mean(), cv=m.std() / m.mean(), sp=spec(o["frac_pedal"]), spf=spec(o["food"]))
if __name__ == "__main__":
    jobs = [(n, kw, s) for n, kw in C.items() for s in range(NS)]
    with Pool(8) as p: res = p.map(job, jobs, chunksize=1)
    for n in C:
        r = [x[1] for x in res if x[0] == n]; g = lambda k: np.mean([x[k] for x in r])
        print(f"{n:34s} disc {np.median([x['disc'] for x in r]):5.0f} bel {g('bel'):.2f} food {g('food'):.2f} cv {g('cv'):.2f} peak {g('sp'):.3f} peak_food {g('spf'):.3f}", flush=True)
