import sys, numpy as np, json
from multiprocessing import Pool
from sim_machine import *
b = dict(adapt=2, t_rev=0, T=4000)
C = {"4b": {}}
for g in (0.5, 0.35, 0.25): C[f"gain{g}"] = dict(k_up=1.5*g, k_h=0.3*g)
C["qtau60"] = dict(q_tau=60.0); C["qtau60_g.5"] = dict(q_tau=60.0, k_up=0.75, k_h=0.15); C["db1_g.5"] = dict(deadband=1.0, k_up=0.75, k_h=0.15)
for a in (0.30, 0.35, 0.40): C[f"res{a}"] = dict(garr_res=a)
C["res.35_first"] = dict(garr_res=0.35, garr_first=True)
for a in (0.30, 0.35, 0.40):
    for ki in (0.05, 0.15): C[f"ff_res{a}_ki{ki}"] = dict(reg_ff=True, garr_res=a, ki=ki)
C["ff_nores_ki.1"] = dict(reg_ff=True, ki=0.1)
C["ff_res.35_g1.2"] = dict(reg_ff=True, garr_res=0.35, ki=0.1, ff_gain=1.2)
NS = 8
def spec(x, lo=100, hi=300):
    x = np.asarray(x, float); x = x - x.mean(); n = len(x); w = np.hanning(n)
    F = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); per = 1 / np.maximum(np.fft.rfftfreq(n), 1e-9); m = (per >= lo) & (per <= hi); return F[m].max()
def job(a):
    n, kw, s = a; o = run(PM(**{**b, **kw}), 1000 + s); z = o["zpl"][0]
    fp = o["frac_pedal"]; ok = o["pedal_est"][1500:] == z
    m50 = np.convolve(fp, np.ones(50) / 50, "valid")
    return n, dict(amp=spec(fp[1500:]), sd=m50[1500:].std() / m50[1500:].mean(), fp=fp[1500:].mean(), food=o["food"][1500:].mean(), bel=ok.mean(), nh_sd=o["n_h_target"][1500:].std(), nh=o["n_h_target"][1500:].mean(), nA=o["n_A"][1500:].mean())
if __name__ == "__main__":
    jobs = [(n, kw, s) for n, kw in C.items() for s in range(NS)]
    with Pool(8) as p: res = p.map(job, jobs, chunksize=1)
    print(f"{'cfg':20s} amp100-300  sd/mean  frac  food  belief  nh(sd)  nA")
    for n in C:
        r = [x[1] for x in res if x[0] == n]; g = lambda k: np.mean([x[k] for x in r])
        print(f"{n:20s} {g('amp'):.4f}  {g('sd'):.3f}  {g('fp'):.3f}  {g('food'):.2f}  {g('bel'):.2f}  {g('nh'):.0f}({g('nh_sd'):.1f})  {g('nA'):.0f}", flush=True)
