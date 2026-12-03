"""4c против статического раздела (вахта 30 + сборщики 63 заморожены) в разных условиях"""
import numpy as np
from multiprocessing import Pool
from sim_machine import *
b = dict(adapt=2, t_rev=0, T=4000, Lm=12)
V = {"4c": dict(garr_res=0.30, reg_ff=True, ki=0.1), "auto": dict(garr_res=-1.0, reg_ff=True, ki=0.1)}
Cn = {"near": {}, "far(15)": dict(zone_dist=15), "lag60": dict(delay=60), "c_syrup 0.05": dict(c_syrup=0.05), "c_syrup 0.2": dict(c_syrup=0.2)}
NS = 8
def job(a):
    v, c, s = a; o = run(PM(**{**b, **V[v], **Cn[c]}), 1000 + s); z = o["zpl"][0]; fp = o["frac_pedal"]; m50 = np.convolve(fp, np.ones(50) / 50, "valid")
    ok = o["pedal_est"][1500:] == z
    return v, c, dict(food=o["food"][1500:].mean(), supply=o["syrup_prod"][1500:].mean(), cv=m50[1500:].std() / m50[1500:].mean(), bel=ok.mean(), nh=o["n_h_target"][1500:].mean(), q=o["qema"][1500:].mean(), nA=o["n_A"][1500:].mean())
if __name__ == "__main__":
    jobs = [(v, c, s) for v in V for c in Cn for s in range(NS)]
    with Pool(8) as p: res = p.map(job, jobs, chunksize=1)
    print("условие       вариант   еды/тик  из сиропа(произв.)  σ/ср   убежд.  n_h   очередь  вахта")
    for c in Cn:
        for v in V:
            r = [x[2] for x in res if x[0] == v and x[1] == c]; g = lambda k: np.mean([x[k] for x in r])
            print(f"{c:13s} {v:8s} {g('food'):.2f}   {g('supply'):.2f}   {g('cv'):.3f}  {g('bel'):.2f}  {g('nh'):.0f}  {g('q'):.1f}  {g('nA'):.0f}", flush=True)
