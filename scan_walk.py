import numpy as np, sys
from multiprocessing import Pool
from sim_walk import *
b = dict(adapt=2, t_rev=0, T=4000)
C4 = dict(reg_ff=True, garr_res=-1.0, ki=0.1)
C = {"4b": {}, "4c": C4, "4b_trace": dict(sensor="trace"), "4c_trace": dict(sensor="trace", **C4),
     "4b_nowait": dict(feeder_wait=False), "4b_nowait_q1": dict(feeder_wait=False, q_ref=1.0), "4b_nowait_q2": dict(feeder_wait=False, q_ref=2.0),
     "4c_nowait": dict(feeder_wait=False, **C4), "4c_nowait_q1": dict(feeder_wait=False, q_ref=1.0, **C4),
     "4b_nowait_q6": dict(feeder_wait=False, q_ref=6.0), "4b_nowait_q10": dict(feeder_wait=False, q_ref=10.0), "4b_nowait_wp6": dict(feeder_wait=False, wait_pass=6), "4b_nocarry": dict(vis_class="nocarry"), "4b_nocarry_ctrl": dict(vis_class="nocarry", control=True, control_rate=2.2), "4b_all": dict(vis_class="all"), "4b_noint": dict(probes=False, dither_on=False), "4b_all_noint": dict(vis_class="all", probes=False, dither_on=False),
     "4b_ctrl": dict(control=True, control_rate=2.2), "4b_all_ctrl": dict(vis_class="all", control=True, control_rate=2.2), "4b_noint_ctrl": dict(probes=False, dither_on=False, control=True, control_rate=2.2)}
if len(sys.argv) > 1: C = {k: v for k, v in C.items() if k in sys.argv[1].split(",")}
NS = 8
def job(a):
    n, kw, s = a; o = run(PW(**{**b, **kw}), 1000 + s); z = o["zpl"][0]; pe = o["pedal_est"]
    fd = np.argmax(pe == z) if (pe == z).any() else -1
    wrong = pe[1500:][(pe[1500:] >= 0) & (pe[1500:] != z)]
    m50 = np.convolve(o["frac_pedal"], np.ones(50) / 50, "valid")[1500:]
    return n, dict(disc=fd, bel=(pe[1500:] == z).mean(), wrong=len(wrong) / 2500, wrong_pl=list(np.unique(wrong)), food=o["food"][1500:].mean(), fp=o["frac_pedal"][1500:].mean(), cv=m50.std() / max(m50.mean(), 1e-9), nc=o["n_cand"][1500:].mean())
if __name__ == "__main__":
    jobs = [(n, kw, s) for n, kw in C.items() for s in range(NS)]
    with Pool(8) as p: res = p.map(job, jobs, chunksize=1)
    for n in C:
        r = [x[1] for x in res if x[0] == n]; g = lambda k: np.mean([x[k] for x in r])
        wp = sorted(set(sum([x["wrong_pl"] for x in r], [])))
        print(f"{n:15s} disc {np.median([x['disc'] for x in r]):5.0f} found {sum(x['disc']>=0 for x in r)}/8 belief {g('bel'):.2f} wrong {g('wrong'):.3f} {wp} food {g('food'):.2f} frac {g('fp'):.3f} cv {g('cv'):.2f} ncand {g('nc'):.0f}", flush=True)
