"""Подбор ступени 1 (зал разведки) ТОЛЬКО на сидах 1000–1015: основная батарея (смена педали на 4000) + контроль.
python3 tune_ladder1.py '<kw1>' '<kw2>' ...   (kw — python-словарь без скобок, напр. "k_hall=3,tau_h=20")"""
import sys, numpy as np
from multiprocessing import Pool
import sim_walk as S
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0, sensor="path", decision="contrast")
def j(a):
    kw, s = a; o = S.run(S.PW(**B, **kw), s); z0, z1 = o["zpl"][0], o["zpl"][1]; pe = o["pedal_est"]
    if kw.get("control"): return ((pe[1500:] >= 0).mean(), 0, o["food"][1500:].mean(), 0, 0)
    return ((pe[1500:4000] == z0).mean(), (pe[5500:] == z1).mean(), o["food"][1500:].mean(), o["syrup_prod"][1500:4000].mean(), o["food"][1500:4000].mean())
if __name__ == "__main__":
    seeds = range(1000, 1016)
    args = sys.argv[1:]
    if args and args[0] == "--random":
        rg = np.random.default_rng(int(sys.argv[3])); args = []
        for _ in range(int(args_n := sys.argv[2])):
            a = int(rg.choice([2, 3, 5, 8])); b = a + int(rg.choice([8, 12, 20, 30]))
            args.append("hall=True,lf_a=%d,lf_b=%d,tau_h=%g,k_hall=%d,tau_c=%g,k0=%g,a_min=%g,lift_floor=%g,beta=%g,h_min=%g" % (
                a, b, rg.choice([5, 10, 20, 50, 100]), rg.choice([2, 3, 4, 6]), rg.choice([400, 800, 1500]), rg.choice([10, 20, 50, 100]),
                rg.choice([10, 20, 40]), rg.choice([0.03, 0.05, 0.08, 0.12]), rg.choice([2, 4, 8]), rg.choice([0.2, 0.5, 1.0])))
    with Pool(8) as P:
        for arg in args:
            kw = eval("dict(%s)" % arg)
            r = np.array(P.map(j, [(kw, s) for s in seeds]))
            c = np.array(P.map(j, [(dict(kw, control=True, control_rate=float(r[:, 3].mean())), s) for s in seeds]))
            print("%-70s bel %.3f bel2 %.3f food %.2f starv %d | ctrl_fp %.3f" % (arg, r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), int((r[:, 4] < 0.7).sum()), c[:, 0].mean()), flush=True)
# случайный поиск: python3 tune_ladder1.py --random 60 1   (печатает строки в том же формате)
