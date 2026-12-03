"""Диагностика цикла регулятора сборщиков (АРХ 4b без дизера и проб, чтобы видеть только внутреннюю динамику)"""
import numpy as np, pickle
from multiprocessing import Pool
from sim_machine import *
NS = 8
B = dict(adapt=2, dither_on=False, probes=False, t_rev=0, T=4000)
CASES = {"4b": dict(adapt=2, t_rev=0, T=4000), "B": B}
for v in (30, 40, 50, 60): CASES[f"fix{v}"] = dict(nh_fixed=v, **B)
for g in (0.25, 0.5, 2.0): CASES[f"gain{g}"] = dict(k_up=1.5 * g, k_h=0.3 * g, **B)
KEYS = ["frac_pedal", "food", "n_A", "n_H", "n_free", "n_h_target", "qema", "qn", "pedal_est", "ystar", "syrup_prod"]
def job(a):
    n, kw, s = a; o = run(PM(**kw), 1000 + s)
    return n, s, {k: o[k].astype(np.float32) for k in KEYS} | {"zpl": o["zpl"]}
def spec(x, lo=100, hi=300):
    x = np.asarray(x, float); x = x - x.mean(); n = len(x); w = np.hanning(n)
    F = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); fr = np.fft.rfftfreq(n); per = 1 / np.maximum(fr, 1e-9)
    m = (per >= lo) & (per <= hi); i = np.argmax(F[m]); return F[m][i], per[m][i]
if __name__ == "__main__":
    jobs = [(n, kw, s) for n, kw in CASES.items() for s in range(NS)]
    with Pool(8) as p: res = p.map(job, jobs, chunksize=1)
    R = {}
    for n, s, o in res: R.setdefault(n, {})[s] = o
    pickle.dump(R, open("diag_reg.pkl", "wb"))
    for n in CASES:
        am, pe, sd, nh, bnd, fo = [], [], [], [], [], []
        for s in range(NS):
            o = R[n][s]; sl = slice(1500, 4000); x = o["frac_pedal"][sl]
            a, p_ = spec(x); am.append(a); pe.append(p_); sd.append(np.convolve(x, np.ones(50) / 50, "valid").std())
            nh.append(o["n_h_target"][sl].std()); bnd.append(((o["n_h_target"][sl] < 1) | (o["n_h_target"][sl] > 84)).mean()); fo.append(o["food"][sl].mean())
        print(f"{n:9s} amp100-300 {np.mean(am):.4f} per {np.median(pe):.0f} sd50 {np.mean(sd):.3f} sd(n_h) {np.mean(nh):.1f} frac_at_bounds {np.mean(bnd):.3f} food {np.mean(fo):.2f}")
    # кросс-корреляции в B
    def xc(a, b, maxl=200):
        a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std(); n = len(a)
        return {l: float((a[max(0, -l):n - max(0, l)] * b[max(0, l):n - max(0, -l)]).mean()) for l in range(-maxl, maxl + 1)}  # corr(a[t], b[t+l])
    pairs = [("qema", "n_h_target"), ("n_h_target", "n_A"), ("n_A", "food"), ("food", "qema"), ("n_h_target", "qema"), ("n_free", "n_A"), ("n_h_target", "n_H")]
    print("кросс-корреляции в B (corr(a[t], b[t+lag]); лаг максимума |corr|, значение):")
    for a_, b_ in pairs:
        ls = []
        for s in range(NS):
            o = R["B"][s]; sl = slice(1500, 4000); c = xc(o[a_][sl].astype(float), o[b_][sl].astype(float))
            l = max(c, key=lambda k: abs(c[k])); ls.append((l, c[l]))
        print(f"  {a_} -> {b_}: лаги {[l for l,_ in ls]} corr {np.round(np.mean([c for _,c in ls]),2)}")
