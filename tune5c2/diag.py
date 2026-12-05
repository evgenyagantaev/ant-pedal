import sys, numpy as np, sim_5c
kw = eval(sys.argv[2]) if len(sys.argv) > 2 else {}
s = int(sys.argv[1]); o = sim_5c.run(sim_5c.PC(**kw), s)
z0, z1 = int(o["zpl"][0]), int(o["zpl"][1]); print("seed", s, "pedal", z0, "->", z1, "nest", o["nest_pl"], "feeder spot", z1)
print("mis", o["n_mis"], "hmis", o.get("n_hmis"), "solo", o.get("n_solo"), "quor", o["n_quor"], "valid", o["n_valid"], "fail", o["n_fail"], "drop", o["n_drop"], "tand", o["n_tand"])
for t in range(0, 8000, 400):
    sl = slice(t, t + 400)
    pe = o["pedal_est"][sl]; vals, cnt = np.unique(pe, return_counts=True)
    print(f"{t:5d} food {o['food'][sl].mean():.2f} G {o['G'][sl].mean():5.1f} A {o['n_A'][sl].mean():4.1f} H {o['n_H'][sl].mean():4.1f} P {o['n_P'][sl].mean():4.1f} free {o['n_free'][sl].mean():4.1f} onped {100*o['frac_pedal'][sl].mean():4.1f}% est {dict(zip(vals.tolist(), cnt.tolist()))} hall {np.bincount(o['hall_est'][sl].astype(int)+1).argmax()-1}")
