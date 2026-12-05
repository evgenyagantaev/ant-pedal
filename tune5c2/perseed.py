import sys, numpy as np
from multiprocessing import Pool
from tune_5c import parse, job, SEEDS
if __name__ == "__main__":
    with Pool(8) as pool:
        for a in sys.argv[1:]:
            R = pool.map(job, [(parse(a), s, 0) for s in SEEDS])
            print(a); print("  f1 ", " ".join(f"{r['f1']:.2f}" for r in R)); print("  f2 ", " ".join(f"{r['f2']:.2f}" for r in R)); print("  b1 ", " ".join(f"{100*r['b1']:.0f}" for r in R))
