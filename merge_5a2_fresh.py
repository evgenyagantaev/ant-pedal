"""Склеить два чанка 16 сидов (базы 3000 и 3016) в один набор на 32 сида.
python3 merge_5a2_fresh.py results_5a2_fresh_a.pkl results_5a2_fresh_b.pkl results_5a2_fresh.pkl
"""
import pickle, sys
A = pickle.load(open(sys.argv[1], "rb"))
B = pickle.load(open(sys.argv[2], "rb"))
assert A["NS"] == B["NS"]
assert A["base"] + A["NS"] == B["base"], (A["base"], A["NS"], B["base"])
NS = A["NS"] + B["NS"]
R = {}
keys = set(A["R"]) | set(B["R"])
for k in keys:
    R[k] = {}
    if k in A["R"]:
        for s, o in A["R"][k].items():
            R[k][s] = o
    if k in B["R"]:
        for s, o in B["R"][k].items():
            R[k][s + A["NS"]] = o
# rates: среднее по всем 32 сидам из уже посчитанных рядов, если main есть
rates = {}
for v in set(A.get("rates", {})) | set(B.get("rates", {})):
    if v in R:
        rates[v] = float(sum(R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)) / NS)
out = dict(R=R, rates=rates, NS=NS, base=A["base"])
pickle.dump(out, open(sys.argv[3], "wb"))
print("merged", sys.argv[3], "NS", NS, "base", A["base"], "keys", sorted(R))
