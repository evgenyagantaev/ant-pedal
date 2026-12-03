"""АРХ 5A.1: коррелятор без камеры, только отчёты муравьёв о пути.
python3 run_5a1.py <набор: tune|tune2|final|abl> <база_сидов> <файл.pkl> [батареи через запятую: main,ctrl,dead,move,far]
База везде: 4c без проб и дизера (как в HTML). Камера = эталон; path = 5A.1."""
import sys, time, pickle, numpy as np
import run_walk as W
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)   # = конфигурация HTML (сборщики не ждут, без проб и дизера)
BW = dict(B, feeder_wait=True, q_ref=4.0)    # вторично: сборщики ждут у кормушки (прежний мир)
def P(**kw): return dict(B, sensor="path", **kw)
def PW_(**kw): return dict(BW, sensor="path", **kw)
SETS = {
 "tune": {"cam": dict(B), "legacy": dict(B, sensor="trace"),
          "p_none": P(path_norm="none"), "p_share": P(path_norm="share"), "p_cov": P(path_norm="cov"),
          "p_cov_c6": P(cov_min=0.6), "p_cov_c9": P(cov_min=0.9),
          "p_cov_H100": P(path_mem=100), "p_cov_H400": P(path_mem=400),
          "p_cov_K180": P(K=180), "p_cov_K80": P(K=80), "p_cov_clk10": P(clk_sigma=0.10), "p_cov_clk25": P(clk_sigma=0.25),
          "p_share_H400": P(path_norm="share", path_mem=400), "p_none_H400": P(path_norm="none", path_mem=400)},
  "tune2": {"cam": dict(B), "cam_K80": dict(B, K=80), "cam_K60": dict(B, K=60), "cam_K100": dict(B, K=100),
          "p_K100": P(K=100), "p_K80": P(K=80), "p_K60": P(K=60), "p_K80_H400": P(K=80, path_mem=400), "p_K80_c6": P(K=80, cov_min=0.6),
          "p_K80_none": P(K=80, path_norm="none"), "p_K80_share": P(K=80, path_norm="share"),
          "p_K80_clk03": P(K=80, clk_sigma=0.03), "p_K80_clk05": P(K=80, clk_sigma=0.05), "p_K80_clk10": P(K=80, clk_sigma=0.10),
          "p_b20_K40_clk10": P(bin=20, K=40, Lm=4, hp=7, clk_sigma=0.10), "p_b20_K40": P(bin=20, K=40, Lm=4, hp=7)},
  "final": {"cam": dict(B), "cam_K60": dict(B, K=60), "p120": P(), "p60": P(K=60), "p60_none": P(K=60, path_norm="none"), "p60_share": P(K=60, path_norm="share"),
          "p60_H50": P(K=60, path_mem=50), "p60_H100": P(K=60, path_mem=100), "p60_H400": P(K=60, path_mem=400),
          "p60_c6": P(K=60, cov_min=0.6), "p60_c9": P(K=60, cov_min=0.9),
          "p60_clk03": P(K=60, clk_sigma=0.03), "p60_clk05": P(K=60, clk_sigma=0.05), "p60_clk10": P(K=60, clk_sigma=0.10),
          "camw": dict(BW), "camw_K60": dict(BW, K=60), "pw60": PW_(K=60)},
}
if __name__ == "__main__":
    name, base, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    bats = sys.argv[4].split(",") if len(sys.argv) > 4 else ["main", "ctrl", "dead", "move", "far"]
    VAR = SETS[name]; W.BASE = base; NS = W.NS; R = {}; rates = {}; t0 = time.time()
    def save(): pickle.dump(dict(R=R, rates=rates, NS=NS, base=base), open(out, "wb"))
    W.batch([(v, kw, s) for v, kw in VAR.items() for s in range(NS)], R)
    for v in VAR: rates[v] = float(np.mean([R[v][s]["syrup_prod"][1500:4000].mean() for s in range(NS)]))
    save(); print("main", round(time.time() - t0), flush=True)
    if "ctrl" in bats: W.batch([(f"{v}_ctrl", dict(control=True, control_rate=rates[v], **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("ctrl", round(time.time() - t0), flush=True)
    if "dead" in bats: W.batch([(f"{v}_dead", dict(t_rev=0, dead_t=4000, dead_mode=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("dead", round(time.time() - t0), flush=True)
    if "move" in bats: W.batch([(f"{v}_move", dict(t_rev=0, dead_t=4000, dead_mode=2, decoys=1, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("move", round(time.time() - t0), flush=True)
    if "far" in bats: W.batch([(f"{v}_far", dict(zone_dist=15, **kw), s) for v, kw in VAR.items() for s in range(NS)], R); save(); print("done", round(time.time() - t0), flush=True)
