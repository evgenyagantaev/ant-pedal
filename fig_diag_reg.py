import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = pickle.load(open("diag_reg.pkl", "rb")); NS = 8; sl = slice(1500, 4000)
def xc(a, b, maxl=150):
    a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std(); n = len(a); ls = np.arange(-maxl, maxl + 1)
    return ls, np.array([(a[max(0, -l):n - max(0, l)] * b[max(0, l):n - max(0, -l)]).mean() for l in ls])
def spec(x, lo=100, hi=300):
    x = np.asarray(x, float); x = x - x.mean(); n = len(x); w = np.hanning(n)
    F = np.abs(np.fft.rfft(x * w)) * 2 / w.sum(); per = 1 / np.maximum(np.fft.rfftfreq(n), 1e-9); m = (per >= lo) & (per <= hi); return F[m].max()
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
o = R["B"][0]; t = np.arange(1500, 2600); a = ax[0, 0]
a.plot(t, o["n_h_target"][t], color="tab:blue", label="сборщиков (задание n_h)"); a.plot(t, o["n_A"][t], color="tab:green", label="вахта на педали")
a.plot(t, 10 * o["qema"][t], color="tab:red", label="очередь у кормушки ×10"); a.plot(t, 20 * o["food"][t].reshape(-1)[:len(t)] * 0 + np.convolve(o["food"], np.ones(30) / 30, "same")[t] * 20, color="tab:orange", label="приход еды ×20 (сглаж.)")
a.set_xlabel("такт"); a.legend(fontsize=8); a.set_title("(а) без дизера и проб: циклы регулятора, период ≈180 тиков", fontsize=10)
a = ax[0, 1]
for p_, c_, l_ in [(("qema", "n_h_target"), "tab:red", "очередь → n_h (n_h опережает очередь на ≈38)"), (("n_h_target", "n_A"), "tab:green", "n_h → вахта"), (("n_A", "food"), "tab:orange", "вахта → еда"), (("food", "qema"), "tab:purple", "еда → очередь")]:
    cs = []
    for s in range(NS):
        ls, c = xc(R["B"][s][p_[0]][sl].astype(float), R["B"][s][p_[1]][sl].astype(float)); cs.append(c)
    a.plot(ls, np.mean(cs, 0), color=c_, label=l_)
a.axvline(0, color="gray", lw=0.5); a.axhline(0, color="gray", lw=0.5); a.set_xlabel("сдвиг, тиков (corr(a[t], b[t+сдвиг]))"); a.legend(fontsize=7); a.set_title("(б) кросс-корреляции в петле (среднее по 8 прогонам)", fontsize=10)
a = ax[1, 0]
for k, c_, l_ in [("B", "tab:blue", "штатное усиление"), ("gain0.25", "tab:green", "усиление ×0.25"), ("fix50", "tab:gray", "n_h заморожен (разомкнуто)")]:
    o = R[k][0]; a.plot(o["n_h_target"][sl], o["qema"][sl], color=c_, lw=0.7, label=l_, alpha=0.9)
a.set_xlabel("число сборщиков n_h"); a.set_ylabel("очередь у кормушки (сглаж.)"); a.legend(fontsize=8); a.set_title("(в) фазовый портрет: предельный цикл при штатном усилении, точка при малом", fontsize=10)
a = ax[1, 1]; names = ["gain0.25", "gain0.5", "B", "gain2.0", "fix40", "fix50", "fix60"]; labs = ["×0.25", "×0.5", "×1\n(штатно)", "×2", "n_h=40\nзамороз.", "n_h=50", "n_h=60"]
vals = [[spec(R[n][s]["frac_pedal"][sl]) for s in range(NS)] for n in names]
a.bar(range(len(names)), [np.mean(v) for v in vals], yerr=[np.std(v) / np.sqrt(NS) for v in vals], color=["tab:green"] * 2 + ["tab:blue", "tab:red"] + ["tab:gray"] * 3, capsize=3)
a.set_xticks(range(len(names))); a.set_xticklabels(labs, fontsize=8); a.set_ylabel("амплитуда пика, период 100–300"); a.set_title("(г) амплитуда колебаний: растёт с усилением и исчезает при разомкнутом контуре", fontsize=10)
plt.suptitle("Диагностика: колебания на педали из-за регулятора сборщиков (4b без дизера и проб)", fontsize=12); plt.tight_layout(); plt.savefig("fig0_diag_reg.png", dpi=110)
for n in ("fix30", "fix40", "fix50", "fix60"): print(n, "mean queue", np.mean([R[n][s]["qema"][sl].mean() for s in range(NS)]).round(2), "mean n_A", np.mean([R[n][s]["n_A"][sl].mean() for s in range(NS)]).round(1), "food", np.mean([R[n][s]["food"][sl].mean() for s in range(NS)]).round(2))
