import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def welch(x, y):
    t = (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    rng = np.random.default_rng(0); z = np.concatenate([x, y]); cnt = 0
    for _ in range(20000):
        rng.shuffle(z); a, b = z[:len(x)], z[len(x):]
        tt = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        cnt += abs(tt) >= abs(t)
    return t, (cnt + 1) / 20001
d = pickle.load(open("results.pkl", "rb")); R = d["R"]; Pp = d["P"]
T, tr = Pp.T, Pp.t_rev
names = {"ARCH0": "АРХ 0: только феромон еды", "ARCH1": "АРХ 1: + общая сытость, без следа",
         "ARCH2": "АРХ 2: + след на A, без награды", "ARCH3": "АРХ 3: след × награда (3 фактора)",
         "ARCH3_ctrl": "Контроль: АРХ 3, сироп случайный", "ARCH0_ctrl": "Контроль: АРХ 0, сироп случайный", "ARCH1_ctrl": "Контроль: АРХ 1, сироп случайный", "ARCH2_ctrl": "Контроль: АРХ 2, сироп случайный"}
cols = {"ARCH0": "tab:gray", "ARCH1": "tab:blue", "ARCH2": "tab:orange", "ARCH3": "tab:red", "ARCH3_ctrl": "k", "ARCH0_ctrl": "tab:brown", "ARCH1_ctrl": "tab:cyan", "ARCH2_ctrl": "gold"}
def arr(n, k): return np.array([o[k] for o in R[n]])
def sm(x, w=100):
    k = np.ones(w) / w
    return np.array([np.convolve(r, k, mode="valid") for r in x])
tt = np.arange(T)[99:]
def ts(ax, key, order, w=100, scale=1.0):
    for n in order:
        y = sm(arr(n, key), w) * scale; m = y.mean(0); s = y.std(0)
        ax.plot(tt, m, color=cols[n], label=names[n], lw=1.8, ls="--" if "ctrl" in n else "-")
        ax.fill_between(tt, np.maximum(m - s, 0), m + s, color=cols[n], alpha=0.12)
    ax.axvline(tr, color="g", ls=":"); ax.text(tr + 50, ax.get_ylim()[1] * 0.97, "реверсал: A и B меняются ролями", color="g", va="top", fontsize=8)
    ax.set_xlabel("время, тики"); ax.grid(alpha=.3)
order = ["ARCH0", "ARCH1", "ARCH2", "ARCH3", "ARCH3_ctrl"]
fig, ax = plt.subplots(figsize=(11, 5))
ts(ax, "frac_pedal", order); ax.set_ylabel("доля муравьёв на педали (в зоне A)")
ax.set_title("Доля дежурных на педали (среднее ± σ по 16 прогонам, скользящее окно 100 тиков)")
ax.legend(fontsize=8, loc="upper left"); fig.tight_layout(); fig.savefig("fig1_fraction_on_A.png", dpi=140)
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
ts(axs[0], "food", order); axs[0].set_ylabel("еды доставлено в гнездо за тик (скорость сбора сиропа)")
axs[0].set_title("Собранный сироп"); axs[0].legend(fontsize=7, loc="lower left")
ts(axs[1], "S", order, w=1) if False else ts(axs[1], "S", order, w=100); axs[1].set_ylabel("сытость колонии S, усл. ед.")
axs[1].set_title("Сытость колонии")
fig.tight_layout(); fig.savefig("fig2_syrup_satiety.png", dpi=140)
# fig3: тепловые карты ARCH3 seed 0
snaps = R["ARCH3"][0]["snap"]; ks = sorted(snaps)
fig, axs = plt.subplots(2, 4, figsize=(17, 8))
for i, t in enumerate(ks):
    sn = snaps[t]; pedal = sn["pedal"]
    pan = [(sn["dens"], "Плотность муравьёв (последний тик)", "viridis"),
           (sn["Tfood"], "Феромон еды (от носильщиков)", "magma"),
           (sn["Tz"][0], "Обученный след: левая зона", "coolwarm"),
           (sn["Tz"][1], "Обученный след: правая зона", "coolwarm")]
    for j, (M, ttl, cm) in enumerate(pan):
        a = axs[i, j]
        if cm == "coolwarm":
            v = max(np.abs(M).max(), 1e-6); im = a.imshow(M, cmap=cm, vmin=-v, vmax=v)
        else: im = a.imshow(M, cmap=cm)
        plt.colorbar(im, ax=a, fraction=0.046)
        L = M.shape[0]; a.plot(L // 2, L // 2, "w^", ms=8, mec="k")
        for k, (lab) in enumerate(("лев.", "прав.")):
            c = L // 2 + (-Pp.zone_dist if k == 0 else Pp.zone_dist)
            a.add_patch(plt.Rectangle((c - 2.5, L // 2 - 2.5), 5, 5, fill=False, ec="cyan" if k == pedal else "lime", lw=1.5))
        a.set_title(f"t={t+1}: {ttl}", fontsize=8); a.set_xticks([]); a.set_yticks([])
    axs[i, 0].set_ylabel("до реверсала" if i == 0 else "после реверсала")
fig.suptitle("АРХ 3, прогон 0. ▲ — гнездо; голубая рамка — зона-педаль, зелёная — зона-кормушка", fontsize=11)
fig.tight_layout(); fig.savefig("fig3_heatmaps_arch3.png", dpi=130)
# fig4: столбики стационара
wins = {"до реверсала (t=1500–4000)": slice(1500, 4000), "после реверсала (t=5500–8000)": slice(5500, 8000)}
fig, axs = plt.subplots(1, 2, figsize=(13, 5)); w = 0.38
for i, (wn, sl) in enumerate(wins.items()):
    for j, key in enumerate(["frac_pedal", "food"]):
        pass
for j, (key, lab) in enumerate([("frac_pedal", "доля на педали"), ("food", "еды в гнездо за тик")]):
    for i, (wn, sl) in enumerate(wins.items()):
        m = [arr(n, key)[:, sl].mean(1).mean() for n in order]; s = [arr(n, key)[:, sl].mean(1).std() for n in order]
        axs[j].bar(np.arange(len(order)) + (i - .5) * w, m, w, yerr=s, capsize=3, label=wn, alpha=.5 + .4 * i)
    axs[j].set_xticks(range(len(order))); axs[j].set_xticklabels(["АРХ0", "АРХ1", "АРХ2", "АРХ3", "Контроль\n(АРХ3)"])
    axs[j].set_ylabel(lab + " (среднее ± σ по прогонам)"); axs[j].legend(fontsize=8); axs[j].grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig("fig4_steady_state_bars.png", dpi=140)
# таблица
lines = []
def ms(x): return f"{np.mean(x):.3f} ± {np.std(x):.3f}"
for wn, sl in wins.items():
    lines.append(f"\n### {wn}\n")
    lines.append("| Вариант | доля на педали | доля на кормушке | сироп выдан/тик | еды собрано/тик | S |")
    lines.append("|---|---|---|---|---|---|")
    for n in ["ARCH0", "ARCH0_ctrl", "ARCH1", "ARCH1_ctrl", "ARCH2", "ARCH2_ctrl", "ARCH3", "ARCH3_ctrl"]:
        f = lambda k: arr(n, k)[:, sl].mean(1)
        lines.append(f"| {names[n]} | {ms(f('frac_pedal'))} | {ms(f('frac_feeder'))} | {ms(f('syrup_prod'))} | {ms(f('food'))} | {ms(f('S'))} |")
sl = wins["до реверсала (t=1500–4000)"]; sl2 = wins["после реверсала (t=5500–8000)"]
def tt_(a, b, s):
    x = arr(a, "frac_pedal")[:, s].mean(1); y = arr(b, "frac_pedal")[:, s].mean(1)
    return welch(x, y)
extra = ["\n### Статистика (Welch t, перестановочный p, доля на педали)\n"]
for a, b in [("ARCH3", "ARCH3_ctrl"), ("ARCH3", "ARCH0"), ("ARCH3", "ARCH2"), ("ARCH3", "ARCH1"), ("ARCH0", "ARCH3_ctrl"), ("ARCH2", "ARCH2_ctrl"), ("ARCH1", "ARCH1_ctrl")]:
    for nm, s in [("до", sl), ("после", sl2)]:
        t, p = tt_(a, b, s); extra.append(f"- {a} vs {b} ({nm} реверсала): t={t:.2f}, p={p:.2g}")
# средняя доля на «новой» педали в переходном окне
tr_win = slice(4000, 5000)
extra.append("\nДоля на новой педали сразу после реверсала (t=4000–5000): " + "; ".join(f"{n}: {ms(arr(n,'frac_pedal')[:,tr_win].mean(1))}" for n in order))
extra.append("Доля на старой зоне (бывшей педали) в t=5500–8000: " + "; ".join(f"{n}: {ms(arr(n,'frac_feeder')[:,sl2].mean(1))}" for n in order))
# сколько прогонов ARCH3 выше всех контролей
c = arr("ARCH3_ctrl", "frac_pedal")[:, sl].mean(1); a3 = arr("ARCH3", "frac_pedal")[:, sl].mean(1)
extra.append(f"\nРазброс по прогонам, доля на педали до реверсала (среднее по окну): ARCH3 min/max = {a3.min():.3f}/{a3.max():.3f}; контроль min/max = {c.min():.3f}/{c.max():.3f}")
extra.append(f"Скорость выдачи сиропа в контроле (калибровка по ARCH3): {d['rate3']:.3f}/тик; для контроля ARCH0: {d['rate0']:.3f}/тик; ARCH1: {d['rate1']:.3f}; ARCH2: {d['rate2']:.3f}")
# колебания: размах сглаженной (250 тиков) доли на педали
def sw(n, sl):
    x = sm(arr(n, "frac_pedal"), 250); x = x[:, sl.start - 249 if sl.start > 249 else 0: sl.stop - 249]
    return x.max(1), x.min(1), x.std(1)
extra.append("\nКолебания доли на педали (окно 250 тиков), до реверсала t=1500–4000: " + "; ".join(f"{n}: max {sw(n,sl)[0].mean():.3f}, min {sw(n,sl)[1].mean():.3f}, временное σ {sw(n,sl)[2].mean():.3f}" for n in order))
open("results_table.md", "w").write("\n".join(lines + extra))
print("\n".join(lines + extra))

fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for ax, n in zip(axs, ["ARCH3", "ARCH3_ctrl"]):
    for sd in range(5):
        ax.plot(tt, sm(arr(n, "frac_pedal")[sd:sd+1], 100)[0], lw=1.2, label=f"прогон {sd}")
    ax.axvline(tr, color="g", ls=":"); ax.set_ylabel("доля на педали"); ax.set_title(names[n], fontsize=10); ax.grid(alpha=.3)
axs[0].legend(ncol=5, fontsize=8); axs[1].set_xlabel("время, тики")
fig.tight_layout(); fig.savefig("fig5_single_runs.png", dpi=140)
