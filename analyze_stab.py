import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d0 = pickle.load(open("results.pkl", "rb")); d1 = pickle.load(open("results_stab.pkl", "rb"))
R = {"ARCH3": d0["R"]["ARCH3"], "ARCH3_ctrl": d0["R"]["ARCH3_ctrl"]}
R.update(d1["R"])
T, TR = 8000, 4000
PRE, POST = slice(1500, 4000), slice(5500, 8000)
vars_ = ["ARCH3", "ARCH3a", "ARCH3b", "ARCH3c", "ARCH3d", "ARCH3e"]
lab = {"ARCH3": "АРХ 3 (исходная)", "ARCH3a": "3a: голод гейтит считывание", "ARCH3b": "3b: норм. награды + бюджет весов",
       "ARCH3c": "3c: быстрая база + регулятор усиления G", "ARCH3d": "3d: только быстрая база (τ_b=10)", "ARCH3e": "3e: быстрая база + голод-гейт"}
col = dict(zip(vars_, ["tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange", "tab:cyan"]))
def arr(n, k): return np.array([o[k] for o in R[n]])
def sm(x, w): return np.array([np.convolve(r, np.ones(w) / w, mode="valid") for r in x])
def welch_perm(x, y, n=20000):
    f = lambda a, b: (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = f(x, y); rng = np.random.default_rng(0); z = np.concatenate([x, y]); c = 0
    for _ in range(n):
        rng.shuffle(z); c += abs(f(z[:len(x)], z[len(x):])) >= abs(t)
    return t, (c + 1) / (n + 1)
ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
out = []
# --- таблицы средних
for wn, sl in [("до реверсала (t=1500–4000)", PRE), ("после реверсала (t=5500–8000)", POST)]:
    out += [f"\n### {wn}\n", "| Вариант | доля на педали | контроль (случ. сироп) | Δ | t, p | еды/тик | еды/тик, контроль | S |", "|---|---|---|---|---|---|---|---|"]
    for n in vars_:
        a = arr(n, "frac_pedal")[:, sl].mean(1); c = arr(n + "_ctrl", "frac_pedal")[:, sl].mean(1)
        t, p = welch_perm(a, c)
        fa = arr(n, "food")[:, sl].mean(1); fc = arr(n + "_ctrl", "food")[:, sl].mean(1)
        out.append(f"| {lab[n]} | {ms(a)} | {ms(c)} | {a.mean()-c.mean():+.3f} | t={t:.1f}, p={p:.2g} | {ms(fa)} | {ms(fc)} | {ms(arr(n,'S')[:, sl].mean(1))} |")
# --- осцилляции
def spec(x, lo=600, hi=4000):
    """доминирующая синусоида в полосе периодов lo..hi тиков; x: (seeds, t)"""
    seg = x[:, 500:4000]; seg = seg - seg.mean(1, keepdims=True); n = seg.shape[1]
    F = np.abs(np.fft.rfft(seg * np.hanning(n), axis=1)) * 2 / (np.hanning(n).sum())
    fr = np.fft.rfftfreq(n); per = 1 / np.maximum(fr, 1e-9); m = (per >= lo) & (per <= hi)
    i = np.argmax(F[:, m], 1); return F[:, m].max(1), per[m][i]
out += ["\n### Колебания (до реверсала). Ампл. — амплитуда доминирующей синусоиды в полосе периодов 600–4000 тиков (доля муравьёв); σ_t — временное σ сглаженной (250) доли внутри прогона; σ_ср — σ по времени средней по прогонам доли (окно 100)\n",
        "| Вариант | σ_t (прогон) | σ_ср | Ампл. спектра | период пика, тиков (медиана) | Ампл. спектра, контроль | σ_t, контроль |", "|---|---|---|---|---|---|---|"]
osc = {}
for n in vars_:
    x = arr(n, "frac_pedal"); c = arr(n + "_ctrl", "frac_pedal")
    st = sm(x, 250)[:, 1250 - 249 + 249 - 249:3750].std(1) if False else sm(x, 250)[:, 1250:3750 - 0].std(1)
    stc = sm(c, 250)[:, 1250:3750].std(1)
    ssm = sm(x, 100).mean(0)[1400:3900].std()
    A, per = spec(x); Ac, _ = spec(c)
    osc[n] = (st, A, ssm, stc, Ac)
    out.append(f"| {lab[n]} | {ms(st)} | {ssm:.4f} | {ms(A)} | {np.median(per):.0f} | {ms(Ac)} | {ms(stc)} |")
# --- переобучение: разность с контролем по окнам 500 тиков
out += ["\n### Переобучение после реверсала: Δ = доля варианта − доля контроля (на педали, средние по 16 прогонам), окна по 500 тиков\n",
        "Всплеск «по привычке» к старой кормушке есть и в контроле, поэтому он в Δ почти сокращается. Время восстановления — начало первого окна после t=4000, где Δ ≥ 50 % от Δ до реверсала (окно 1500–4000), и следующее окно тоже ≥ 50 %. «—» — не восстановилось к t=8000.\n"]
edges = list(range(3000, 8000, 500))
out.append("| Вариант | Δ до (1500–4000) | " + " | ".join(f"{e}–{e+500}" for e in edges) + " | время восстановления, тиков от t=4000 |")
out.append("|---|---|" + "---|" * (len(edges) + 1))
for n in vars_:
    x = arr(n, "frac_pedal"); c = arr(n + "_ctrl", "frac_pedal")
    dpre = x[:, PRE].mean() - c[:, PRE].mean()
    ds = []; ses = []
    for e in edges:
        a = x[:, e:e + 500].mean(1); b = c[:, e:e + 500].mean(1)
        ds.append(a.mean() - b.mean()); ses.append(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    rec = "—"
    for k, e in enumerate(edges):
        if e >= 4000 and k + 1 < len(edges) and ds[k] >= 0.5 * dpre and ds[k + 1] >= 0.5 * dpre:
            rec = str(e - 4000); break
    out.append(f"| {lab[n]} | {dpre:+.3f} | " + " | ".join(f"{d:+.3f}±{s_:.3f}" for d, s_ in zip(ds, ses)) + f" | {rec} |")
out.append("\nДоля Δ_после / Δ_до (окна 5500–8000 и 1500–4000): " + "; ".join(
    f"{n}: {(arr(n,'frac_pedal')[:,POST].mean()-arr(n+'_ctrl','frac_pedal')[:,POST].mean())/(arr(n,'frac_pedal')[:,PRE].mean()-arr(n+'_ctrl','frac_pedal')[:,PRE].mean()):.2f}" for n in vars_))
open("results_stab_table.md", "w").write("\n".join(out)); print("\n".join(out))
# --- рисунки
tt = np.arange(T)[99:]
def band(ax, n, key, c, ls="-", w=100, label=None):
    y = sm(arr(n, key), w); m = y.mean(0); s = y.std(0); t = np.arange(len(m)) + w - 1
    ax.plot(t, m, color=c, ls=ls, lw=1.6, label=label); ax.fill_between(t, np.maximum(m - s, 0), m + s, color=c, alpha=0.13)
for key, yl, fn, ttl in [("frac_pedal", "доля муравьёв на педали", "fig1_fraction_stab.png", "Доля на педали: вариант (цвет) и его контроль со случайным сиропом (чёрный пунктир)"),
                         ("food", "еды в гнездо за тик", "fig2_food_stab.png", "Сбор сиропа: вариант (цвет) и контроль (чёрный пунктир)")]:
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey=True)
    for ax, n in zip(axs.ravel(), vars_):
        band(ax, n, key, col[n], label="вариант"); band(ax, n + "_ctrl", key, "k", "--", label="контроль (случайный сироп)")
        if n != "ARCH3": band(ax, "ARCH3", key, "tab:red", ":", label="исходная АРХ 3") if False else None
        ax.axvline(TR, color="g", ls=":"); ax.set_title(lab[n], fontsize=10); ax.grid(alpha=.3)
        ax.set_xlabel("время, тики"); ax.set_ylabel(yl)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(ttl + " (среднее ± σ по 16 прогонам; зелёная линия — реверсал)", fontsize=11); fig.tight_layout(); fig.savefig(fn, dpi=130); plt.close(fig)
# сводный график: все варианты на одной оси + общий контроль исходной
fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for ax, key, yl in [(axs[0], "frac_pedal", "доля на педали"), (axs[1], "food", "еды в гнездо за тик")]:
    for n in vars_: band(ax, n, key, col[n], "-", label=lab[n])
    band(ax, "ARCH3_ctrl", key, "k", "--", label="контроль исходной АРХ 3")
    ax.axvline(TR, color="g", ls=":"); ax.set_ylabel(yl); ax.grid(alpha=.3)
axs[1].set_xlabel("время, тики"); axs[0].legend(fontsize=7, ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig("fig3_overlay_stab.png", dpi=130); plt.close(fig)
# столбики
fig, axs = plt.subplots(1, 3, figsize=(17, 5)); w = 0.2; x0 = np.arange(len(vars_))
short = ["АРХ 3", "3a", "3b", "3c", "3d", "3e"]
for ax, key, yl in [(axs[0], "frac_pedal", "доля на педали"), (axs[1], "food", "еды за тик")]:
    for i, (nm, sl, nc) in enumerate([("вариант, до", PRE, False), ("контроль, до", PRE, True), ("вариант, после", POST, False), ("контроль, после", POST, True)]):
        m = [arr(n + ("_ctrl" if nc else ""), key)[:, sl].mean(1).mean() for n in vars_]
        s = [arr(n + ("_ctrl" if nc else ""), key)[:, sl].mean(1).std() for n in vars_]
        ax.bar(x0 + (i - 1.5) * w, m, w, yerr=s, capsize=2, label=nm, color=["tab:red", "gray", "salmon", "lightgray"][i])
    ax.set_xticks(x0); ax.set_xticklabels(short); ax.set_ylabel(yl + " (среднее ± σ по прогонам)"); ax.grid(alpha=.3, axis="y")
axs[0].legend(fontsize=8)
axs[2].bar(x0 - 0.2, [osc[n][0].mean() for n in vars_], 0.4, yerr=[osc[n][0].std() for n in vars_], capsize=2, label="вариант", color="tab:red")
axs[2].bar(x0 + 0.2, [osc[n][3].mean() for n in vars_], 0.4, yerr=[osc[n][3].std() for n in vars_], capsize=2, label="контроль", color="gray")
axs[2].set_xticks(x0); axs[2].set_xticklabels(short); axs[2].set_ylabel("временное σ доли на педали (окно 250)"); axs[2].legend(); axs[2].grid(alpha=.3, axis="y")
fig.suptitle("Сводка: до/после реверсала и амплитуда колебаний"); fig.tight_layout(); fig.savefig("fig4_bars_stab.png", dpi=130); plt.close(fig)
# отдельные прогоны
fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ax, n in zip(axs, ["ARCH3", "ARCH3c", "ARCH3d"]):
    for sd in range(5): ax.plot(np.arange(len(sm(arr(n,'frac_pedal')[sd:sd+1],100)[0]))+99, sm(arr(n, "frac_pedal")[sd:sd+1], 100)[0], lw=1.1, label=f"прогон {sd}")
    ax.axvline(TR, color="g", ls=":"); ax.set_title(lab[n], fontsize=10); ax.set_ylabel("доля на педали"); ax.grid(alpha=.3)
axs[0].legend(ncol=5, fontsize=8); axs[2].set_xlabel("время, тики"); fig.tight_layout(); fig.savefig("fig5_single_runs_stab.png", dpi=130)
