import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
d0 = pickle.load(open("results.pkl", "rb")); d1 = pickle.load(open("results_stab.pkl", "rb")); dm = pickle.load(open("results_machine.pkl", "rb"))
RM = dm["R"]; NS = dm["NS"]; NS2 = dm["NS2"]
R = {"ARCH3": d0["R"]["ARCH3"], "ARCH3_ctrl": d0["R"]["ARCH3_ctrl"], "ARCH3c": d1["R"]["ARCH3c"], "ARCH3c_ctrl": d1["R"]["ARCH3c_ctrl"],
     "ARCH4": [RM["ARCH4"][s] for s in range(NS)], "ARCH4_ctrl": [RM["ARCH4_ctrl"][s] for s in range(NS)]}
T, TR = 8000, 4000
PRE, POST = slice(1500, 4000), slice(5500, 8000)
vars_ = ["ARCH3", "ARCH3c", "ARCH4"]
lab = {"ARCH3": "АРХ 3 (исходная)", "ARCH3c": "АРХ 3c (быстрая база + G)", "ARCH4": "АРХ 4 (муравейник-машина)"}
col = {"ARCH3": "tab:red", "ARCH3c": "tab:purple", "ARCH4": "tab:green"}
def arr(n, k): return np.array([o[k] for o in R[n]])
def sm(x, w): return np.array([np.convolve(r, np.ones(w) / w, mode="valid") for r in x])
def welch_perm(x, y, n=20000):
    f = lambda a, b: (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = f(x, y); rng = np.random.default_rng(0); z = np.concatenate([x, y]); c = 0
    for _ in range(n):
        rng.shuffle(z); c += abs(f(z[:len(x)], z[len(x):])) >= abs(t)
    return t, (c + 1) / (n + 1)
ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
out = ["# Результаты АРХ 4 («муравейник-машина»), сравнение с АРХ 3 и 3c\n",
       "N=100, T=8000, реверсал на t=4000, 16 прогонов (seed=1000..1015). Контроль — случайный (пуассоновский) сироп с той же средней интенсивностью, что у варианта в окне 1500–4000. "
       f"Для АРХ 4 интенсивность сиропа = {dm['rates']['ARCH4']:.2f}/тик (у АРХ 3 — 0.65, у 3c — 0.55).\n"]
for wn, sl in [("до реверсала (t=1500–4000)", PRE), ("после реверсала (t=5500–8000)", POST)]:
    out += [f"\n### {wn}\n", "| Вариант | доля на педали | контроль (случ. сироп) | Δ | t, p | еды/тик | еды/тик, контроль | S |", "|---|---|---|---|---|---|---|---|"]
    for n in vars_:
        a = arr(n, "frac_pedal")[:, sl].mean(1); c = arr(n + "_ctrl", "frac_pedal")[:, sl].mean(1)
        t, p = welch_perm(a, c)
        fa = arr(n, "food")[:, sl].mean(1); fc = arr(n + "_ctrl", "food")[:, sl].mean(1)
        out.append(f"| {lab[n]} | {ms(a)} | {ms(c)} | {a.mean()-c.mean():+.3f} | t={t:.1f}, p={p:.2g} | {ms(fa)} | {ms(fc)} | {ms(arr(n,'S')[:, sl].mean(1))} |")
# --- колебания
def spec(x, lo=600, hi=4000):
    seg = x[:, 500:4000]; seg = seg - seg.mean(1, keepdims=True); n = seg.shape[1]
    F = np.abs(np.fft.rfft(seg * np.hanning(n), axis=1)) * 2 / (np.hanning(n).sum())
    fr = np.fft.rfftfreq(n); per = 1 / np.maximum(fr, 1e-9); m = (per >= lo) & (per <= hi)
    i = np.argmax(F[:, m], 1); return F[:, m].max(1), per[m][i]
out += ["\n### Колебания (до реверсала)\n", "σ_t — временное σ сглаженной (250) доли на педали внутри прогона; амплитуда — доминирующая синусоида с периодом 600–4000 тиков (доля муравьёв).\n",
        "| Вариант | σ_t (прогон) | Ампл. спектра | период пика, тиков | Ампл., контроль | σ_t, контроль | σ_t еды (сглаж. 250) / среднее |", "|---|---|---|---|---|---|---|"]
osc = {}
for n in vars_:
    x = arr(n, "frac_pedal"); c = arr(n + "_ctrl", "frac_pedal")
    st = sm(x, 250)[:, 1250:3750].std(1); stc = sm(c, 250)[:, 1250:3750].std(1)
    A, per = spec(x); Ac, _ = spec(c); osc[n] = (st, A, stc, Ac)
    fd = sm(arr(n, "food"), 250)[:, 1250:3750]; cv = (fd.std(1) / fd.mean(1))
    out.append(f"| {lab[n]} | {ms(st)} | {ms(A)} | {np.median(per):.0f} | {ms(Ac)} | {ms(stc)} | {ms(cv)} |")
# --- переобучение (та же метрика, что для 3/3c) + метрики по убеждению колонии
out += ["\n### Переобучение после реверсала\n",
        "Δ = доля варианта − доля контроля на новой педали, окна по 500 тиков; время восстановления — начало первого окна после t=4000, где Δ ≥ 50 % от Δ до реверсала, и следующее окно тоже («—» — не восстановилось).\n"]
edges = list(range(3000, 8000, 500))
out.append("| Вариант | Δ до | " + " | ".join(f"{e}–{e+500}" for e in edges) + " | время восстановления, тиков |"); out.append("|---|---|" + "---|" * (len(edges) + 1))
for n in vars_:
    x = arr(n, "frac_pedal"); c = arr(n + "_ctrl", "frac_pedal")
    dpre = x[:, PRE].mean() - c[:, PRE].mean(); ds = []; ses = []
    for e in edges:
        a = x[:, e:e + 500].mean(1); b = c[:, e:e + 500].mean(1)
        ds.append(a.mean() - b.mean()); ses.append(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    rec = "—"
    for k, e in enumerate(edges):
        if e >= 4000 and k + 1 < len(edges) and ds[k] >= 0.5 * dpre and ds[k + 1] >= 0.5 * dpre: rec = str(e - 4000); break
    out.append(f"| {lab[n]} | {dpre:+.3f} | " + " | ".join(f"{d:+.3f}±{s_:.3f}" for d, s_ in zip(ds, ses)) + f" | {rec} |")
def first_sustained(mask, t0, need):
    """первый t ≥ t0, после которого mask истинна need тиков подряд; None если нет"""
    run_ = 0
    for t in range(t0, len(mask)):
        run_ = run_ + 1 if mask[t] else 0
        if run_ >= need: return t - need + 1 - t0
    return None
pe = arr("ARCH4", "pedal_est"); fo = arr("ARCH4", "food")
zp = [R["ARCH4"][s]["zpl"] for s in range(NS)]
disc, relearn, frec = [], [], []
for s in range(NS):
    disc.append(first_sustained(pe[s] == zp[s][0], 0, 200))
    relearn.append(first_sustained(pe[s] == zp[s][1], TR, 200))
    base = fo[s, 1500:4000].mean(); fs = np.convolve(fo[s], np.ones(200) / 200, mode="same")
    frec.append(first_sustained(fs >= 0.8 * base, TR + 100, 200) if True else None)
def mm(v):
    g = [x for x in v if x is not None]
    return f"медиана {np.median(g):.0f} (кварт. {np.percentile(g,25):.0f}–{np.percentile(g,75):.0f}), нашли {len(g)}/{len(v)}" if g else "—"
true_pre = np.array([(pe[s, 1500:4000] == zp[s][0]).mean() for s in range(NS)])
wrong_pre = np.array([((pe[s, 1500:4000] >= 0) & (pe[s, 1500:4000] != zp[s][0])).mean() for s in range(NS)])
true_post = np.array([(pe[s, 5500:8000] == zp[s][1]).mean() for s in range(NS)])
wrong_post = np.array([((pe[s, 5500:8000] >= 0) & (pe[s, 5500:8000] != zp[s][1])).mean() for s in range(NS)])
pec = arr("ARCH4_ctrl", "pedal_est")
fp_ctrl = np.array([(pec[s, 1500:8000] >= 0).mean() for s in range(NS)])
fp_ctrl_true = np.array([(pec[s, 1500:4000] == zp[s][0]).mean() for s in range(NS)])
out += ["\n### Внутреннее состояние АРХ 4 («что колония думает»)\n",
        f"- Первое обнаружение педали (убеждение = истинная педаль, держится ≥ 200 тиков), тиков от старта: {mm(disc)}.",
        f"- Переключение убеждения на новую педаль после реверсала (держится ≥ 200 тиков), тиков от t=4000: {mm(relearn)}.",
        f"- Восстановление сбора еды до 80 % от доредверсального (скользящее среднее 200 тиков, держится ≥ 200): {mm(frec)}.",
        f"- Доля времени с верным убеждением до реверсала (1500–4000): {ms(true_pre)}; с ложным (другое место): {ms(wrong_pre)}.",
        f"- Доля времени с верным убеждением после реверсала (5500–8000): {ms(true_post)}; с ложным: {ms(wrong_post)}.",
        f"- Контроль (случайный сироп): доля времени, когда колония «нашла педаль» где-либо (ложное срабатывание), 1500–8000: {ms(fp_ctrl)}; именно в истинной зоне-педали (1500–4000): {ms(fp_ctrl_true)}."]
for k, nm in [("n_A", "муравьёв, посланных на педаль"), ("n_H", "команда сборщиков (включая несущих домой)"), ("n_P", "в пробах"), ("n_free", "свободных (не на задании)")]:
    out.append(f"- {nm}, среднее 1500–4000: {ms(arr('ARCH4', k)[:, PRE].mean(1))}")
out.append(f"- Сироп выдано/тик (АРХ 4): {ms(arr('ARCH4','syrup_prod')[:, PRE].mean(1))}; собрано {ms(arr('ARCH4','food')[:, PRE].mean(1))}.")
# --- далеко/задержка
cfgs = [("near", "рядом (10), задержка 0"), ("far", "далеко (15 от гнезда, 30 между зонами)"), ("lag60", "рядом, задержка капанья 60 тиков"), ("far_lag60", "далеко + задержка 60")]
out += ["\n### Далёкая педаль и задержка капанья (T=4000, без реверсала, Lm=12 корзин = 120 тиков, 8 прогонов)\n",
        "| Условие | нашли педаль, прогонов | время обнаружения, тиков | верное убеждение, 1500–4000 | оценка лага, тиков (медиана) | доля на педали | еды/тик | ложные срабатывания в контроле |", "|---|---|---|---|---|---|---|---|"]
X = {}
for n, nm in cfgs:
    rs = [RM["X_" + n][s] for s in range(NS2)]; cs = [RM["X_" + n + "_ctrl"][s] for s in range(NS2)]
    d = [first_sustained(r["pedal_est"] == r["zpl"][0], 0, 200) for r in rs]
    g = [x for x in d if x is not None]
    cor = [(r["pedal_est"][1500:] == r["zpl"][0]).mean() for r in rs]
    lg = [np.median(r["lag_est"][1500:][r["pedal_est"][1500:] == r["zpl"][0]]) * 10 for r in rs if (r["pedal_est"][1500:] == r["zpl"][0]).any()]
    fa = np.mean([r["frac_pedal"][1500:].mean() for r in rs]); fd_ = np.mean([r["food"][1500:].mean() for r in rs])
    fpc = np.mean([(c["pedal_est"][1500:] >= 0).mean() for c in cs]); fpa = np.mean([c["frac_pedal"][1500:].mean() for c in cs])
    out.append(f"| {nm} | {len(g)}/{NS2} | {np.median(g) if g else float('nan'):.0f} | {ms(cor)} | {np.median(lg) if lg else float('nan'):.0f} | {fa:.3f} (контроль {fpa:.3f}) | {fd_:.2f} | {fpc:.3f} |")
    X[n] = (rs, cs)
# --- приманки и абляция
out += ["\n### Приманки и абляции (T=4000, без реверсала, 8 прогонов)\n", "| Условие | верное убеждение, 1500–4000 | ложное убеждение (другое место) | доля на педали | на приманках | еды/тик |", "|---|---|---|---|---|---|"]
for n, nm in [("ARCH4", "эталон (Lm=8, основной прогон, 16 прогонов, окно 1500–4000)"), ("decoy2", "+ 2 зоны-приманки (Lm=8)"), ("noprobe", "без случайных проб (дизер остаётся, Lm=8)"), ("nodither", "без дизера (пробы остаются)"), ("noint", "без вмешательств: ни проб, ни дизера")]:
    rs = [RM[n][s] for s in range(NS if n == "ARCH4" else NS2)]
    rs = [{k: (v[:4000] if isinstance(v, np.ndarray) and v.shape[:1] == (8000,) else v) for k, v in r.items()} for r in rs]
    cor = [(r["pedal_est"][1500:] == r["zpl"][0]).mean() for r in rs]; wr = [((r["pedal_est"][1500:] >= 0) & (r["pedal_est"][1500:] != r["zpl"][0])).mean() for r in rs]
    out.append(f"| {nm} | {ms(cor)} | {ms(wr)} | {np.mean([r['frac_pedal'][1500:].mean() for r in rs]):.3f} | {np.mean([r['frac_decoy'][1500:].mean() for r in rs]):.3f} | {np.mean([r['food'][1500:].mean() for r in rs]):.2f} |")
open("results_machine_table.md", "w").write("\n".join(out)); print("\n".join(out))

# ================= рисунки
tt = np.arange(T)
def band(ax, n, key, c, ls="-", w=100, label=None):
    y = sm(arr(n, key), w); m = y.mean(0); s = y.std(0); t = np.arange(len(m)) + w - 1
    ax.plot(t, m, color=c, ls=ls, lw=1.6, label=label); ax.fill_between(t, np.maximum(m - s, 0), m + s, color=c, alpha=0.13)
# fig1
fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for ax, key, yl in [(axs[0], "frac_pedal", "доля муравьёв на педали"), (axs[1], "food", "еды в гнездо за тик")]:
    for n in vars_: band(ax, n, key, col[n], "-", label=lab[n])
    band(ax, "ARCH4_ctrl", key, "k", "--", label="контроль АРХ 4 (случайный сироп той же интенсивности)")
    ax.axvline(TR, color="g", ls=":"); ax.set_ylabel(yl); ax.grid(alpha=.3)
axs[1].set_xlabel("время, тики (зелёная линия — реверсал ролей зон)"); axs[0].legend(fontsize=8, loc="upper right")
axs[0].set_title("Муравейник-машина (АРХ 4) против АРХ 3 / 3c: среднее ± σ по 16 прогонам")
fig.tight_layout(); fig.savefig("fig1_fraction_machine.png", dpi=130); plt.close(fig)
# fig2: карта корреляций
maps = RM["ARCH4"][0]["maps"]; mp = {m[0]: m for m in maps}; z0 = RM["ARCH4"][0]["zpl"]
avail = sorted(mp)
times = [800, 1000, 2000, 3900, 4200, 4500, 4900, 5300, 6000, 7900]
fig, axs = plt.subplots(2, 5, figsize=(17, 7.4))
for ax, tm in zip(axs.ravel(), times):
    tm_ = min(avail, key=lambda k: abs(k - tm)); _, best, thr, ys, pe_, lagb, C, tested = mp[tm_]
    img = np.where(tested, best, np.nan).reshape(9, 9)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#e4e4e4")
    im = ax.imshow(img, vmin=-0.3, vmax=0.9, cmap=cmap, extent=(-2.5, 42.5, 42.5, -2.5), interpolation="nearest")
    for k, zz in enumerate(z0):
        r, c_ = zz // 9, zz % 9
        ax.add_patch(Rectangle((c_ * 5 - 2.5, r * 5 - 2.5), 5, 5, fill=False, ec="k", lw=1.6, ls="-" if k == 0 else "--"))
    ax.plot([20], [20], "k^", ms=7)
    if ys >= 0: ax.plot([ys % 9 * 5], [ys // 9 * 5], "o", ms=9, mfc="none", mec="limegreen", mew=2.5)
    if pe_ >= 0: ax.plot([pe_ % 9 * 5], [pe_ // 9 * 5 - 4.6], marker="*", color="gold", mec="k", ms=15)
    ax.set_title(f"t={tm_}, порог {thr:.2f}" + ("  [после реверсала]" if tm_ > TR else ""), fontsize=10); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Карта корреляций «сколько муравьёв стоит в месте → еда в месте кормушки» (макс. по лагам). Серое — в этом месте никто не стоял.\n"
             "Сплошной квадрат — педаль до реверсала, пунктир — кормушка до реверсала; ▲ гнездо; зелёный круг — где колония нашла еду; ★ — где колония считает педаль. Прогон seed=1000", fontsize=9)
fig.tight_layout(rect=(0, 0, 0.93, 0.93)); cax = fig.add_axes([0.94, 0.15, 0.012, 0.7]); fig.colorbar(im, cax=cax, label="корреляция")
fig.savefig("fig2_corrmap_machine.png", dpi=130); plt.close(fig)
# fig3: диспетчер
fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
w = 50
for k, c_, nm in [("n_A", "tab:green", "контингент на педали (A)"), ("n_H", "tab:blue", "команда сборщиков (кормушка B)"), ("n_P", "tab:orange", "пробы"), ("n_free", "gray", "свободные")]:
    y = sm(arr("ARCH4", k), w); axs[0].plot(np.arange(y.shape[1]) + w - 1, y.mean(0), color=c_, label=nm)
    axs[0].fill_between(np.arange(y.shape[1]) + w - 1, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=c_, alpha=0.12)
axs[0].set_ylabel("муравьёв (среднее ± σ, 16 прогонов)"); axs[0].legend(ncol=4, fontsize=8); axs[0].set_title("Распределение работы колонии (диспетчер)")
true = np.array([pe[s] == (zp[s][0] if True else 0) for s in range(NS)])
true_t = np.array([np.where(np.arange(T) < TR, pe[s] == zp[s][0], pe[s] == zp[s][1]) for s in range(NS)])
wrong_t = np.array([(pe[s] >= 0) & ~true_t[s] for s in range(NS)])
for m_, c_, nm in [(true_t, "tab:green", "убеждение верное"), (wrong_t, "tab:red", "убеждение ложное"), ((pe < 0), "gray", "педаль не найдена")]:
    y = sm(m_.astype(float), 50); axs[1].plot(np.arange(y.shape[1]) + 49, y.mean(0), color=c_, label=nm)
axs[1].set_ylabel("доля прогонов"); axs[1].legend(ncol=3, fontsize=8); axs[1].set_title("Что колония «знает» про педаль (по отношению к истинной)")
for k, c_, nm in [("syrup_prod", "tab:olive", "сироп выдан/тик"), ("food", "tab:green", "еды в гнездо/тик")]:
    y = sm(arr("ARCH4", k), 100); axs[2].plot(np.arange(y.shape[1]) + 99, y.mean(0), color=c_, label=nm)
yc = sm(arr("ARCH4_ctrl", "food"), 100); axs[2].plot(np.arange(yc.shape[1]) + 99, yc.mean(0), "k--", label="еда в контроле")
axs[2].legend(fontsize=8); axs[2].set_xlabel("время, тики"); axs[2].set_ylabel("в тик")
for ax in axs: ax.axvline(TR, color="g", ls=":"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig3_dispatch_machine.png", dpi=130); plt.close(fig)
# fig4: столбики
fig, axs = plt.subplots(1, 3, figsize=(17, 5)); w_ = 0.2; x0 = np.arange(len(vars_)); short = ["АРХ 3", "АРХ 3c", "АРХ 4"]
for ax, key, yl in [(axs[0], "frac_pedal", "доля на педали"), (axs[1], "food", "еды за тик")]:
    for i, (nm, sl, nc) in enumerate([("вариант, до", PRE, False), ("контроль, до", PRE, True), ("вариант, после", POST, False), ("контроль, после", POST, True)]):
        m = [arr(n + ("_ctrl" if nc else ""), key)[:, sl].mean(1).mean() for n in vars_]; s_ = [arr(n + ("_ctrl" if nc else ""), key)[:, sl].mean(1).std() for n in vars_]
        ax.bar(x0 + (i - 1.5) * w_, m, w_, yerr=s_, capsize=2, label=nm, color=["tab:red", "gray", "salmon", "lightgray"][i])
    ax.set_xticks(x0); ax.set_xticklabels(short); ax.set_ylabel(yl + " (среднее ± σ по прогонам)"); ax.grid(alpha=.3, axis="y")
axs[0].legend(fontsize=8)
axs[2].bar(x0 - 0.2, [osc[n][0].mean() for n in vars_], 0.4, yerr=[osc[n][0].std() for n in vars_], capsize=2, label="вариант", color="tab:red")
axs[2].bar(x0 + 0.2, [osc[n][2].mean() for n in vars_], 0.4, yerr=[osc[n][2].std() for n in vars_], capsize=2, label="контроль", color="gray")
axs[2].set_xticks(x0); axs[2].set_xticklabels(short); axs[2].set_ylabel("временное σ доли на педали (окно 250)"); axs[2].legend(); axs[2].grid(alpha=.3, axis="y")
fig.suptitle("Сводка: АРХ 3, 3c, АРХ 4 — до/после реверсала и амплитуда колебаний"); fig.tight_layout(); fig.savefig("fig4_bars_machine.png", dpi=130); plt.close(fig)
# fig5: далеко/задержка
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8)); cc = ["tab:green", "tab:blue", "tab:orange", "tab:purple"]
for (n, nm), c_ in zip(cfgs, cc):
    rs, cs = X[n]
    t_ = np.array([r["pedal_est"] == r["zpl"][0] for r in rs]).astype(float); y = sm(t_, 50)
    axs[0].plot(np.arange(y.shape[1]) + 49, y.mean(0), color=c_, label=nm)
    f_ = np.array([(c["pedal_est"] >= 0) for c in cs]).astype(float); y = sm(f_, 50); axs[0].plot(np.arange(y.shape[1]) + 49, y.mean(0), color=c_, ls=":", lw=1)
    # коррелограмма в t=3000 (seed 0,1) для истинной педали
    for si, r in enumerate(rs[:2]):
        mm_ = {m[0]: m for m in r["maps"]}; m3 = mm_[min(mm_, key=lambda k: abs(k - 3000))]
        axs[1].plot(np.arange(m3[6].shape[0]) * 10, m3[6][:, r["zpl"][0]], color=c_, alpha=0.9 if si == 0 else 0.45, label=nm if si == 0 else None)
axs[0].set_title("верное убеждение (сплошная); ложное в контроле (точки)"); axs[0].set_xlabel("тики"); axs[0].set_ylabel("доля прогонов"); axs[0].legend(fontsize=8); axs[0].grid(alpha=.3)
axs[1].set_title("кросс-коррелограмма: оккупация педали в t−τ → еда в t (t=3000)"); axs[1].set_xlabel("лаг τ, тики"); axs[1].set_ylabel("корреляция"); axs[1].grid(alpha=.3)
for (n, nm), c_ in zip(cfgs, cc):
    rs, _ = X[n]; axs[2].bar(nm[:14] + "…", np.mean([r["food"][1500:].mean() for r in rs]), color=c_)
axs[2].set_title("еды за тик"); axs[2].tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("fig5_far_lag_machine.png", dpi=130); plt.close(fig)
print("figs done")
