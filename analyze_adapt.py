import numpy as np, pickle
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = pickle.load(open("results_adapt.pkl", "rb")); R = d["R"]; NS = d["NS"]; rates = d["rates"]
V = ["cur", "noint", "a4a", "a4b", "a4b_nd"]
lab = {"cur": "АРХ 4 (как было)", "noint": "без дизера и проб", "a4a": "4a: затухающий дизер", "a4b": "4b: 4a + гистерезис + сюрприз", "a4b_nd": "4b без затухания (гистерезис + сюрприз)"}
short = {"cur": "АРХ 4", "noint": "без дизера", "a4a": "4a", "a4b": "4b", "a4b_nd": "4b без\nзатухания"}
col = {"cur": "tab:green", "noint": "tab:gray", "a4a": "tab:orange", "a4b": "tab:blue", "a4b_nd": "tab:cyan"}
PRE, POST = slice(1500, 4000), slice(5500, 8000)
def A(n, k): return np.array([R[n][s][k] for s in range(NS)])
def ZP(n): return [R[n][s]["zpl"] for s in range(NS)]
def ma(x, w): return np.convolve(x, np.ones(w) / w, mode="valid")
def welch_perm(x, y, n=20000):
    f = lambda a, b: (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b) + 1e-18)
    t = f(x, y); rng = np.random.default_rng(0); z = np.concatenate([x, y]); c = 0
    for _ in range(n):
        rng.shuffle(z); c += abs(f(z[:len(x)], z[len(x):])) >= abs(t)
    return t, (c + 1) / (n + 1)
def fs(m, t0, need):
    r = 0
    for t in range(t0, len(m)):
        r = r + 1 if m[t] else 0
        if r >= need: return t - need + 1 - t0
    return None
def med(v, tot=None):
    g = [x for x in v if x is not None]
    if not g: return "—"
    return f"{np.median(g):.0f} ({np.percentile(g,25):.0f}–{np.percentile(g,75):.0f}), {len(g)}/{len(v)}"
ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
out = ["# Результаты: затухающий дизер (АРХ 4a/4b)\n",
       "N=100, T=8000, реверсал на t=4000, 16 прогонов (seed=1000..1015). Контроль — случайный пуассоновский сироп с той же средней интенсивностью, что у варианта в окне 1500–4000. "
       "Значения: среднее ± σ по прогонам, если не сказано иначе. Все варианты — на одних и тех же сидах.\n"]
# ---- 1. средние
out += ["\n## 1. Доля на педали и приход еды\n", "| Вариант | доля на педали до | доля, контроль | еды/тик до | еды/тик, контроль | доля после реверсала | еды/тик после |", "|---|---|---|---|---|---|---|"]
M = {}
for v in V:
    fp = A(v, "frac_pedal"); fo = A(v, "food"); cf = A(v + "_ctrl", "frac_pedal"); cfo = A(v + "_ctrl", "food")
    M[v] = dict(fp=fp[:, PRE].mean(1), fo=fo[:, PRE].mean(1), fp2=fp[:, POST].mean(1), fo2=fo[:, POST].mean(1))
    out.append(f"| {lab[v]} | {ms(M[v]['fp'])} | {ms(cf[:, PRE].mean(1))} | {ms(M[v]['fo'])} | {ms(cfo[:, PRE].mean(1))} | {ms(M[v]['fp2'])} | {ms(M[v]['fo2'])} |")
out.append("\nРазличие с «АРХ 4 (как было)» (t по Уэлчу, перестановочное p; доля до / еда до):\n")
for v in V[1:]:
    t1, p1 = welch_perm(M[v]["fp"], M["cur"]["fp"]); t2, p2 = welch_perm(M[v]["fo"], M["cur"]["fo"])
    out.append(f"- {lab[v]}: доля Δ={M[v]['fp'].mean()-M['cur']['fp'].mean():+.3f} (p={p1:.2g}); еда Δ={M[v]['fo'].mean()-M['cur']['fo'].mean():+.2f} (p={p2:.2g})")
# ---- 2. колебания, убеждение
true0 = {v: [R[v][s]["pedal_est"] == R[v][s]["zpl"][0] for s in range(NS)] for v in V}
true1 = {v: [R[v][s]["pedal_est"] == R[v][s]["zpl"][1] for s in range(NS)] for v in V}
disc = {v: [fs(true0[v][s], 0, 200) for s in range(NS)] for v in V}
rel = {v: [fs(true1[v][s], 4000, 200) for s in range(NS)] for v in V}
osc = {}
out += ["\n## 2. Колебания доли на педали, когда педаль уже найдена\n",
        "σ — стандартное отклонение скользящего среднего доли на педали (окно 50 тиков) на тех тиках до реверсала, когда колония верит в верную педаль (начиная с 200 тиков после открытия); σ/среднее — в том же отрезке. "
        "σ₂₅₀ — то же с окном 250 (медленные провалы). «Верит в педаль» — доля времени в 1500–4000 / 5500–8000, когда оценка педали верна.\n",
        "| Вариант | σ (50) | σ/среднее (50) | σ₂₅₀ | убеждение верно, до | убеждение верно, после | открытие, тиков (медиана, кварт., нашли) | переобучение, тиков |", "|---|---|---|---|---|---|---|---|"]
for v in V:
    sg, cv, sg2 = [], [], []
    for s in range(NS):
        fp = R[v][s]["frac_pedal"].astype(float); m50 = ma(fp, 50); m250 = ma(fp, 250)
        t0 = (disc[v][s] if disc[v][s] is not None else 0) + 200
        idx = np.arange(t0, 3950); idx = idx[true0[v][s][idx + 25]]
        if len(idx) > 100: sg.append(m50[idx].std()); cv.append(m50[idx].std() / m50[idx].mean())
        idx2 = np.arange(t0, 3875); idx2 = idx2[true0[v][s][idx2 + 125]]
        if len(idx2) > 100: sg2.append(m250[idx2].std())
    osc[v] = (np.array(sg), np.array(cv), np.array(sg2))
    b1 = np.array([x[PRE].mean() for x in true0[v]]); b2 = np.array([x[POST].mean() for x in true1[v]])
    out.append(f"| {lab[v]} | {ms(osc[v][0])} | {ms(osc[v][1])} | {ms(osc[v][2])} | {100*b1.mean():.0f} % | {100*b2.mean():.0f} % | {med(disc[v])} | {med(rel[v])} |")
# ---- 3. контроль
out += ["\n## 3. Ложные срабатывания в контроле (случайный сироп, педали нет)\n", "| Вариант | доля времени с «найденной педалью» (t ≥ 1500) | прогонов с устойчивой (≥200 тиков) ложной педалью | доля на ложной педали, контроль |", "|---|---|---|---|"]
for v in V:
    pe = A(v + "_ctrl", "pedal_est")
    fr = (pe[:, 1500:] >= 0).mean(1); anyfp = sum(1 for s in range(NS) if fs(pe[s] >= 0, 0, 200) is not None)
    out.append(f"| {lab[v]} | {100*fr.mean():.1f} % | {anyfp}/{NS} | {A(v+'_ctrl','frac_pedal')[:, PRE].mean():.3f} |")
# ---- 4. мёртвая педаль / переезд
out += ["\n## 4. «Мёртвая педаль» и «педаль переехала» на t=4000 (без реверсала)\n",
        "Мёртвая: на t=4000 педаль перестаёт давать сироп, новой педали нет. Переезд: роль педали переходит в зону-приманку (ранее ничего не делавший блок). "
        "«Заметила» — первый момент после 4000, с которого колония ≥100 тиков подряд не верит в старую педаль. «Отпустила вахту» — число муравьёв-вахтёров на старой педали упало ниже 20 % от уровня до события на ≥100 тиков. "
        "«Ост. вахта» — средняя вахта в 6000–8000 в долях от прежней (если колония держит мёртвую педаль, это потерянные муравьи). Только прогоны, в которых колония до события верила в старую педаль (t=3900–4000).\n"]
dead = {}
for mode, name in [("dead", "мёртвая"), ("move", "переехала")]:
    out += [f"\n### {name}\n", "| Вариант | прогонов с найденной педалью | заметила, тиков (мед., кварт., сколько) | отпустила вахту, тиков | ост. вахта | " + ("нашла новую, тиков |" if mode == "move" else "потеряно еды/тик (6000–8000) vs до |"), "|---|---|---|---|---|---|"]
    for v in V:
        k = f"{v}_{mode}"; pe = A(k, "pedal_est"); nA = A(k, "n_A"); fo = A(k, "food"); z = ZP(k)
        ok = [s for s in range(NS) if (pe[s][3900:4000] == z[s][0]).mean() > 0.9]
        notice = [fs(pe[s] != z[s][0], 4000, 100) for s in ok]
        pre = nA[:, 3000:4000].mean(1)
        relz = [fs(nA[s] < 0.2 * pre[s], 4000, 100) for s in ok]
        resid = np.mean([nA[s, 6000:].mean() / pre[s] for s in ok]) if ok else np.nan
        if mode == "move":
            nw = [fs(pe[s] == z[s][2], 4000, 200) for s in ok]; last = med(nw)
        else:
            last = f"{np.mean([fo[s,6000:].mean() for s in ok]):.2f} vs {np.mean([fo[s,2500:4000].mean() for s in ok]):.2f}"
        dead[(v, mode)] = (ok, notice, relz, resid)
        out.append(f"| {lab[v]} | {len(ok)}/{NS} | {med(notice)} | {med(relz)} | {resid:.2f} | {last} |")
# ---- сюрпризы
out += ["\n## 5. Сюрпризы (только 4b)\n", "| Вариант | сюрпризов за прогон до t=4000 | после реверсала (4000–5000) | в контроле, за прогон |", "|---|---|---|---|"]
for v in ["a4b", "a4b_nd"]:
    ev = [R[v][s]["sur_events"] for s in range(NS)]; evc = [R[v + "_ctrl"][s]["sur_events"] for s in range(NS)]
    out.append(f"| {lab[v]} | {np.mean([sum(e<4000 for e in x) for x in ev]):.2f} | {np.mean([sum(4000<=e<5000 for e in x) for x in ev]):.2f} | {np.mean([len(x) for x in evc]):.2f} |")
open("results_adapt_table.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
# ================= рисунки
# fig1: одиночный прогон
S1 = 1
fig, ax = plt.subplots(len(V) + 1, 1, figsize=(13, 2.1 * (len(V) + 1)), sharex=True)
for i, v in enumerate(V):
    a = ax[i]; fp = ma(A(v, "frac_pedal")[S1], 25); x = np.arange(len(fp)) + 12
    pe = R[v][S1]["pedal_est"]; z = R[v][S1]["zpl"]
    bel = np.where(pe == z[0], 1, np.where(pe == z[1], 1, 0))
    a.fill_between(np.arange(len(pe)), 0, 0.7, where=bel > 0, color="tab:green", alpha=0.10, step="mid")
    a.plot(x, fp, color=col[v], lw=1.1)
    a2 = a.twinx(); a2.plot(A(v, "dith_amp")[S1], color="k", lw=0.8, alpha=0.6); a2.set_ylim(0, 0.6); a2.set_ylabel("амплитуда дизера", fontsize=8)
    for e in R[v][S1]["sur_events"]: a.axvline(e, color="red", lw=1.2, ls="--")
    a.axvline(4000, color="gray", ls=":"); a.set_ylim(0, 0.7); a.set_ylabel("доля на педали", fontsize=8)
    a.set_title(lab[v] + "   (зелёная заливка — колония верит в верную педаль; чёрная линия — амплитуда дизера; красный пунктир — сюрприз)", fontsize=9, loc="left")
a = ax[-1]
for v in V: a.plot(np.arange(7901) + 50, ma(A(v, "frac_pedal").mean(0), 100), color=col[v], label=lab[v], lw=1.3)
a.axvline(4000, color="gray", ls=":"); a.set_ylim(0, 0.35); a.set_ylabel("среднее по 16 прогонам"); a.set_xlabel("такт"); a.legend(fontsize=7, ncol=3, loc="lower right")
a.set_title("среднее по прогонам (скользящее среднее 100), реверсал — серая линия", fontsize=9, loc="left")
plt.tight_layout(); plt.savefig("fig1_traces_adapt.png", dpi=110); plt.close()
# fig2: столбики
fig, ax = plt.subplots(2, 3, figsize=(14, 7.5)); ax = ax.ravel(); x = np.arange(len(V))
def bar(a, vals, title, ylab, fmt="{:.2f}", ref=None):
    a.bar(x, [np.mean(v) for v in vals], yerr=[np.std(v) / np.sqrt(len(v)) for v in vals], color=[col[v] for v in V], capsize=3)
    for i, v in enumerate(vals): a.text(i, np.mean(v), fmt.format(np.mean(v)), ha="center", va="bottom", fontsize=8)
    a.set_xticks(x); a.set_xticklabels([short[v] for v in V], fontsize=8); a.set_title(title, fontsize=10); a.set_ylabel(ylab)
bar(ax[0], [M[v]["fo"] for v in V], "приход еды (до реверсала)", "еды/тик")
bar(ax[1], [osc[v][1] for v in V], "размах колебаний на найденной педали\nσ/среднее (окно 50)", "σ/среднее", "{:.2f}")
bar(ax[2], [[x[PRE].mean() for x in true0[v]] for v in V], "доля времени, когда колония верит в педаль", "доля", "{:.2f}")
bar(ax[3], [[(R[v + "_ctrl"][s]["pedal_est"][1500:] >= 0).mean() for s in range(NS)] for v in V], "ложные срабатывания в контроле\n(доля времени «педаль найдена»)", "доля", "{:.3f}")
bar(ax[4], [[(r if r is not None else 4000) for r in rel[v]] for v in V], "переобучение после реверсала (тиков)", "тиков", "{:.0f}")
bar(ax[5], [[(r if r is not None else 4000) for r in dead[(v, "dead")][1]] for v in V], "мёртвая педаль: через сколько тиков\nколония перестала в неё верить", "тиков", "{:.0f}")
plt.suptitle("Затухающий дизер: сводка (столбики — среднее по 16 прогонам, усы — ст. ошибка)", fontsize=12); plt.tight_layout(); plt.savefig("fig2_bars_adapt.png", dpi=110); plt.close()
# fig3: мёртвая педаль
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for j, (mode, name) in enumerate([("dead", "педаль перестала работать на t=4000"), ("move", "роль педали ушла в другой блок на t=4000")]):
    for v in V:
        k = f"{v}_{mode}"; ok = dead[(v, mode)][0]
        if not ok: continue
        nA = A(k, "n_A")[ok]; pre = nA[:, 3000:4000].mean(1)
        ax[0, j].plot(np.arange(3000, 8000), ma(np.mean(nA / pre[:, None], 0), 1)[3000 - 0:8000] if False else np.convolve(np.mean(nA / pre[:, None], 0), np.ones(25) / 25, "same")[3000:8000], color=col[v], label=lab[v])
        pe = A(k, "pedal_est")[ok]; z = ZP(k)
        old = np.array([pe[i] == z[s][0] for i, s in enumerate(ok)]).mean(0)
        ax[1, j].plot(np.arange(3000, 8000), old[3000:8000], color=col[v])
        if mode == "move":
            new = np.array([pe[i] == z[s][2] for i, s in enumerate(ok)]).mean(0); ax[1, j].plot(np.arange(3000, 8000), new[3000:8000], color=col[v], ls="--", lw=0.9)
    ax[0, j].axvline(4000, color="gray", ls=":"); ax[1, j].axvline(4000, color="gray", ls=":")
    ax[0, j].set_title(name, fontsize=11); ax[0, j].set_ylabel("вахта на старой педали, в долях от прежней"); ax[0, j].set_ylim(0, 2.6)
    ax[1, j].set_ylabel("доля прогонов, где колония верит в старую педаль" + ("\n(пунктир — в новую)" if mode == "move" else "")); ax[1, j].set_xlabel("такт"); ax[1, j].set_ylim(0, 1.05)
ax[0, 0].legend(fontsize=8)
plt.suptitle("Тест «мёртвая педаль»: как быстро колония замечает и отпускает вахту", fontsize=12); plt.tight_layout(); plt.savefig("fig3_dead_adapt.png", dpi=110); plt.close()
print("figs ok")
