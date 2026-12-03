"""Видео АРХ 4: реальный прогон sim_machine.run (seed=1000, T=8000, реверсал на 4000), кадры по расписанию тиков."""
import sys, subprocess, pickle, textwrap, numpy as np
sys.path.insert(0, "/workspace/ant_pedal")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from sim_machine import PM, run, place_of, NB

SEED = 1000; FPS = 30
segs = [(0, 1100, 1.5), (1100, 3600, 8), (3600, 4000, 3), (4000, 5200, 1.5), (5200, 8000, 12)]
ticks = []
for a, b, st in segs:
    x = a
    while x < b: ticks.append(int(round(x))); x += st
ticks = sorted(set(ticks + [7999]))
want = set(ticks); frames = {}
def rec(t, d):
    if t in want: frames[t] = d
p = PM()
out = run(p, SEED, rec=rec)
zpl = out["zpl"]; T = p.T
print("frames", len(ticks), "duration %.1f s" % (len(ticks) / FPS))
def smooth(x, w): 
    c = np.cumsum(np.insert(x, 0, 0)); y = np.empty_like(x, float)
    for i in range(len(x)): y[i] = (c[i + 1] - c[max(0, i + 1 - w)]) / (i + 1 - max(0, i + 1 - w))
    return y
fp = smooth(out["frac_pedal"], 60); fd = smooth(out["food"], 100)
sp = np.cumsum(np.insert(out["syrup_prod"], 0, 0))
# события для подписей
fi = {t: i for i, t in enumerate(ticks)}
def first(cond, t0=0):
    for t in ticks:
        if t >= t0 and cond(t): return fi[t]
    return None
ev = []
ev.append((0, 110, "Муравейник-машина (АРХ 4): колония ищет, где еда и что её вызывает"))
i = first(lambda t: out["ystar"][t] >= 0); ev.append((i, 110, "Колония нашла еду: место записано в реестр кормёжки"))
i = first(lambda t: t >= 100 and frames[t]["probe_pl"] >= 0); ev.append((i, 100, "Разведчики пробуют случайные места (активные вмешательства)"))
i = first(lambda t: out["pedal_est"][t] == zpl[0]); ev.append((i, 130, "Колония нашла педаль: «стоишь здесь — еда там» (корреляция значима)"))
ev.append((fi[4000], 150, "Педаль и кормушка поменялись местами!"))
i = first(lambda t: t > 4000 and out["ystar"][t] == zpl[0], 4000); ev.append((i, 110, "Колония заметила: еда теперь находится в другом месте"))
i = first(lambda t: t > 4000 and out["pedal_est"][t] == zpl[1], 4000); ev.append((i, 140, "Колония переучилась: новая педаль найдена"))
ev.append((len(ticks) - 150, 150, "Колония держит контингент на педали, сборщики носят сироп в гнездо"))
print([(ticks[a], b, c) for a, b, c in ev])

W, H = 1280, 720
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="#fbfaf6")
axm = fig.add_axes([15 / W, 20 / H, 680 / W, 680 / H]); L = 41
axm.set_xlim(-0.5, L - 0.5); axm.set_ylim(L - 0.5, -0.5); axm.set_xticks([]); axm.set_yticks([]); axm.set_facecolor("#efe6d2")
for sp_ in axm.spines.values(): sp_.set_color("#8a7a5a"); sp_.set_linewidth(2)
trail = axm.imshow(np.zeros((L, L, 4)), extent=(-0.5, L - 0.5, L - 0.5, -0.5), zorder=1, interpolation="bilinear")
zc = frames[ticks[0]]["zc"]
zrect = []; zlab = []
for k in range(2):
    r0, c0 = zc[k]
    zr = Rectangle((c0 - 2.5, r0 - 2.5), 5, 5, fc="none", ec="k", lw=2.5, zorder=2); axm.add_patch(zr); zrect.append(zr)
    zlab.append(axm.text(c0, r0 - 3.4, "", ha="center", va="bottom", fontsize=11, weight="bold", zorder=6))
glow = [Rectangle((zc[k][1] - 3, zc[k][0] - 3), 6, 6, fc="none", ec="none", zorder=1.5) for k in range(2)]
for g in glow: axm.add_patch(g)
drops = axm.scatter([], [], s=26, c="#f2b705", ec="#a77c00", lw=0.6, zorder=5)
nest_rc = (L // 2, L // 2)
axm.add_patch(plt.Circle((nest_rc[1], nest_rc[0]), 1.7, fc="#5b3a1a", ec="k", zorder=3)); axm.text(nest_rc[1], nest_rc[0] + 3.2, "гнездо", ha="center", va="top", fontsize=10, color="#3b2a14", weight="bold", zorder=6)
arrP, = axm.plot([], [], ls="--", color="#1f9d55", lw=2, alpha=0.7, zorder=2.5); arrF, = axm.plot([], [], ls="--", color="#2a6fdb", lw=2, alpha=0.6, zorder=2.5)
star, = axm.plot([], [], marker="*", color="gold", mec="k", ms=22, ls="", zorder=7)
lc = LineCollection([], linewidths=1.3, zorder=4); axm.add_collection(lc)
ants = axm.scatter(np.zeros(100), np.zeros(100), s=24, ec="white", lw=0.5, zorder=5)
banner = axm.text(L / 2 - 0.5, L - 3.0, "", ha="center", va="center", fontsize=14, weight="bold", color="white", zorder=9, linespacing=1.25,
                  bbox=dict(boxstyle="round,pad=0.5", fc="#222", ec="none", alpha=0.85))
# правая панель
fig.text(730 / W, 700 / H, "Муравейник-машина (АРХ 4)", fontsize=17, weight="bold", va="center", color="#222")
ttime = fig.text(1270 / W, 700 / H, "", fontsize=15, ha="right", va="center", family="monospace", color="#222")
tbel = fig.text(730 / W, 660 / H, "", fontsize=12.5, va="center", weight="bold")
tfood = fig.text(730 / W, 636 / H, "", fontsize=11, va="center", color="#333")
axh = fig.add_axes([735 / W, 405 / H, 200 / W, 200 / H]); axh.set_xticks([]); axh.set_yticks([])
cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#e4e4e4")
him = axh.imshow(np.full((9, 9), np.nan), vmin=-0.3, vmax=0.9, cmap=cmap, extent=(-2.5, 42.5, 42.5, -2.5), interpolation="nearest")
hz = [Rectangle((zc[k][1] - 2.5, zc[k][0] - 2.5), 5, 5, fill=False, ec="k", lw=1.8) for k in range(2)]
for r in hz: axh.add_patch(r)
hstar, = axh.plot([], [], marker="*", color="gold", mec="k", ms=14, ls=""); hf, = axh.plot([], [], "o", ms=9, mfc="none", mec="limegreen", mew=2.2, ls="")
axh.plot([20], [20], "k^", ms=5)
fig.text(735 / W, 612 / H, "карта корреляций: «стоят в месте → еда в кормушке»", fontsize=8.8, va="center", color="#333")
# легенда ролей
axl = fig.add_axes([950 / W, 405 / H, 320 / W, 200 / H]); axl.axis("off"); axl.set_xlim(0, 1); axl.set_ylim(0, 1)
roles = [("#e8731a", "несёт сироп в гнездо"), ("#1f9d55", "гарнизон педали"), ("#2a6fdb", "сборщики кормушки"), ("#c2185b", "разведчики / пробы"), ("#777777", "свободные")]
cnt_txt = []
for j, (c_, nm) in enumerate(roles):
    y = 0.90 - j * 0.155
    axl.scatter([0.04], [y], s=60, c=c_, ec="white"); axl.text(0.10, y, nm, va="center", fontsize=10.5)
    cnt_txt.append(axl.text(0.97, y, "", va="center", ha="right", fontsize=11, family="monospace"))
axl.text(0.0, 0.07, "оранжевое поле — след феромона еды;\nзолотая заливка — сироп у кормушки", fontsize=8.5, va="center", color="#444")
ax1 = fig.add_axes([770 / W, 245 / H, 490 / W, 110 / H]); ax2 = fig.add_axes([770 / W, 75 / H, 490 / W, 110 / H], sharex=ax1)
ax1.plot(np.arange(T), fp, color="#bbb", lw=0.8); ax2.plot(np.arange(T), fd, color="#bbb", lw=0.8)
l1, = ax1.plot([], [], color="#1f9d55", lw=1.8); l2, = ax2.plot([], [], color="#d2691e", lw=1.8)
for ax_, ttl in [(ax1, "доля колонии на педали"), (ax2, "еда в гнездо, за тик")]:
    ax_.axvline(4000, color="g", ls=":"); ax_.set_title(ttl, fontsize=10, loc="left", pad=3); ax_.grid(alpha=0.3); ax_.tick_params(labelsize=8)
ax1.set_ylim(0, 0.45); ax2.set_ylim(0, 3.2); ax1.set_xlim(0, T); plt.setp(ax1.get_xticklabels(), visible=False); ax2.set_xlabel("тики", fontsize=9, labelpad=1)
ax1.text(4050, 0.40, "реверсал", fontsize=8, color="g"); vl1 = ax1.axvline(0, color="k", lw=1); vl2 = ax2.axvline(0, color="k", lw=1)
rngv = np.random.default_rng(7)
offs = rngv.uniform(-2.1, 2.1, size=(100, 2))   # только для отображения: ячейки стоящих муравьёв «размазаны» по зоне
cols = {"carry": "#e8731a", "A": "#1f9d55", "H": "#2a6fdb", "P": "#c2185b", "free": "#777777"}
def zname(z): return "левая зона" if z == zpl[0] else "правая зона"
pipe = ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "medium", "-movflags", "+faststart", "mp4_tmp.mp4"], stdin=subprocess.PIPE)
for n, t in enumerate(ticks):
    d = frames[t]; pos = d["pos"]; st = d["state"]; kd = d["kind"]; cy = d["carry"]; pedal = d["pedal"]; feeder = 1 - pedal
    xy = np.stack([pos[:, 1], pos[:, 0]], 1).astype(float)
    stand = ((st == 2) | (st == 4))
    for i in np.where(stand)[0]:
        z = d["zone"][i]
        if z >= 0: xy[i] = [zc[z][1] + offs[i, 1], zc[z][0] + offs[i, 0]]
        else:
            r_, c_ = pos[i]; pl = place_of(r_, c_); xy[i] = [min(5 * (pl % NB), 40) + offs[i, 1] * 0.8, min(5 * (pl // NB), 40) + offs[i, 0] * 0.8]
    xy += rngv.normal(0, 0.10, xy.shape)
    role = np.where(cy, 0, np.where(kd == 1, 1, np.where(kd == 2, 2, np.where(kd == 3, 3, 4))))
    pal = [cols["carry"], cols["A"], cols["H"], cols["P"], cols["free"]]
    ccol = [pal[r] for r in role]
    ants.set_offsets(xy); ants.set_facecolor(ccol)
    hv = d["head"]; hv = hv / np.maximum(np.linalg.norm(hv, axis=1), 1e-9)[:, None]
    tail = xy - 0.9 * np.stack([hv[:, 1], hv[:, 0]], 1)
    lc.set_segments([[tail[i], xy[i]] for i in range(100) if not stand[i]]); lc.set_color([ccol[i] for i in range(100) if not stand[i]])
    Tf = d["Tfood"]; rgba = np.zeros((L, L, 4)); rgba[..., 0] = 0.93; rgba[..., 1] = 0.45; rgba[..., 2] = 0.08; rgba[..., 3] = np.clip(Tf / 5.0, 0, 0.6)
    trail.set_data(rgba)
    # зоны
    rate = (sp[min(T, t + 12)] - sp[max(0, t - 12)]) / (min(T, t + 12) - max(0, t - 12))
    for k in range(2):
        role_k = "педаль" if k == pedal else "кормушка"
        zrect[k].set_edgecolor("#1f9d55" if k == pedal else "#d4a017")
        zlab[k].set_text(("A · ПЕДАЛЬ" if k == pedal else "B · КОРМУШКА")); zlab[k].set_color("#1f9d55" if k == pedal else "#a77c00")
        if k == pedal:
            n_ = ((st == 2) | (st == 4)) & (d["zone"] == pedal); glow[k].set_facecolor((0.12, 0.62, 0.33, min(0.5, 0.035 * n_.sum()))); 
        else:
            glow[k].set_facecolor((0.95, 0.72, 0.02, min(0.65, 0.06 + 0.06 * d["syrup"])))
    nd = int(min(10, rate * 2)) if rate > 0 else 0
    if nd > 0:
        r0, c0 = zc[feeder]; dp = np.stack([c0 + rngv.uniform(-2, 2, nd), r0 + rngv.uniform(-2.2, 1.2, nd)], 1); drops.set_offsets(dp)
    else: drops.set_offsets(np.zeros((0, 2)))
    # убеждение
    pe = d["pedal_est"]; ys = d["ystar"]
    if pe >= 0:
        ok = (pe == zpl[pedal]); zi = 0 if pe == zpl[0] else 1
        tbel.set_text(f"Колония считает: педаль = {zname(pe)}  " + ("✓ верно" if ok else "✗ устарело")); tbel.set_color("#1f9d55" if ok else "#c0392b")
        rr, cc = zc[0 if pe == zpl[0] else 1]; star.set_data([cc], [rr - 5.6]); hstar.set_data([cc], [rr - 4.6]); arrP.set_data([nest_rc[1], cc], [nest_rc[0], rr])
    else:
        tbel.set_text("Колония пока не знает, где педаль"); tbel.set_color("#666"); star.set_data([], []); hstar.set_data([], []); arrP.set_data([], [])
    if ys >= 0:
        rr, cc = zc[0 if ys == zpl[0] else 1]; hf.set_data([cc], [rr]); arrF.set_data([nest_rc[1], cc], [nest_rc[0], rr]); tfood.set_text(f"еда найдена: {zname(ys)}  ·  сборщиков в команде {int(round(d['n_h']))}")
    else:
        hf.set_data([], []); arrF.set_data([], []); tfood.set_text("еда пока не найдена")
    best, tested, thr = d["cur_map"]
    him.set_data(np.where(tested, best, np.nan).reshape(9, 9))
    for k in range(2): hz[k].set_linestyle("-" if k == pedal else "--")
    ttime.set_text(f"тик {t:4d}")
    cnt = [int((cy).sum()), int((kd == 1).sum()), int(((kd == 2) & ~cy).sum()), int((kd == 3).sum()), int(((kd == -1) & ~cy).sum())]
    for tx, c_ in zip(cnt_txt, cnt): tx.set_text(str(c_))
    l1.set_data(np.arange(t + 1), fp[:t + 1]); l2.set_data(np.arange(t + 1), fd[:t + 1]); vl1.set_xdata([t, t]); vl2.set_xdata([t, t])
    txt = ""
    for a_, dur, s_ in ev:
        if a_ is not None and a_ <= n < a_ + dur: txt = s_
    banner.set_text(textwrap.fill(txt, 46)); banner.set_visible(bool(txt))
    fig.canvas.draw(); pipe.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    if n % 300 == 0: print(n, flush=True)
    if n in (200, 560, 1200, 1500, 1750, 2100): plt.imsave(f"/tmp/frame_{n}.png", np.asarray(fig.canvas.buffer_rgba()))
pipe.stdin.close(); pipe.wait()
import os; os.replace("mp4_tmp.mp4", "ants_arch4.mp4")
