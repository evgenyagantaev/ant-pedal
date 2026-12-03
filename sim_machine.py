"""АРХ 4: «муравейник-машина». Тот же мир, что в sim.py (поле 41x41, гнездо в центре, зоны-квадраты 5x5, c_syrup, p_leave, феромон еды…),
но у колонии есть явные органы:
  (1) РЕЕСТР КОРМЁЖКИ: возвращающийся носильщик сдаёт в гнезде «место и момент, где взял сироп» -> карта еды по местам;
  (2) ДИСПЕТЧЕР: нужное число муравьёв отправляется в заданное место (рекрутинг «вектором на цель»), там стоят, пока их не отзовут;
  (3) КОРРЕЛЯТОР: по оккупации мест (сколько муравьёв стоит в каждом месте, камера Левина) и по доходу еды в месте-кормушке
      считается лаговая кросс-корреляция; значимость — перестановочная (циклический сдвиг ряда еды);
      найденное место «стоя здесь, получаешь еду там» получает контингент, а кормушка — сборщиков;
  (4) ПРОБЫ + ДИЗЕР: чтобы корреляция была причинной, а не наблюдательной, колония сама случайно меняет число муравьёв в местах
      (случайные пробные отправки + случайная модуляция контингента на найденной педали).
Места — блоки 5x5 (сетка сдвинута так, что блок совпадает с зоной); дальше «место» = индекс блока."""
import numpy as np
from dataclasses import dataclass
from sim import P, D, Dn, diffuse

@dataclass
class PM(P):
    arch: int = 20
    delay: int = 0               # задержка капанья сиропа (тиков)
    decoys: int = 0              # число зон-приманок (вверх/вниз от гнезда, ничего не делают)
    decoy_dist: int = 10
    # --- машина ---
    bin: int = 10                # тиков в корзине наблюдений
    K: int = 120                 # окно корреляции, корзин
    Lm: int = 8                  # максимальный лаг, корзин
    hp: int = 13                 # окно высокочастотного фильтра (вычитание скользящего среднего), корзин
    ev_tau: float = 6.0          # накопление свидетельств, проверок
    ev_on: float = 0.05
    ev_off: float = -0.1
    W_rep: int = 60              # тиков, через сколько данные корзины считаются «дошедшими» (отчёты носильщиков)
    tau_reg: float = 300.0       # забывание реестра еды
    n_shift: int = 60            # число циклических сдвигов в нулевом распределении
    alpha_sig: float = 0.995
    M_frac: float = 0.85         # доля колонии под управлением диспетчера
    n_h0: float = 40.0
    q_ref: float = 4.0
    k_h: float = 0.3             # усиление регулятора числа сборщиков (очередь слишком длинная -> меньше сборщиков)
    k_up: float = 1.5            # усиление, когда очереди нет (сироп лежит -> больше сборщиков)
    n_probe: int = 12            # размер пробы при поиске
    n_probe_known: int = 8
    T_probe: int = 100
    gap_known: int = 500         # пауза между пробами, когда педаль уже известна
    eps_rand: float = 0.15       # доля проб в случайное место (не только в известные «места стоянки»)
    dither: float = 0.5          # относительная глубина случайной модуляции контингента педали
    T_dither: int = 80
    rec_rate: int = 5            # муравьёв в тик, которых можно завербовать
    wait_max: int = 60           # сколько сборщик ждёт сироп, потом уходит
    fail_drop: int = 8           # столько неудачных проверок подряд — педаль «забыта»
    probes: bool = True
    dither_on: bool = True
    # --- адаптивное исследование (АРХ 4a/4b); по умолчанию выключено, поведение АРХ 4 не меняется ---
    adapt: int = 0               # 0: как раньше; 1 = 4a (затухающий дизер/пробы); 2 = 4b (4a + гистерезис убеждения + сброс по сюрпризу)
    conf_hi: float = 0.25        # запас значимости ev, при котором уверенность = 1
    dither_floor: float = 0.1    # доля исходной амплитуды дизера, остающаяся при полной уверенности
    probe_slow: float = 4.0      # во сколько раз реже пробы при полной уверенности: gap = gap_known*(1+probe_slow*conf)
    decay: bool = True           # False: не затухать дизер/пробы (абляция: 4b только с гистерезисом и сюрпризом)
    hyst_n: int = 24             # 4b: убеждение снимается после стольких подряд незначимых проверок (по 50 тиков)
    sur_frac: float = 0.35       # 4b: сюрприз, если доход еды < sur_frac * ожидаемого по текущей оккупации педали
    sur_n: int = 6               # ...столько проверок подряд (по 10 тиков)
    sur_tau_f: float = 40.0      # быстрое среднее, тиков
    sur_tau_s: float = 400.0     # медленное (опорное) среднее, тиков
    hyst_pause_occ: float = 4.0  # 4b: пока на педали в среднем меньше стольких муравьёв (вахту съели сборщики), «нет свидетельств» не считается «свидетельством против»
    nh_frac: float = 1.0         # потолок числа сборщиков в долях M (1.0 = как в АРХ 4; 4c: меньше, чтобы вахту не съедали)
    sur_age: int = 400           # сюрприз разрешён, когда убеждение держится не меньше стольких тиков
    # --- регулятор сборщиков (АРХ 4c); по умолчанию всё как в АРХ 4 ---
    q_tau: float = 20.0          # сглаживание очереди у кормушки, тиков
    deadband: float = 0.0        # мёртвая зона по ошибке очереди
    garr_res: float = 0.0        # >0: гарантированная вахта = garr_res*N (не зависит от числа сборщиков), иначе вахта = M - n_h - пробы; <0: авто-раздел пула: вахта = пул/(1+r), r = c_hat*T_цикла (сколько сборщиков нужно на одного вахтёра)
    garr_first: bool = False     # вербовать вахту раньше сборщиков
    reg_ff: bool = False         # упреждающая (feedforward) оценка числа сборщиков: n_ff = c_hat * вахта * T_цикла; очередь — медленная поправка I
    ff_gain: float = 1.0
    ki: float = 0.1              # усиление интегральной поправки на очереди (за 10 тиков на единицу ошибки), при reg_ff
    i_max: float = 15.0          # предел поправки (анти-windup: при насыщении интегрирование стоит)
    nh_fixed: float = 0.0        # диагностика: >0 — число сборщиков заморожено (разомкнутый контур)
    dead_t: int = 0              # тест «мёртвая педаль»: в этот момент ...
    dead_mode: int = 0           # 1: педаль перестаёт работать совсем; 2: роль педали переходит в зону-приманку №2 (нужен decoys>=1)

NB = 9
def place_of(r, c): return ((r + 2) // 5) * NB + (c + 2) // 5
def place_center(i): return np.array([min(5 * (i // NB), 40), min(5 * (i % NB), 40)])

def uniform_filter1d(x, w, axis=0, mode="nearest"):
    """скользящее среднее с «приклеиванием» краёв (замена scipy.ndimage)"""
    x = np.moveaxis(np.asarray(x, float), axis, 0); h = w // 2
    xp = np.concatenate([np.repeat(x[:1], h, 0), x, np.repeat(x[-1:], w - 1 - h, 0)], 0)
    cs = np.cumsum(np.concatenate([np.zeros_like(xp[:1]), xp], 0), 0)
    return np.moveaxis((cs[w:] - cs[:-w]) / w, 0, axis)

def corr_scan(X, f, Lm):
    """X: (K,P) оккупация, f: (K,) еда. C[l,p] = corr(X[b-l,p], f[b]) — оккупация РАНЬШЕ еды на l корзин."""
    K = len(f); Pn = X.shape[1]; C = np.zeros((Lm + 1, Pn))
    for l in range(Lm + 1):
        x = X[:K - l]; y = f[l:]
        xc = x - x.mean(0); yc = y - y.mean()
        den = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
        C[l] = np.where(den > 1e-9, (xc * yc[:, None]).sum(0) / np.maximum(den, 1e-9), 0.0)
    return C

def run(p: PM, seed: int, rec=None):
    """rec(t, dict) — необязательный наблюдатель состояния для анимации (на ход симуляции не влияет)"""
    rng = np.random.default_rng(seed)
    N, L = p.N, p.L
    Pn = NB * NB
    nest = np.array([L // 2, L // 2]); nest_pl = place_of(*nest)
    zc = [[L // 2, L // 2 - p.zone_dist], [L // 2, L // 2 + p.zone_dist]]
    for k in range(p.decoys):
        zc.append([L // 2 + (-1) ** k * p.decoy_dist, L // 2])
    zc = np.array(zc)
    zone_map = -np.ones((L, L), int)
    for k, (r0, c0) in enumerate(zc):
        zone_map[r0 - p.zone_r:r0 + p.zone_r + 1, c0 - p.zone_r:c0 + p.zone_r + 1] = k
    zpl = [place_of(*z) for z in zc]
    pedal = 0
    pos = np.tile(nest, (N, 1)); head = rng.normal(size=(N, 2)); head /= np.linalg.norm(head, axis=1)[:, None]
    state = np.zeros(N, int)       # 0 свободный, 1 домой, 2 стоит (сам), 3 идёт на задание, 4 стоит на задании
    zone = -np.ones(N, int); carry = np.zeros(N, bool)
    kind = -np.ones(N, int); tpl = -np.ones(N, int)      # задание: 1 педаль, 2 сбор, 3 проба
    held_t = np.zeros(N, int); pick_pl = -np.ones(N, int); pick_t = np.zeros(N, int)
    Tfood = np.zeros((L, L))
    S = 0.0; Sb = 0.0; syrup = 0.0
    pipe = np.zeros(p.T + p.delay + 2)
    nbins = p.T // p.bin + 2
    occ_bins = np.zeros((nbins, Pn)); food_bins = np.zeros((nbins, Pn)); occ_acc = np.zeros(Pn)
    reg = np.zeros(Pn); dwell = np.zeros(Pn)
    regd = np.exp(-1.0 / p.tau_reg)
    # мозг
    flip_t = 0; ystar = -1; pedal_est = -1; fails = 0; lag_est = 0; beta_est = 0.0
    n_h = p.n_h0; qema = 0.0; ev = np.zeros(Pn)
    qn_cur = 0; dc = 20.0; n_ff = 0.0; I_term = 0.0; ff_on = False; dem_A_last = 0.0; c_hat = 0.1; A0s = 0.30
    probe_pl = -1; probe_end = 0; probe_next = 0; probe_n = 0
    dith = 1.0; dith_next = 0; dith_amp_cur = 0.0
    pedal_dead = False; conf = 0.0; sur_cnt = 0; fail_cnt = 0; ped_since = 0; n_sur = 0
    x_f = x_s = f_f = f_s = 0.0; delivered_y = 0
    sur_events = []
    keys = ["frac_pedal", "frac_feeder", "food", "S", "syrup_prod", "frac_left", "frac_right", "n_A", "n_H", "n_P", "n_free", "pedal_est", "ystar", "n_h_target", "lag_est", "beta_est", "frac_decoy", "conf", "dith_amp", "sur_flag", "x_f", "f_f", "x_s", "f_s", "qema", "qn", "n_ff", "dem_A"]
    out = {k: np.zeros(p.T) for k in keys}
    maps = []   # (t, best[P], thr, ystar, pedal_est)
    ed = np.exp(-1.0 / p.tau_e)
    cur_map = (np.zeros(Pn), np.zeros(Pn, bool), 0.0)

    def release(idx):
        state[idx] = 0; kind[idx] = -1; tpl[idx] = -1; zone[idx] = -1
        h = rng.normal(size=(len(idx), 2)); head[idx] = h / np.linalg.norm(h, axis=1)[:, None]

    for t in range(p.T):
        if p.t_rev and t == p.t_rev: pedal = 1 - pedal
        if p.dead_t and t == p.dead_t:
            if p.dead_mode == 1: pedal_dead = True
            elif p.dead_mode == 2: pedal = 2
        feeder = 1 - pedal if pedal < 2 else 1
        # ---------- сироп
        stand = (state == 2) | (state == 4)
        npedal = int((stand & (zone == pedal)).sum())
        prod = rng.poisson(p.control_rate) if p.control else (0 if pedal_dead else p.c_syrup * npedal)
        out["syrup_prod"][t] = prod
        pipe[t + p.delay] += prod
        syrup = min(syrup * (1 - p.syrup_decay) + pipe[t], p.syrup_cap)
        # самостоятельно стоящие
        st = np.where(state == 2)[0]
        # кормёжка
        st = np.where(((state == 2) | (state == 4)) & (zone == feeder) & (~carry))[0]
        if len(st) and syrup >= 1:
            n_take = min(len(st), int(syrup))
            tk = rng.choice(st, n_take, replace=False)
            carry[tk] = True; state[tk] = 1; syrup -= n_take
            pick_pl[tk] = [place_of(*pos[i]) for i in tk]; pick_t[tk] = t
            zone[tk] = -1
            nk = tk[kind[tk] != 2]; kind[nk] = -1; tpl[nk] = -1   # сборщики остаются в команде, пока их не отзовут
        st = np.where(state == 2)[0]
        leave = st[rng.random(len(st)) < p.p_leave]
        state[leave] = 1; zone[leave] = -1
        # ---------- движение
        mv = np.where((state == 0) | (state == 1) | (state == 3))[0]
        if len(mv):
            to_nest = nest - pos[mv]
            tgt_cells = np.array([place_center(i) if i >= 0 else nest for i in tpl[mv]])
            to_tgt = tgt_cells - pos[mv]
            goal = np.where((state[mv] == 3)[:, None], to_tgt, to_nest)
            dist = np.linalg.norm(goal, axis=1)
            u = np.where((state[mv] >= 1)[:, None], goal / np.maximum(dist, 1e-9)[:, None], head[mv])
            kappa = np.where(state[mv] >= 1, p.kh, p.kp)
            w = np.exp(kappa[:, None] * (u @ Dn.T))
            nbr = pos[mv][:, None, :] + D[None]
            ok = (nbr[..., 0] >= 0) & (nbr[..., 0] < L) & (nbr[..., 1] >= 0) & (nbr[..., 1] < L)
            nr = np.clip(nbr[..., 0], 0, L - 1); nc = np.clip(nbr[..., 1], 0, L - 1)
            ph = np.maximum(1 + p.gamma * Tfood[nr, nc], 0.05)
            w = w * np.where((state[mv] == 0)[:, None], ph, 1.0) * ok
            w /= w.sum(1)[:, None]
            ch = (rng.random(len(mv))[:, None] > np.cumsum(w, 1)).sum(1).clip(0, 7)
            pos[mv] = nbr[np.arange(len(mv)), ch]; head[mv] = Dn[ch]
        # ---------- прибытия
        arr = np.where((state == 1) & (pos == nest).all(1))[0]
        delivered = int(carry[arr].sum())
        for i in arr[carry[arr]]:             # отчёт носильщика: где и когда взял
            dc += ((t - pick_t[i]) - dc) / 20.0
            b = pick_t[i] // p.bin
            food_bins[b, pick_pl[i]] += 1; reg[pick_pl[i]] += 1
            if pick_pl[i] == ystar: delivered_y += 1
        carry[arr] = False; state[arr] = 0
        tm = arr[kind[arr] == 2]; state[tm] = 3
        h = rng.normal(size=(len(arr), 2)); head[arr] = h / np.linalg.norm(h, axis=1)[:, None]
        sr = np.where(state == 0)[0]
        zid = zone_map[pos[sr, 0], pos[sr, 1]]; inz = sr[zid >= 0]
        state[inz] = 2; zone[inz] = zone_map[pos[inz, 0], pos[inz, 1]]; kind[inz] = -1; tpl[inz] = -1
        # дошедшие до цели
        en = np.where(state == 3)[0]
        if len(en):
            pls = place_of(pos[en, 0], pos[en, 1]); arrv = en[pls == tpl[en]]
            state[arrv] = 4; zone[arrv] = zone_map[pos[arrv, 0], pos[arrv, 1]]; held_t[arrv] = t
        # ---------- сытость (как в sim.py; для сопоставимости)
        S = S * (1 - p.delta) + p.alpha * delivered
        # ---------- феромон
        home = np.where(state == 1)[0]; hc = home[carry[home]]
        np.add.at(Tfood, (pos[hc, 0], pos[hc, 1]), p.q_food)
        Tfood *= (1 - p.evap); Tfood[:] = diffuse(Tfood, p.diff); np.clip(Tfood, 0, p.Tmax, out=Tfood)
        # ---------- наблюдения колонии
        stat = np.where((state == 2) | (state == 4))[0]
        cur_occ = np.zeros(Pn)
        if len(stat):
            pl = place_of(pos[stat, 0], pos[stat, 1])
            cur_occ = np.bincount(pl, minlength=Pn).astype(float)
            np.add.at(occ_acc, pl, 1)
            ns = state[stat] == 2
            np.add.at(dwell, pl[ns], 1)
        reg *= regd
        if (t + 1) % p.bin == 0:
            occ_bins[t // p.bin] = occ_acc / p.bin; occ_acc[:] = 0
        # очередь у кормушки
        if ystar >= 0:
            qn = int(((kind == 2) & (state == 4) & (tpl == ystar) & (t - held_t > 3)).sum())   # реально ждущие сироп
            qema += (qn - qema) / p.q_tau; qn_cur = qn
        # ---------- мозг (каждые 10 тиков корреляции — каждые 50)
        if t % 50 == 0 and t >= p.W_rep + p.K // 4 * p.bin:
            ystar_new = int(np.argmax(reg)) if reg.max() > 0.02 else -1
            if ystar_new != ystar:
                ystar = ystar_new; ev[:] = 0; flip_t = t; probe_next = min(probe_next, t + 20)   # кормушка «переехала»: старые данные не годятся
            if pedal_est == ystar: pedal_est = -1
            if ystar >= 0:
                b_end = (t - p.W_rep) // p.bin     # корзины < b_end дошли
                b0 = max(0, b_end - p.K, flip_t // p.bin + 1)
                if b_end - b0 >= max(30, 2 * p.Lm + 14):
                    X = occ_bins[b0:b_end].copy(); f = food_bins[b0:b_end, ystar].copy()
                    X[:, ystar] = 0
                    X = X - uniform_filter1d(X, p.hp, axis=0, mode="nearest"); f = f - uniform_filter1d(f, p.hp, mode="nearest")
                    C = corr_scan(X, f, p.Lm)
                    best = C.max(0); lagb = C.argmax(0)
                    nm = np.zeros(p.n_shift); K_ = len(f)
                    for j in range(p.n_shift):
                        s_ = rng.integers(p.Lm + 5, K_ - p.Lm - 5)
                        nm[j] = corr_scan(X, np.roll(f, s_), p.Lm).max()
                    thr = max(np.quantile(nm, p.alpha_sig), 0.15)
                    # накопление свидетельств по месту
                    ev = ev + ((best - thr) - ev) / p.ev_tau
                    pstar = int(np.argmax(ev))
                    if pedal_est < 0:
                        if ev[pstar] > p.ev_on: pedal_est = pstar
                    else:
                        if ev[pstar] > ev[pedal_est] + 0.05 and ev[pstar] > p.ev_on: pedal_est = pstar
                        elif p.adapt < 2 and ev[pedal_est] < p.ev_off: pedal_est = -1
                        elif p.adapt >= 2:
                            # гистерезис: незначимость должна длиться hyst_n проверок подряд
                            informative = occ_bins[max(b_end - 20, 0):b_end, pedal_est].mean() >= p.hyst_pause_occ
                            if informative: fail_cnt = fail_cnt + 1 if best[pedal_est] < thr else 0
                            if fail_cnt >= p.hyst_n: pedal_est = -1
                    if pedal_est < 0: fail_cnt = 0
                    if pedal_est >= 0:
                        lag_est = int(lagb[pedal_est]); pe = pedal_est
                        x = X[:K_ - lag_est, pe]; y = f[lag_est:]
                        beta_est = float(np.cov(x, y)[0, 1] / max(x.var(), 1e-9)) / p.bin
                    cur_map = (best.copy(), X.std(0) > 1e-6, thr)
                    if t % 100 == 0: maps.append((t, best.copy(), thr, ystar, pedal_est, lagb.copy(), C.copy(), X.std(0) > 1e-6))
        # ---------- уверенность, ожидание дохода, сюрприз (только adapt>0 влияет на поведение)
        if pedal_est >= 0 and ystar >= 0:
            if ped_since == 0: ped_since = t
            conf = float(np.clip(ev[pedal_est] / p.conf_hi, 0, 1))
        else:
            ped_since = 0; conf = 0.0; sur_cnt = 0; x_f = x_s = f_f = f_s = 0.0
        if pedal_est >= 0 and ystar >= 0:
            xs_now = float(cur_occ[pedal_est])
            if x_s == 0.0 and f_s == 0.0: x_f = x_s = xs_now; f_f = f_s = float(delivered_y)
            x_f += (xs_now - x_f) / p.sur_tau_f; x_s += (xs_now - x_s) / p.sur_tau_s
            f_f += (delivered_y - f_f) / p.sur_tau_f; f_s += (delivered_y - f_s) / p.sur_tau_s
            if p.adapt >= 2 and t % 10 == 0:
                pred = f_s * (x_f / max(x_s, 1e-9))
                bad = (t - ped_since >= p.sur_age) and (f_s > 0.15) and (x_f > 0.4 * x_s) and (f_f < p.sur_frac * pred)
                sur_cnt = sur_cnt + 1 if bad else 0
                if sur_cnt >= p.sur_n:
                    # сюрприз: еда не идёт, хотя вахта на месте -> убеждение сброшено, данные до этого момента не годятся
                    out["sur_flag"][t] = 1; sur_events.append(t); n_sur += 1
                    pedal_est = -1; ev[:] = 0; flip_t = t; fail_cnt = 0; sur_cnt = 0; conf = 0.0
                    probe_next = min(probe_next, t + 20)
        delivered_y = 0
        # ---------- проба и дизер
        sites = [i for i in range(Pn) if dwell[i] >= 20]
        if p.probes:
            if t >= probe_end and t >= probe_next and t >= 100:
                cand = [i for i in sites if i != ystar and i != pedal_est]
                if rng.random() < p.eps_rand or not cand:
                    cand = [i for i in range(Pn) if i != ystar and i != pedal_est and i != nest_pl]
                probe_pl = int(rng.choice(cand)); probe_end = t + p.T_probe
                ca = conf if (p.adapt and p.decay) else 0.0
                probe_n = max(2, int(round(p.n_probe_known * (1 - 0.5 * ca)))) if pedal_est >= 0 else p.n_probe
                probe_next = probe_end + (int(p.gap_known * (1 + p.probe_slow * ca)) if pedal_est >= 0 else 0) + int(rng.integers(0, 30))
            if t >= probe_end: probe_pl = -1
        if t >= dith_next:
            amp = p.dither * (p.dither_floor + (1 - p.dither_floor) * (1 - conf)) if (p.adapt and p.decay) else p.dither
            dith = 1.0 + (amp * rng.choice([-1.0, 1.0]) if (p.dither_on and pedal_est >= 0) else 0.0)
            dith_amp_cur = amp if (p.dither_on and pedal_est >= 0) else 0.0
            dith_next = t + p.T_dither + int(rng.integers(0, p.T_dither // 2))
        # ---------- диспетчер: потребности
        M = p.M_frac * N
        nh_cap = M * p.nh_frac
        if p.garr_res > 0: A0s = p.garr_res
        elif p.garr_res < 0 and pedal_est < 0: A0s = 0.30
        if p.garr_res != 0: nh_cap = min(nh_cap, 0.95 * N - A0s * N)
        if ystar >= 0:
            if t % 10 == 0:
                e_q = p.q_ref - qema
                if abs(e_q) < p.deadband: e_q = 0.0
                else: e_q -= np.sign(e_q) * p.deadband
                use_ff = p.reg_ff and pedal_est >= 0 and f_s > 0.05 and x_s > 1.0
                if use_ff:
                    c_hat = float(np.clip(f_s / x_s, 0.02, 0.2))
                    n_ff = p.ff_gain * c_hat * dem_A_last * (2 * dc + 4)
                    if p.garr_res < 0:
                        r_ = p.ff_gain * c_hat * (2 * dc + 4)
                        A_t = float(np.clip((0.95 * N - 8) / (1 + r_) / N, 0.12, 0.5))
                        A0s += (A_t - A0s) / 5.0
                        nh_cap = min(M * p.nh_frac, 0.95 * N - A0s * N)
                    if not ff_on: I_term = n_h - n_ff; ff_on = True        # безударное включение
                    cmd = n_ff + I_term
                    if 0 < cmd < nh_cap or (cmd <= 0 and e_q < 0) or (cmd >= nh_cap and e_q > 0):   # анти-windup: в насыщении интегрируем только «обратно»
                        I_term = float(np.clip(I_term + p.ki * np.clip(e_q, -10, 4), -p.i_max, p.i_max))
                    n_h = float(np.clip(n_ff + I_term, 0, nh_cap))
                else:
                    ff_on = False; n_ff = 0.0
                    n_h = float(np.clip(n_h + (p.k_up if e_q > 0 else p.k_h) * np.clip(e_q, -10, 4), 0, nh_cap))
                if p.nh_fixed > 0: n_h = p.nh_fixed
        dem = {}
        npr = probe_n if probe_pl >= 0 else 0
        if ystar >= 0: dem[(2, ystar)] = int(round(n_h))
        if pedal_est >= 0 and ystar >= 0:
            baseA = max(M - n_h - npr, 0) if p.garr_res == 0 else (p.garr_res if p.garr_res > 0 else A0s) * N
            dem[(1, pedal_est)] = int(max(0, min(round(baseA * dith), 0.95 * N - n_h - npr)))
            dem_A_last = float(dem[(1, pedal_est)])
        else: dem_A_last = 0.0
        if probe_pl >= 0 and probe_pl != ystar and probe_pl != pedal_est: dem[(3, probe_pl)] = npr
        # отзыв лишних и ненужных
        asg = np.where(kind >= 0)[0]
        cur = {}
        for i in asg: cur.setdefault((kind[i], tpl[i]), []).append(i)
        for key, lst in cur.items():
            ex = len(lst) - dem.get(key, 0)
            if ex > 0:
                lst = np.array(lst); en_ = lst[state[lst] == 3]; hd = lst[state[lst] == 4]
                order = np.concatenate([rng.permutation(en_), rng.permutation(hd)])
                release(order[:ex])
        # сборщики, прождавшие зря
        hw = np.where((kind == 2) & (state == 4) & (t - held_t > p.wait_max))[0]
        if len(hw): release(hw)
        # вербовка недостающих
        cnt = {k: 0 for k in dem}
        for i in np.where(kind >= 0)[0]:
            if (kind[i], tpl[i]) in cnt: cnt[(kind[i], tpl[i])] += 1
        budget = p.rec_rate
        for key in sorted(dem, key=(lambda k: k[0] != 1) if p.garr_first else (lambda k: k[0] != 2)):   # сначала сбор (или вахта, если garr_first)
            deficit = dem[key] - cnt[key]
            if deficit <= 0 or budget <= 0: continue
            free = np.where((state == 0) & (kind == -1))[0]
            if len(free) == 0: break
            free = free[np.argsort(np.linalg.norm(pos[free] - nest, axis=1))]
            take = free[:min(deficit, budget)]
            kind[take] = key[0]; tpl[take] = key[1]; state[take] = 3; budget -= len(take)
        # ---------- метрики
        stand = (state == 2) | (state == 4)
        out["frac_pedal"][t] = (stand & (zone == pedal)).sum() / N
        out["frac_feeder"][t] = (stand & (zone == feeder)).sum() / N
        out["frac_left"][t] = (stand & (zone == 0)).sum() / N; out["frac_right"][t] = (stand & (zone == 1)).sum() / N
        out["frac_decoy"][t] = (stand & (zone >= 2)).sum() / N
        out["food"][t] = delivered; out["S"][t] = S
        out["n_A"][t] = ((kind == 1)).sum(); out["n_H"][t] = ((kind == 2)).sum(); out["n_P"][t] = ((kind == 3)).sum()
        out["n_free"][t] = ((kind == -1) & (state == 0)).sum()
        out["pedal_est"][t] = pedal_est; out["ystar"][t] = ystar; out["n_h_target"][t] = n_h
        out["lag_est"][t] = lag_est; out["beta_est"][t] = beta_est
        out["qema"][t] = qema; out["qn"][t] = qn_cur; out["n_ff"][t] = n_ff; out["dem_A"][t] = dem_A_last
        out["conf"][t] = conf; out["dith_amp"][t] = dith_amp_cur
        out["x_f"][t] = x_f; out["f_f"][t] = f_f; out["x_s"][t] = x_s; out["f_s"][t] = f_s
        if rec is not None:
            rec(t, dict(pos=pos.copy(), head=head.copy(), state=state.copy(), kind=kind.copy(), carry=carry.copy(), zone=zone.copy(), Tfood=Tfood.copy(),
                        pedal=pedal, syrup=syrup, prod=prod, delivered=delivered, zc=zc, pedal_est=pedal_est, ystar=ystar, cur_map=cur_map, probe_pl=probe_pl, n_h=n_h, dith=dith))
    out["maps"] = maps; out["zpl"] = zpl; out["sur_events"] = sur_events
    return out
