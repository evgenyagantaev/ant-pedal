"""МИР БЕЗ ОСТАНОВОК (АРХ 4b/4c в новом мире).
Отличия от sim_machine.py (старый мир остаётся там без изменений):
  * никто нигде сам не останавливается — свободные муравьи всё время идут (случайное блуждание + феромон еды),
    вылазка кончается возвратом в гнездо с вероятностью p_home за тик;
  * сироп капает пропорционально числу муравьёв НА КЛЕТКАХ ПЕДАЛИ в этот тик (идущих в том числе);
  * сироп с кормушки берёт любой не несущий муравей, проходящий по её клеткам; ожидание у кормушки — переключатель
    feeder_wait: True — сборщик бродит внутри блока-кормушки до wait_max тиков, ждёт сироп; False — только проходит (wait_pass тиков) и уходит;
  * «вахта» и пробы не стоят, а патрулируют: случайное блуждание, запертое внутри целевого блока 5×5; через T_duty тиков
    муравей уходит в гнездо отчитаться и возвращается (смена караула);
  * датчики колонии: реестр еды (как раньше) + посещения блоков:
      sensor="camera" — идеальная «камера»: каждый тик знает, сколько (учитываемых) муравьёв в каждом из 81 блока;
      sensor="trace"  — биологичнее: каждый муравей помнит последние H тиков своего пути (какой блок и когда),
                        и сдаёт эту память, когда возвращается в гнездо; колония видит только сданное;
    vis_class="noncarrier" — несущие сироп и сборщики не учитываются (иначе тропа гнездо↔кормушка коррелирует с едой тривиально);
    vis_class="rule3" (по умолчанию) — везде считаются только свободные муравьи; вахта и пробы — только пока они внутри своего целевого блока
                      (путь туда и обратно не в счёт); сборщики и несущие — нигде;
    vis_class="noncarrier" — прежнее правило (без несущих и сборщиков; вахта и пробы считаются и по пути);
    vis_class="all" — учитываются все (для демонстрации конфаунда тропы)."""
import numpy as np
from dataclasses import dataclass
from sim import D, Dn, diffuse
from sim_machine import PM, NB, place_of, place_center, uniform_filter1d, corr_scan

@dataclass
class PW(PM):
    p_home: float = 0.01          # вероятность закончить вылазку за тик
    feeder_wait: bool = True
    wait_pass: int = 3
    duty_jit: int = 50            # разброс длительности смены (тиков); большой разброс — смены не синхронны
    T_duty: int = 150             # смена вахтёра/пробника, тиков (+ случайно до 50)
    sensor: str = "camera"
    vis_class: str = "rule3"   # "noncarrier": без несущих и без сборщиков; "nocarry": без несущих; "all": все
    H: int = 200                  # длина памяти пути муравья (sensor="trace")
    W_rep_trace: int = 220        # через сколько тиков корзина считается «сданной» при sensor="trace"
    patrol_kp: float = 0.5        # персистентность хода внутри блока
    # --- АРХ 5A.1: sensor="path" — коррелятор БЕЗ камеры; видит только отчёты муравьёв, вернувшихся в гнездо ---
    path_norm: str = "cov"        # "none": сырые отчёты; "share": доля отчётного времени; "cov": деление на долю отчитавшихся (вход «ворот» гнезда)
    cov_min: float = 0.8          # блоки времени, где отчиталось меньше этой доли, коррелятор не использует (норм. "cov"/"share")
    clk_sigma: float = 0.0        # ошибка собственных часов муравья: возраст визита a сообщается как a*(1+N(0,sigma))
    path_mem: int = 0             # длина памяти пути, тиков (0 — взять H)
    # --- АРХ 5A.2: decision="contrast" — без перестановочного теста и без хранимых рядов: счётчики контраста по блокам + кворум ---
    decision: str = "perm"        # "perm" — коррелятор 4c/5A.1; "contrast" — контраст + кворум (5A.2)
    tau_c: float = 400.0          # забывание счётчиков контраста (тиков)
    lag_a: int = 0                # окно «еда после визита»: от lag_a до lag_b тиков после визита
    lag_b: int = 15
    M_mat: int = 25               # сколько тиков ждать, пока еда из окна дойдёт до гнезда (носильщики возвращаются)
    k0: float = 20.0              # «псевдо-экспозиция» (усадка к нулю: блоки с малым числом визитов не дают контраст)
    f_min: float = 0.0            # минимум накопленной «еды в окнах» во всей колонии, чтобы вообще считать контраст
    reset_flip: bool = True       # при смене найденной кормушки обнулять счётчики контраста
    a_min: float = 20.0           # блок считается «имеющим данные», если накопленная экспозиция не меньше
    beta: float = 1.0             # сила смещения: вероятность отправиться в блок = min(p_max, beta * относительный контраст)
    p_max: float = 0.5
    bias_belief: float = 1.0      # во сколько раз смещение слабее, пока педаль уже «принята» (1 — не слабее)
    T_dwell: int = 60             # сколько тиков муравей-разведчик патрулирует выбранный блок (+ до 40 случайно)
    q_quorum: int = 5             # кворум: столько муравьёв (по правилу подсчёта) одновременно в блоке
    T_q: int = 20                 # ...подряд столько тиков (устойчивый кворум)
    tau_q: float = 300.0          # забывание сообщений о кворуме в гнезде
    q_on: float = 1.0             # принять блок за педаль, когда накопленных сообщений о кворуме не меньше
    q_off: float = 0.3            # снять убеждение, когда они затухли ниже
    y_min: float = 0.02           # «разочарование»: минимальная отдача — еды за тик на одного вахтёра на принятой педали
    y_age: int = 120              # ...проверяется, когда убеждение держится не меньше стольких тиков
    y_tau: float = 150.0          # сглаживание отдачи и вахты, тиков
    marg_yield: bool = True       # отдача считается приростом: (еда сейчас − еда до принятия педали) на одного вахтёра
    lift_floor: float = 0.2       # контраст ниже этого порога не толкает муравьёв в блок
    hold_by_yield: bool = True    # пока принятая педаль окупается (прирост еды на вахтёра ≥ y_min), убеждение не снимается затуханием кворума
    reset_surprise: bool = True   # при сюрпризе (еда не идёт, хотя вахта стоит) обнулять счётчики контраста
    ext_A: float = 300.0          # угасание: сколько «экспозиции без еды» дописывается блоку после разочарования

    # --- АРХ 5B: decision="prop" — индивидуальные склонности + педальный феромон + локальный кворум ---
    tau_p: float = 800.0          # забывание склонности муравья без подкрепления (тиков)
    k0p: float = 60.0             # усадка склонности к нулю (псевдо-экспозиция муравья, тиков)
    p_thr: float = 0.3            # склонность выше этого — муравей «убеждён» и метит блок педальным феромоном
    pher: bool = True             # педальный феромон включён
    gamma_p: float = 3.0          # притяжение свободных муравьёв к педальному феромону
    q_ph: float = 1.0             # феромон за тик на одного убеждённого муравья
    evap_ph: float = 0.02
    diff_ph: float = 0.1
    Pmax: float = 10.0
    quorum_mode: str = "local"    # "local": встречи с соседями в радиусе enc_r + запах; "global": истинное число муравьёв в блоке (как 5A.2)
    enc_r: int = 2
    enc_free_only: bool = True    # во встречах участвуют только муравьи без наряда (вахтёры не считаются «соседями-разведчиками»)
    q_loc: float = 2.0            # порог локального кворума (встречи + k_phq * феромон)
    k_phq: float = 1.0
    q_need_prop: bool = False     # кворум засчитывается, только если у самого муравья склонность к этому блоку выше порога
    revote: bool = True           # вахтёр, вернувшийся в гнездо с сильной склонностью к блоку вахты, подтверждает убеждение (замена проверки отдачи)
    revote_mode: str = "gain"      # "gain": вахтёр помнит темп еды в гнезде на момент найма и голосует, если сейчас еды заметно больше; "prop": по собственной склонности
    gain_rel: float = 1.0
    gain_abs: float = 0.1
    pay_check: bool = False       # центральная проверка отдачи (остаток «чита»); в 5B по умолчанию выключена
    excl_own: bool = True         # не считать визиты прямо перед собственным забором еды
    excl_pre: int = 25            # ...за столько тиков до забора
    base_min: float = 1.0         # нижний предел «ожидаемой еды за окно» при расчёте склонности (когда еда почти пропала, шум не раздувается)
    base_tau: float = 300.0       # локальная оценка темпа прихода еды в гнездо (муравей в гнезде чувствует прибытия)

class _NoSeries:
    """Заглушка в режиме 5A.2: любые хранимые по блокам временные ряды (отчёты, еда, оккупация) читать/писать нельзя."""
    accessed = False
    def _bad(self, *a, **k):
        _NoSeries.accessed = True; raise AssertionError("5A.2: решение обратилось к хранимым временным рядам")
    __getitem__ = __setitem__ = __array__ = __iter__ = __len__ = _bad
    def __getattr__(self, k): self._bad()

class _NoCamera:
    """Заглушка «камеры» в режиме 5A.1: любой доступ — ошибка (тест, что коррелятор камеры не читает)."""
    accessed = False
    def _bad(self, *a, **k):
        _NoCamera.accessed = True; raise AssertionError("5A.1: коррелятор обратился к камере (глобальным счётчикам блоков)")
    __getitem__ = __setitem__ = __array__ = __iter__ = __len__ = _bad
    def __getattr__(self, k): self._bad()

def _pl(r, c): return ((r + 2) // 5) * NB + (c + 2) // 5

def run(p: PW, seed: int, rec=None):
    rng = np.random.default_rng(seed)
    N, L = p.N, p.L; Pn = NB * NB
    nest = np.array([L // 2, L // 2]); nest_pl = place_of(*nest)
    zc = [[L // 2, L // 2 - p.zone_dist], [L // 2, L // 2 + p.zone_dist]]
    for k in range(p.decoys): zc.append([L // 2 + (-1) ** k * p.decoy_dist, L // 2])
    zc = np.array(zc)
    zone_map = -np.ones((L, L), int)
    for k, (r0, c0) in enumerate(zc): zone_map[r0 - p.zone_r:r0 + p.zone_r + 1, c0 - p.zone_r:c0 + p.zone_r + 1] = k
    zpl = [place_of(*z) for z in zc]
    pl_map = _pl(*np.meshgrid(np.arange(L), np.arange(L), indexing="ij"))
    pedal = 0
    pos = np.tile(nest, (N, 1)); head = rng.normal(size=(N, 2)); head /= np.linalg.norm(head, axis=1)[:, None]
    state = np.zeros(N, int)       # 0 идёт свободно, 1 домой, 3 идёт на задание, 4 патрулирует/ждёт в блоке задания
    carry = np.zeros(N, bool)
    kind = -np.ones(N, int); tpl = -np.ones(N, int)      # 1 вахта педали, 2 сбор, 3 проба
    PATH = p.sensor == "path"; PRP = p.decision == "prop"; CON = p.decision in ("contrast", "prop")
    if CON: assert PATH, "5A.2 работает только на памяти пути"
    TRACE = p.sensor in ("trace", "path")
    Hm = (p.path_mem or p.H) if PATH else p.H
    held_t = np.zeros(N, int); duty = np.zeros(N, int); pick_pl = -np.ones(N, int); pick_t = np.zeros(N, int)
    tr_pl = np.zeros((N, Hm), int); tr_t = -np.ones((N, Hm), int); tr_ok = np.zeros((N, Hm), bool); tr_out = np.zeros((N, Hm), bool); last_rep = np.zeros(N, int)
    Tfood = np.zeros((L, L)); syrup = 0.0
    pipe = np.zeros(p.T + p.delay + 2)
    nbins = p.T // p.bin + 2
    occ_bins = _NoCamera() if PATH else np.zeros((nbins, Pn))
    rep_bins = np.zeros((nbins, Pn)); rep_all = np.zeros(nbins); gate_out = np.zeros(nbins); rng_clk = np.random.default_rng(seed + 10 ** 6)
    food_bins = np.zeros((nbins, Pn)); occ_acc = np.zeros(Pn)
    if CON:   # 5A.2: рядов нет совсем; в гнезде — по два затухающих числа на блок, два глобальных числа, короткое кольцо событий еды и сообщения о кворуме
        rep_bins = _NoSeries(); food_bins = _NoSeries(); rep_all = _NoSeries(); gate_out = _NoSeries()
        A_b = np.zeros(Pn); F_b = np.zeros(Pn); A_all = 0.0; F_all = 0.0; Q = np.zeros(Pn)
        RING = 320; fring = np.zeros(RING)
        dec_c = np.exp(-1.0 / p.tau_c); dec_q = np.exp(-1.0 / p.tau_q)
        qflag = -np.ones(N, int); streak = np.zeros(N, int); dwell = np.zeros(N, int)
        pe_prev = -1; ped_since_y = 0; xq = yq = 0.0; f_pre = 0.0; fq = 0.0
        rc = np.zeros(Pn); qblocks = []; n_mis = 0; n_quor = 0; lift = np.zeros(Pn)
        if PRP:   # 5B: центральной таблицы контраста нет совсем; у каждого муравья свои счётчики (экспозиция, избыток еды) по блокам
            A_b = _NoSeries(); F_b = _NoSeries(); A_all = F_all = 0.0
            a_i = np.zeros((N, Pn)); e_i = np.zeros((N, Pn)); dec_p = np.exp(-1.0 / p.tau_p)
            Pf = np.zeros((L, L)); base_r = 0.0; n_rev = 0; pend_load = 0.0
            win_len = p.lag_b - p.lag_a + 1; base_snap = np.zeros(N)
    def prop_of(idx):   # склонность = избыток еды в окнах после визитов / (экспозиция + усадка) / ожидаемая еда за окно
        return e_i[idx] / (a_i[idx] + p.k0p) / max(base_r * win_len, p.base_min)
    reg = np.zeros(Pn); regd = np.exp(-1.0 / p.tau_reg); seen = np.zeros(Pn)
    W_rep = p.W_rep_trace if TRACE else p.W_rep
    flip_t = 0; ystar = -1; pedal_est = -1; lag_est = 0
    n_h = p.n_h0; qema = 0.0; ev = np.zeros(Pn); miss = []; n_cand = 0
    dc = 20.0; n_ff = 0.0; I_term = 0.0; ff_on = False; dem_A_last = 0.0; c_hat = 0.1; A0s = 0.30
    probe_pl = -1; probe_end = 0; probe_next = 0; probe_n = 0
    dith = 1.0; dith_next = 0; dith_amp_cur = 0.0
    pedal_dead = False; conf = 0.0; sur_cnt = 0; fail_cnt = 0; ped_since = 0
    x_f = x_s = f_f = f_s = 0.0; delivered_y = 0; sur_events = []
    keys = ["frac_pedal", "frac_feeder", "food", "syrup_prod", "n_A", "n_H", "n_P", "n_free", "pedal_est", "ystar", "n_h_target", "conf", "dith_amp", "sur_flag", "qema", "n_cand", "on_pedal_garr"]
    out = {k: np.zeros(p.T) for k in keys}
    maps = []; cur_map = (np.zeros(Pn), np.zeros(Pn, bool), 0.0)
    def release(idx):
        state[idx] = 0; kind[idx] = -1; tpl[idx] = -1
        h = rng.normal(size=(len(idx), 2)); head[idx] = h / np.linalg.norm(h, axis=1)[:, None]
    for t in range(p.T):
        if p.t_rev and t == p.t_rev: pedal = 1 - pedal
        if p.dead_t and t == p.dead_t:
            if p.dead_mode == 1: pedal_dead = True
            elif p.dead_mode == 2: pedal = 2
        feeder = 1 - pedal if pedal < 2 else 1
        if CON: fring[t % RING] = 0.0
        zid = zone_map[pos[:, 0], pos[:, 1]]
        # ---------- сироп: все муравьи на клетках педали, идущие тоже
        npedal = int((zid == pedal).sum())
        prod = rng.poisson(p.control_rate) if p.control else (0 if pedal_dead else p.c_syrup * npedal)
        out["syrup_prod"][t] = prod; pipe[t + p.delay] += prod
        syrup = min(syrup * (1 - p.syrup_decay) + pipe[t], p.syrup_cap)
        # ---------- кормёжка: любой не несущий на клетках кормушки (кроме вахты и проб)
        st = np.where((zid == feeder) & (~carry) & (kind != 1) & (kind != 3))[0]
        if len(st) and syrup >= 1:
            n_take = min(len(st), int(syrup)); tk = rng.choice(st, n_take, replace=False)
            carry[tk] = True; state[tk] = 1; syrup -= n_take
            pick_pl[tk] = pl_map[pos[tk, 0], pos[tk, 1]]; pick_t[tk] = t
            nk = tk[kind[tk] != 2]; kind[nk] = -1; tpl[nk] = -1
        # ---------- конец вылазки свободного; смена караула
        fr = np.where((state == 0) & (kind == -1))[0]
        state[fr[rng.random(len(fr)) < p.p_home]] = 1
        dz = np.where((state == 4) & ((kind == 1) | (kind == 3)) & (t - held_t > duty))[0]
        state[dz] = 1
        # сборщики у кормушки: ждут (feeder_wait) или только проходят
        hw = np.where((kind == 2) & (state == 4) & (~carry) & (t - held_t > (p.wait_max if p.feeder_wait else p.wait_pass)))[0]
        if len(hw):
            if p.feeder_wait: release(hw)
            else: state[hw] = 1
            miss.append((t, len(hw)))
        # ---------- движение (все, кто не стоит: стоящих больше нет)
        mv = np.arange(N)
        to_nest = nest - pos
        tgt = np.array([place_center(i) if i >= 0 else nest for i in tpl])
        goal = np.where((state == 3)[:, None], tgt - pos, to_nest)
        dist = np.linalg.norm(goal, axis=1)
        directed = (state == 1) | (state == 3)
        u = np.where(directed[:, None], goal / np.maximum(dist, 1e-9)[:, None], head)
        kappa = np.where(directed, p.kh, np.where(state == 4, p.patrol_kp, p.kp))
        w = np.exp(kappa[:, None] * (u @ Dn.T))
        nbr = pos[:, None, :] + D[None]
        ok = (nbr[..., 0] >= 0) & (nbr[..., 0] < L) & (nbr[..., 1] >= 0) & (nbr[..., 1] < L)
        nr = np.clip(nbr[..., 0], 0, L - 1); nc = np.clip(nbr[..., 1], 0, L - 1)
        inblk = pl_map[nr, nc] == tpl[:, None]
        ok = ok & np.where((state == 4)[:, None], inblk, True)
        ph = np.maximum(1 + p.gamma * Tfood[nr, nc], 0.05)
        if PRP and p.pher: ph = ph * np.maximum(1 + p.gamma_p * Pf[nr, nc], 0.05)
        w = w * np.where((state == 0)[:, None], ph, 1.0) * ok
        sw = w.sum(1); still = sw <= 0
        w = np.where(still[:, None], 1.0 / 8, w / np.maximum(sw, 1e-12)[:, None])
        ch = (rng.random(N)[:, None] > np.cumsum(w, 1)).sum(1).clip(0, 7)
        newp = nbr[np.arange(N), ch]
        pos = np.where(still[:, None], pos, newp); head = np.where(still[:, None], head, Dn[ch])
        # ---------- прибытия в гнездо
        arr = np.where((state == 1) & (pos == nest).all(1))[0]
        delivered = int(carry[arr].sum())
        if PRP: base_r += (delivered - base_r) / p.base_tau
        eps_clk = rng_clk.normal(0.0, p.clk_sigma, len(arr)) if (PATH and p.clk_sigma > 0) else np.zeros(len(arr))
        for j_, i in zip(np.flatnonzero(carry[arr]), arr[carry[arr]]):
            dc += ((t - pick_t[i]) - dc) / 20.0
            pt_ = t - int(round((t - pick_t[i]) * (1 + eps_clk[j_]))) if PATH else pick_t[i]   # событие еды: по возрасту на часах муравья
            if CON:
                if pt_ > t - RING: fring[max(pt_, 0) % RING] += 1.0
            else: food_bins[max(pt_, 0) // p.bin, pick_pl[i]] += 1
            reg[pick_pl[i]] += 1
            if pick_pl[i] == ystar: delivered_y += 1
        if CON and len(arr):                          # 5A.2: отчёт сразу превращается в обновление счётчиков контраста; ряды не хранятся
            T_ = tr_t[arr]; m = (T_ > last_rep[arr][:, None]) & tr_out[arr] & tr_ok[arr]
            Tev = np.clip(t - np.rint((t - T_) * (1 + eps_clk[:, None])).astype(int), 0, None)
            m &= (Tev + p.lag_b <= t - p.M_mat) & (Tev + p.lag_a > t - RING + 2)     # окно «еды после визита» уже созрело и лежит в кольце
            if PRP and p.excl_own:   # муравей знает свой момент забора сиропа: путь к кормушке перед собственным забором — не свидетельство (иначе блок рядом с кормушкой «выглядит педалью»)
                cr_ = carry[arr]
                m &= ~(cr_[:, None] & (T_ >= (pick_t[arr] - p.excl_pre)[:, None]))
            plv = tr_pl[arr][m]; tv = Tev[m]
            kp_ = (plv != nest_pl) & (plv != ystar); plv = plv[kp_]; tv = tv[kp_]
            if len(plv):
                s0 = t - RING + 1; cs = np.concatenate([[0.0], np.cumsum(fring[np.arange(s0, t + 1) % RING])])
                w_ = cs[tv + p.lag_b - s0 + 1] - cs[tv + p.lag_a - s0]
                if PRP:
                    ai_ = np.broadcast_to(arr[:, None], m.shape)[m][kp_]
                    np.add.at(a_i, (ai_, plv), 1.0); np.add.at(e_i, (ai_, plv), w_ - base_r * win_len)
                else:
                    np.add.at(A_b, plv, 1.0); np.add.at(F_b, plv, w_); A_all += len(plv); F_all += float(w_.sum())
            last_rep[arr] = t
            if PRP and p.revote and pedal_est >= 0:     # вахтёр, вернувшийся со сменой: сильная собственная склонность к блоку вахты = «педаль всё ещё работает»
                gr = arr[(kind[arr] == 1) & (tpl[arr] == pedal_est)]
                for i in gr:
                    ok_ = (base_r > (1 + p.gain_rel) * base_snap[i] + p.gain_abs) if p.revote_mode == "gain" else (prop_of(i)[pedal_est] > p.p_thr)
                    if ok_: Q[pedal_est] += 1.0; n_rev += 1
            for i in arr:
                if qflag[i] >= 0: Q[qflag[i]] += 1.0; qflag[i] = -1
        elif PATH and len(arr):                       # 5A.1: отчёт на входе в гнездо; события по возрасту на собственных часах
            T_ = tr_t[arr]; m = (T_ > last_rep[arr][:, None]) & tr_out[arr]
            Tev = np.clip(t - np.rint((t - T_) * (1 + eps_clk[:, None])).astype(int), 0, None)
            np.add.at(rep_all, Tev[m] // p.bin, 1.0)
            mo = m & tr_ok[arr]
            np.add.at(rep_bins, (Tev[mo] // p.bin, tr_pl[arr][mo]), 1.0)
            last_rep[arr] = t
        elif p.sensor == "trace" and len(arr):          # сдача памяти пути (прежний вариант)
            T_ = tr_t[arr]; m = (T_ > last_rep[arr][:, None]) & tr_ok[arr]
            np.add.at(occ_bins, (T_[m] // p.bin, tr_pl[arr][m]), 1.0 / p.bin)
            last_rep[arr] = t
        carry[arr] = False
        task = arr[kind[arr] >= 0]; state[task] = 3
        fre = arr[kind[arr] < 0]; state[fre] = 0; tpl[fre] = -1
        if PRP and len(fre) and base_r > 0:           # 5B: свободный муравей идёт в блок по СОБСТВЕННОЙ склонности
            bel = pedal_est >= 0
            for i in fre:
                pv = prop_of(i); pv[nest_pl] = 0; 
                if ystar >= 0: pv[ystar] = 0
                wgt = np.maximum(pv - p.lift_floor, 0.0)
                if wgt.sum() <= 0: continue
                pc = min(p.p_max, p.beta * (p.bias_belief if bel else 1.0) * wgt.max())
                if rng.random() < pc:
                    b_ = int(rng.choice(Pn, p=wgt / wgt.sum())); tpl[i] = b_; state[i] = 3; streak[i] = 0; n_mis += 1
        elif CON and not PRP and len(fre) and A_all > 0:            # 5A.2: свободный муравей читает у входа таблицу контраста и, возможно, идёт проверять блок из своей памяти пути
            bel = pedal_est >= 0
            for i in fre:
                age = t - tr_t[i]; okm = tr_ok[i] & tr_out[i] & (tr_t[i] >= 0) & (age <= Hm)
                mem = np.unique(tr_pl[i][okm]); mem = mem[(mem != nest_pl) & (mem != ystar)]
                if len(mem) == 0: continue
                wgt = np.maximum(lift[mem] - p.lift_floor, 0.0)
                if wgt.sum() <= 0: continue
                pc = min(p.p_max, p.beta * (p.bias_belief if bel else 1.0) * wgt.max())
                if rng.random() < pc:
                    b_ = int(rng.choice(mem, p=wgt / wgt.sum())); tpl[i] = b_; state[i] = 3; streak[i] = 0; n_mis += 1
        h = rng.normal(size=(len(arr), 2)); head[arr] = h / np.linalg.norm(h, axis=1)[:, None]
        en = np.where(state == 3)[0]
        if len(en):
            arrv = en[pl_map[pos[en, 0], pos[en, 1]] == tpl[en]]
            state[arrv] = 4; held_t[arrv] = t; duty[arrv] = p.T_duty + rng.integers(0, p.duty_jit, len(arrv))
            if CON:
                am = arrv[kind[arrv] < 0]
                if len(am): duty[am] = p.T_dwell + rng.integers(0, 40, len(am))
        # ---------- феромон
        hc = np.where((state == 1) & carry)[0]
        np.add.at(Tfood, (pos[hc, 0], pos[hc, 1]), p.q_food)
        Tfood *= (1 - p.evap); Tfood[:] = diffuse(Tfood, p.diff); np.clip(Tfood, 0, p.Tmax, out=Tfood)
        if PRP and p.pher:    # педальный феромон: убеждённый муравей (собственная склонность к блоку, где он стоит) метит клетку
            cb_ = pl_map[pos[:, 0], pos[:, 1]]
            if base_r > 0:
                prp_here = e_i[np.arange(N), cb_] / (a_i[np.arange(N), cb_] + p.k0p) / max(base_r * win_len, p.base_min)
                dep = np.where((~carry) & (prp_here > p.p_thr) & (cb_ != nest_pl) & (cb_ != ystar))[0]
                np.add.at(Pf, (pos[dep, 0], pos[dep, 1]), p.q_ph)
            Pf *= (1 - p.evap_ph); Pf[:] = diffuse(Pf, p.diff_ph); np.clip(Pf, 0, p.Pmax, out=Pf)
        # ---------- наблюдения
        cpl = pl_map[pos[:, 0], pos[:, 1]]
        if p.vis_class == "all": cnt_ok = np.ones(N, bool)
        elif p.vis_class == "nocarry": cnt_ok = ~carry
        elif p.vis_class == "noncarrier": cnt_ok = (~carry) & (kind != 2)
        else:   # "rule3" (правила пользователя): везде только свободные; вахта и пробы — только внутри своего блока; сборщики и несущие — нигде
            cnt_ok = (~carry) & ((kind == -1) | (((kind == 1) | (kind == 3)) & (cpl == tpl)))
            if CON: cnt_ok &= ~(((state == 3) | (state == 4)) & (kind == -1) & (cpl != tpl))     # разведчик по пути в блок не считается, только внутри блока
        if p.sensor == "camera":
            np.add.at(occ_acc, cpl[cnt_ok], 1)
            if (t + 1) % p.bin == 0: occ_bins[t // p.bin] = occ_acc / p.bin; occ_acc[:] = 0
        else:
            k_ = t % Hm; tr_pl[:, k_] = cpl; tr_t[:, k_] = t; tr_ok[:, k_] = cnt_ok; tr_out[:, k_] = (pos != nest).any(1)
            if PATH and not CON: gate_out[t // p.bin] += tr_out[:, k_].sum()      # «ворота»: колония сама считает, сколько муравьёв снаружи
        reg *= regd
        if CON:
            Q *= dec_q
            if PRP: a_i *= dec_p; e_i *= dec_p
            else: A_b *= dec_c; F_b *= dec_c; A_all *= dec_c; F_all *= dec_c
            ms = np.where((state == 4) & (kind == -1))[0]
            if len(ms):                               # кворум: муравьи в блоке чувствуют плотность соседей (число считаемых муравьёв в блоке)
                if PRP and p.quorum_mode == "local":     # локально: встречи с сородичами в радиусе enc_r вокруг себя + запах под ногами
                    occg = np.zeros((L + 2 * p.enc_r + 1, L + 2 * p.enc_r + 1)); eok_ = cnt_ok & (kind == -1) if p.enc_free_only else cnt_ok; np.add.at(occg, (pos[eok_, 0] + p.enc_r + 1, pos[eok_, 1] + p.enc_r + 1), 1.0)
                    ci = occg.cumsum(0).cumsum(1); r_ = p.enc_r; pr_, pc_ = pos[ms, 0] + p.enc_r + 1, pos[ms, 1] + p.enc_r + 1
                    box = ci[pr_ + r_, pc_ + r_] - ci[pr_ - r_ - 1, pc_ + r_] - ci[pr_ + r_, pc_ - r_ - 1] + ci[pr_ - r_ - 1, pc_ - r_ - 1]
                    sense = box - eok_[ms] + (p.k_phq * Pf[pos[ms, 0], pos[ms, 1]] if p.pher else 0.0)
                    okq = (sense >= p.q_loc) & (cpl[ms] == tpl[ms])
                    if p.q_need_prop: okq &= prop_of(ms)[np.arange(len(ms)), tpl[ms]] > p.p_thr
                    streak[ms] = np.where(okq, streak[ms] + 1, 0)
                else:
                    nb_ = np.bincount(cpl[cnt_ok], minlength=Pn)
                    streak[ms] = np.where(nb_[cpl[ms]] >= p.q_quorum, streak[ms] + 1, 0)
                dq = ms[streak[ms] >= p.T_q]
                if len(dq): qblocks.extend(tpl[dq].tolist()); qflag[dq] = tpl[dq]; state[dq] = 1; tpl[dq] = -1; streak[dq] = 0; n_quor += len(dq)
                dd = ms[(state[ms] == 4) & (t - held_t[ms] > duty[ms])]
                if len(dd): state[dd] = 1; tpl[dd] = -1
        if ystar >= 0:
            if p.feeder_wait:
                qn = int(((kind == 2) & (state == 4) & (tpl == ystar) & (t - held_t > 3)).sum())
            else:
                miss = [m_ for m_ in miss if m_[0] > t - 20]; qn = sum(m_[1] for m_ in miss)
            qema += (qn - qema) / p.q_tau
        # ---------- мозг
        if CON:   # 5A.2: контраст + кворум; решения — по счётчикам, ни рядов, ни теста значимости
            if t % 50 == 0 and t >= 100:
                ystar_new = int(np.argmax(reg)) if reg.max() > 0.02 else -1
                if ystar_new != ystar:
                    ystar = ystar_new; flip_t = t; Q[:] = 0; lift[:] = 0; ev[:] = 0
                    if PRP: a_i[:] = 0; e_i[:] = 0; Pf[:] = 0
                    elif p.reset_flip: A_b[:] = 0; F_b[:] = 0; A_all = F_all = 0.0
                if pedal_est == ystar: pedal_est = -1
            if t % 10 == 0 and ystar >= 0:
                if PRP:      # только для показа/диагностики: средняя по муравьям склонность; решения её не читают
                    lift = prop_of(np.arange(N)).mean(0); have = (a_i.sum(0) >= p.a_min); have[nest_pl] = False; have[ystar] = False
                    lift = np.where(have, lift, 0.0); n_cand = int((prop_of(np.arange(N)).max(0) > p.lift_floor).sum())
                else:
                  base = F_all / max(A_all, 1.0)
                  rate_b = (F_b + p.k0 * base) / (A_b + p.k0); rest = (F_all - F_b + p.k0 * base) / np.maximum(A_all - A_b + p.k0, 1.0)
                  c_ = rate_b - rest
                  lift = c_ / max(base, 1e-3) if F_all >= max(1.0, p.f_min) else np.zeros(Pn)
                  have = A_b >= p.a_min; have[nest_pl] = False; have[ystar] = False
                  lift = np.where(have, lift, 0.0); n_cand = int(have.sum())
                Qm = Q.copy(); Qm[nest_pl] = 0; Qm[ystar] = 0; pstar = int(np.argmax(Qm))
                if pedal_est < 0:
                    if Qm[pstar] >= p.q_on: pedal_est = pstar
                else:
                    if pstar != pedal_est and Qm[pstar] > Q[pedal_est] + p.q_on: pedal_est = pstar
                    elif Q[pedal_est] < p.q_off:
                        paying = (not PRP or p.pay_check) and p.hold_by_yield and (t - ped_since_y >= p.y_age) and xq >= 4.0 and (yq - f_pre) / xq >= p.y_min
                        if not paying: pedal_est = -1
                ev = np.where(have, lift, 0.0) * 0.0 + Q * 0.0; cur_map = (lift.copy(), have.copy(), 0.0)
                if t % 200 == 0: maps.append((t, lift.copy(), 0.0, ystar, pedal_est, have.copy()))
        elif t % 50 == 0 and t >= W_rep + p.K // 4 * p.bin:
            ystar_new = int(np.argmax(reg)) if reg.max() > 0.02 else -1
            if ystar_new != ystar:
                ystar = ystar_new; ev[:] = 0; flip_t = t; probe_next = min(probe_next, t + 20)
            if pedal_est == ystar: pedal_est = -1
            if ystar >= 0:
                b_end = (t - W_rep) // p.bin
                if PATH:
                    nbk = t // p.bin + 1; cov = np.clip(rep_all[:nbk] / np.maximum(gate_out[:nbk], 1), 0, 1)
                    if p.path_norm == "none": src = rep_bins / p.bin
                    elif p.path_norm == "share": src = rep_bins / np.maximum(rep_all, 1)[:, None] * 50.0
                    else: src = rep_bins[:nbk] / p.bin / np.maximum(cov, 0.05)[:, None]
                    if p.path_norm != "none":
                        b_end = nbk - 1
                        while b_end > 0 and cov[b_end] < p.cov_min: b_end -= 1
                else: src = occ_bins
                b0 = max(0, b_end - p.K, flip_t // p.bin + 1)
                if b_end - b0 >= max(30, 2 * p.Lm + 14):
                    X = src[b0:b_end].copy(); f = food_bins[b0:b_end, ystar].copy()
                    X[:, ystar] = 0; X[:, nest_pl] = 0
                    seen = X.mean(0)
                    X = X - uniform_filter1d(X, p.hp, axis=0); f = f - uniform_filter1d(f, p.hp)
                    C = corr_scan(X, f, p.Lm); best = C.max(0); lagb = C.argmax(0)
                    tested = X.std(0) > 1e-6; n_cand = int(tested.sum())
                    nm = np.zeros(p.n_shift); K_ = len(f)
                    for j in range(p.n_shift):
                        s_ = rng.integers(p.Lm + 5, K_ - p.Lm - 5)
                        nm[j] = corr_scan(X, np.roll(f, s_), p.Lm).max()
                    thr = max(np.quantile(nm, p.alpha_sig), 0.15)
                    ev = ev + ((best - thr) - ev) / p.ev_tau
                    pstar = int(np.argmax(ev))
                    if pedal_est < 0:
                        if ev[pstar] > p.ev_on: pedal_est = pstar
                    else:
                        if ev[pstar] > ev[pedal_est] + 0.05 and ev[pstar] > p.ev_on: pedal_est = pstar
                        elif p.adapt < 2 and ev[pedal_est] < p.ev_off: pedal_est = -1
                        elif p.adapt >= 2:
                            informative = src[max(b_end - 20, 0):b_end, pedal_est].mean() >= p.hyst_pause_occ
                            if informative: fail_cnt = fail_cnt + 1 if best[pedal_est] < thr else 0
                            if fail_cnt >= p.hyst_n: pedal_est = -1
                    if pedal_est < 0: fail_cnt = 0
                    if pedal_est >= 0: lag_est = int(lagb[pedal_est])
                    cur_map = (best.copy(), tested, thr)
                    if t % 200 == 0: maps.append((t, best.copy(), thr, ystar, pedal_est, tested.copy()))
        if CON:   # 5A.2: проверка отдачи принятой педали (вахта стоит — еда должна расти); при разочаровании — угасание ассоциации
            fq += (delivered_y - fq) / p.y_tau
            if pedal_est != pe_prev: ped_since_y = t; xq = yq = 0.0; pe_prev = pedal_est; f_pre = fq
            if pedal_est >= 0 and ystar >= 0 and (not PRP or p.pay_check):
                xq += (float(((kind == 1) & (state == 4) & (tpl == pedal_est)).sum()) - xq) / p.y_tau; yq += (delivered_y - yq) / p.y_tau
                if t % 10 == 0 and t - ped_since_y >= p.y_age and xq >= 4.0 and (yq - (f_pre if p.marg_yield else 0.0)) / xq < p.y_min:
                    if PRP: a_i[:, pedal_est] = 0; e_i[:, pedal_est] = 0
                    else: A_b[pedal_est] += p.ext_A; F_b[pedal_est] = 0.0
                    Q[pedal_est] = 0.0; sur_events.append(-t); pedal_est = -1; pe_prev = -1; xq = yq = 0.0
        # ---------- уверенность и сюрприз (вахта = число вахтёров, патрулирующих педаль-оценку: диспетчер знает свой наряд)
        if pedal_est >= 0 and ystar >= 0:
            if ped_since == 0: ped_since = t
            conf = float(np.clip(Q[pedal_est] / 10.0, 0, 1)) if CON else float(np.clip(ev[pedal_est] / p.conf_hi, 0, 1))
            xs_now = float(((kind == 1) & (state == 4) & (tpl == pedal_est)).sum())
            if x_s == 0.0 and f_s == 0.0: x_f = x_s = xs_now; f_f = f_s = float(delivered_y)
            x_f += (xs_now - x_f) / p.sur_tau_f; x_s += (xs_now - x_s) / p.sur_tau_s
            f_f += (delivered_y - f_f) / p.sur_tau_f; f_s += (delivered_y - f_s) / p.sur_tau_s
            if p.adapt >= 2 and t % 10 == 0:
                pred = f_s * (x_f / max(x_s, 1e-9))
                bad = (t - ped_since >= p.sur_age) and (f_s > 0.15) and (x_f > 0.4 * x_s) and (f_f < p.sur_frac * pred)
                sur_cnt = sur_cnt + 1 if bad else 0
                if sur_cnt >= p.sur_n:
                    out["sur_flag"][t] = 1; sur_events.append(t)
                    if CON:
                        Q[:] = 0.0
                        if p.reset_surprise:
                            if PRP: a_i[:] = 0; e_i[:] = 0; Pf[:] = 0
                            else: A_b[:] = 0; F_b[:] = 0; A_all = F_all = 0.0
                            lift[:] = 0   # мир изменился: старые счётчики не годятся (аналог flip_t)
                    pedal_est = -1; ev[:] = 0; flip_t = t; fail_cnt = 0; sur_cnt = 0; conf = 0.0
                    probe_next = min(probe_next, t + 20)
        else:
            ped_since = 0; conf = 0.0; sur_cnt = 0; x_f = x_s = f_f = f_s = 0.0
        delivered_y = 0
        # ---------- пробы и дизер
        if p.probes:
            if t >= probe_end and t >= probe_next and t >= 100:
                cand = [i for i in range(Pn) if seen[i] > 0.05 and i != ystar and i != pedal_est and i != nest_pl]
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
        # ---------- диспетчер (регулятор сборщиков: как в 4b, либо 4c — reg_ff + garr_res)
        M = p.M_frac * N
        nh_cap = M * p.nh_frac
        if p.garr_res > 0: A0s = p.garr_res
        elif p.garr_res < 0 and pedal_est < 0: A0s = 0.30
        if p.garr_res != 0: nh_cap = min(nh_cap, 0.95 * N - A0s * N)
        if ystar >= 0 and t % 10 == 0:
            e_q = p.q_ref - qema
            use_ff = p.reg_ff and pedal_est >= 0 and f_s > 0.05 and x_s > 1.0
            if use_ff:
                c_hat = float(np.clip(f_s / x_s, 0.02, 0.3))
                n_ff = p.ff_gain * c_hat * dem_A_last * (2 * dc + 4)
                if p.garr_res < 0:
                    r_ = p.ff_gain * c_hat * (2 * dc + 4)
                    A0s += (float(np.clip((0.95 * N - 8) / (1 + r_) / N, 0.12, 0.5)) - A0s) / 5.0
                    nh_cap = min(M * p.nh_frac, 0.95 * N - A0s * N)
                if not ff_on: I_term = n_h - n_ff; ff_on = True
                cmd = n_ff + I_term
                if 0 < cmd < nh_cap or (cmd <= 0 and e_q < 0) or (cmd >= nh_cap and e_q > 0):
                    I_term = float(np.clip(I_term + p.ki * np.clip(e_q, -10, 4), -p.i_max, p.i_max))
                n_h = float(np.clip(n_ff + I_term, 0, nh_cap))
            else:
                ff_on = False; n_ff = 0.0
                n_h = float(np.clip(n_h + (p.k_up if e_q > 0 else p.k_h) * np.clip(e_q, -10, 4), 0, nh_cap))
        dem = {}
        npr = probe_n if probe_pl >= 0 else 0
        if ystar >= 0: dem[(2, ystar)] = int(round(n_h))
        if pedal_est >= 0 and ystar >= 0:
            baseA = max(M - n_h - npr, 0) if p.garr_res == 0 else A0s * N
            dem[(1, pedal_est)] = int(max(0, min(round(baseA * dith), 0.95 * N - n_h - npr)))
            dem_A_last = float(dem[(1, pedal_est)])
        else: dem_A_last = 0.0
        if probe_pl >= 0 and probe_pl != ystar and probe_pl != pedal_est: dem[(3, probe_pl)] = npr
        cur = {}
        for i in np.where(kind >= 0)[0]: cur.setdefault((kind[i], tpl[i]), []).append(i)
        for key, lst in cur.items():
            ex = len(lst) - dem.get(key, 0)
            if ex > 0:
                lst = np.array(lst); en_ = lst[(state[lst] == 3) & ~carry[lst]]; hd = lst[(state[lst] == 4) & ~carry[lst]]
                release(np.concatenate([rng.permutation(en_), rng.permutation(hd)])[:ex])
        cnt = {k: len(cur.get(k, [])) for k in dem}
        budget = p.rec_rate
        for key in sorted(dem, key=lambda k: k[0] != 2):
            deficit = dem[key] - cnt[key]
            if deficit <= 0 or budget <= 0: continue
            free = np.where((state == 0) & (kind == -1))[0]
            if len(free) == 0: break
            free = free[np.argsort(np.linalg.norm(pos[free] - nest, axis=1))]
            take = free[:min(deficit, budget)]
            kind[take] = key[0]; tpl[take] = key[1]; state[take] = 3; budget -= len(take)
            if PRP: base_snap[take] = base_r
        # ---------- метрики
        zid = zone_map[pos[:, 0], pos[:, 1]]
        out["frac_pedal"][t] = (zid == pedal).sum() / N; out["frac_feeder"][t] = (zid == feeder).sum() / N
        out["food"][t] = delivered
        out["n_A"][t] = (kind == 1).sum(); out["n_H"][t] = (kind == 2).sum(); out["n_P"][t] = (kind == 3).sum()
        out["n_free"][t] = ((kind == -1) & (state == 0)).sum()
        out["pedal_est"][t] = pedal_est; out["ystar"][t] = ystar; out["n_h_target"][t] = n_h
        out["conf"][t] = conf; out["dith_amp"][t] = dith_amp_cur; out["qema"][t] = qema; out["n_cand"][t] = n_cand
        out["on_pedal_garr"][t] = ((kind == 1) & (state == 4)).sum()
        if rec is not None:
            rec(t, dict(pos=pos.copy(), state=state.copy(), kind=kind.copy(), carry=carry.copy(), pedal=pedal, pedal_est=pedal_est, ystar=ystar, cur_map=cur_map, syrup=syrup))
    out["maps"] = maps; out["zpl"] = zpl; out["sur_events"] = sur_events; out["nest_pl"] = nest_pl
    if CON: out["n_mis"] = n_mis; out["n_quor"] = n_quor
    elif PATH: out["cov"] = np.clip(rep_all / np.maximum(gate_out, 1), 0, 1)[:p.T // p.bin]   # для рисунка: доля отчитавшихся по блокам времени
    if PRP: out["n_rev"] = n_rev; out["qblocks"] = qblocks; out["Pf"] = Pf.copy()
    return out
