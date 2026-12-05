"""АРХ 5C: «муравьи ничего не сообщают». Знание колонии хранится только стигмергически — запаховыми метками в двух залах гнезда.

Каналы муравья: (1) касание усиками с непосредственным соседом (Chebyshev ≤ 1): «рядом сородич», «несёт сироп», «сборщик»
(по кутикулярным углеводородам: у сборщиков другой профиль — известный механизм у муравьёв-жнецов, Greene & Gordon 2003; ссылку стоит проверить);
(2) феромоны нескольких независимых желёз и рецепторы к ним. Ни отчётов, ни логов, ни сложения сообщений в гнезде.

Мир тот же, что в sim_walk.py (поле 41×41, блоки 5×5, педаль и кормушка, мир без остановок). Отличия:
  * ЗАЛ РАЗВЕДКИ (81 пятно = карта блоков вокруг гнезда). Вернувшийся НЕ-сборщик метит пятна последних k_mark разных блоков своей вылазки
    (рабочая память о нескольких местах; путь домой и дорога на задание не в счёт). Место пятна — по интегратору пути с шумом
    (на вылазку: множитель длины 1+N(0, pi_d), поворот N(0, pi_a°); на каждую запись: ±N(0, pi_j) клеток). Два запаха: V «я был тут» (+1)
    и S «сытость» (+s, s — сытость метящего после кормёжки в гнезде). Метки испаряются (tau_h).
  * СЫТОСТЬ — только из гнезда: принесённый сироп идёт в общий запас зоба гнезда G (трофаллаксис; затухает с tau_g); вернувшегося кормят,
    его сытость s = G/(G+K_s). Сироп, выпитый на кормушке, не в счёт. Сборщики и несущие зал разведки не метят.
  * ЗАЛ КОРМУШЕК. Сборщик, вернувшийся С едой, метит пятно блока, где взял сироп (по интегратору пути). Свободный муравей в гнезде нюхает этот зал
    и становится сборщиком с вероятностью min(pc_max, k_F·F_max); идёт к выбранному пятну (с шумом интегратора). Центрального реестра еды нет.
    Удачливый сборщик возвращается на своё место (верность месту); вернувшийся пустым бросает с вероятностью p_quit.
  * РЕШЕНИЕ ПО ПЕДАЛИ — у каждого муравья своё. Вернувшийся свободный нюхает зал разведки двумя рецепторами: r_b = (S_b + v0·r̄)/(V_b + v0),
    контраст c_b = (r_b − r̄)/(r̄ + r_floor), r̄ — фон зала (адаптация рецепторов к запаху всего зала), r_floor — порог чувствительности;
    пятно тянет, только если его контраст не меньше, чем у 8 соседей (латеральное торможение), и не пахнет сильно в зале кормушек (с соседями). С вероятностью min(p_max, β·max(c−θ)) идёт пробовать блок
    (разведчик, патрулирует T_dwell тиков).
  * КВОРУМ — касаниями: разведчик в блоке считает касания с сородичами (по умолчанию — с теми, кто тоже патрулирует; соседи в той же клетке
    или рядом, в том же блоке); если сглаженная частота касаний ≥ q_enc T_q тиков подряд — становится вахтёром (гарнизон).
  * ПРОВЕРКА ОТДАЧИ — у каждого вахтёра своя, по собственной сытости: «основатель» (пришёл в блок без запаха гарнизона) помнит сытость
    при уходе из гнезда s_rec; если за y_fail тиков его сытость не выросла хотя бы в (1+d_up) раз, он бросает блок и метит пятно
    «пустым визитом» (ext_V запаха V без S — угасание). Выросла — он «подтверждён» и метит землю блока запахом гарнизона.
    Пришедший в блок с запахом гарнизона подтверждён сразу. Подтверждённый вахтёр бросает блок, если сытость упала ниже (1−d_drop)·s_ref
    (s_ref — его скользящая сытость) или пропал кворум касаний.
Нет: камеры, реестра еды, диспетчера, центрального убеждения, проверки отдачи в центре, детектора сюрприза, отчётов и логов.
«Убеждение колонии» (только для измерения, колония его не видит) = блок, которому верны больше всего вахтёров, если их ≥ q_bel."""
import numpy as np
from dataclasses import dataclass
from sim import D, Dn, diffuse
from sim_machine import NB, place_of, place_center
from sim_walk import PW, _NoCamera, _pl

class _NoLogs:
    """Память вылазки муравья. Читать её может только сам муравей (при метке зала). Любое чтение в фазе гнезда — ошибка."""
    nest_phase = False; accessed_in_nest = False
    def __init__(self, N, k):
        self._sp = -np.ones((N, k), int); self._n = np.zeros(N, int); self.k = k
    def _chk(self):
        if _NoLogs.nest_phase: _NoLogs.accessed_in_nest = True; raise AssertionError("5C: гнездо читает память вылазки муравья (лог)")
    def push(self, i, sp):
        self._chk(); row = self._sp[i]; n = self._n[i]
        cur = list(row[:n])
        if sp in cur: cur.remove(sp)
        cur.insert(0, sp); cur = cur[:self.k]; row[:] = -1; row[:len(cur)] = cur; self._n[i] = len(cur)
    def own(self, i):
        self._chk(); return self._sp[i, :self._n[i]].copy()
    def clear(self, idx):
        self._chk(); self._sp[idx] = -1; self._n[idx] = 0

class NestPhase:
    def __enter__(self): _NoLogs.nest_phase = True
    def __exit__(self, *a): _NoLogs.nest_phase = False

@dataclass
class PC(PW):
    feeder_wait: bool = False
    # сытость
    tau_g: float = 15.0
    K_s: float = 30.0
    # интегратор пути
    pi_d: float = 0.05
    pi_a: float = 5.0
    pi_j: float = 0.5
    # зал разведки
    k_mark: int = 1
    tau_h: float = 400.0
    v0: float = 5.0
    v_min: float = 3.0
    r_floor: float = 0.05         # порог чувствительности рецептора: разницы в почти нулевом запахе сытости муравей не различает
    theta: float = 0.03
    beta5: float = 5.0
    p_max5: float = 0.5
    T_dwell: int = 30
    lat: bool = True              # сравнение с соседними пятнами зала: пятно тянет, только если его контраст не меньше, чем у 8 соседей (латеральное торможение)
    sel_pow: float = 3.0          # выбор пятна ∝ (c − θ)^sel_pow (чем больше, тем сильнее тянет к самому контрастному)
    sat_scent: bool = True        # абляция: False — только запах визита
    forager_mark: bool = False    # абляция: сборщики и несущие тоже метят зал разведки (весь путь, кроме дороги домой)
    excl_nb: bool = True         # ...и соседние с ними пятна
    excl_feeder: bool = True      # муравей не пробует пятна, которые сильно пахнут и в зале кормушек («там кормушка»)
    # зал кормушек
    feeder_mode: str = "hall"     # "hall" — зал кормушек; "registry" — абляция: центральный реестр еды (argmax), как в 5A.2
    tau_F: float = 100.0
    F_thr: float = 1.0
    k_F: float = 0.01
    pc_max: float = 0.6
    p_quit: float = 0.5
    free_to_col: bool = True
    T_search: int = 8            # сколько тиков сборщик ищет сироп вокруг цели (по запаху тропы), прежде чем вернуться пустым
    # кворум
    quorum_mode: str = "local"    # "local" — касания; "global" — истинное число патрулирующих в блоке (абляция, чит)
    enc_who: str = "loiter"       # "loiter" — касания с патрулирующими; "noncol" — со всеми не-сборщиками без ноши
    tau_e: float = 10.0
    q_enc: float = 1.7
    T_q5: int = 20
    q_off: float = 0.3
    T_off: int = 60
    # гарнизон
    check: str = "local"          # "local" — проверка отдачи по своей сытости; "none" — без неё; "central" — абляция: центральная (как 5A.2)
    d_up: float = 0.15
    d_abs: float = 0.05           # ...и не меньше чем на d_abs (абсолютно)
    d_drop: float = 0.3
    y_fail: int = 150
    q_fcrowd: float = 3.5         # в блок без запаха гарнизона основателем встаёт, только пока там не тесно (≈ 9 патрулирующих): основатели — малая группа
    gs_dep: float = 1.0
    tau_gs: float = 100.0
    gs_thr: float = 5.0
    ext_V: float = 20.0
    theta_v: float = 0.1          # основатель подтверждается, только если и пятно его блока в зале разведки контрастно (≥ theta_v)
    p_tand: float = 0.5           # подтверждённый вахтёр после смены ведёт новичка (тандем) с вероятностью p_tand·голод, голод = 1 − s
    W_tand: int = 20              # сколько тиков вахтёр ждёт у входа свободного сородича
    q_crowd: float = 6.0          # ...только если в его блоке не тесно: сглаженная частота касаний за смену < q_crowd (≈ 18 патрулирующих)
    tand_c: bool = True          # ...и (если True) только пока пятно блока в зале контрастно (≥ theta_v)
    att_sat: bool = False         # убыль ∝ сытости: p_att·s (сытая колония отпускает вахтёров)
    p_att: float = 0.05           # подтверждённый вахтёр бросает блок после смены с такой вероятностью (естественная убыль)
    q_bel: int = 5                # измерение: убеждение = блок с ≥ q_bel верными вахтёрами
    # ---- 5C.2: четыре исправления; каждое — свой флаг (для абляций). Старый 5C = всё выключено и ext_V=20 (см. OLD5C).
    # По умолчанию (5C.2) включены только (а2) и (в): остальные на сидах настройки не помогли (tune_5c_log.md, results_5c2_ablation.md).
    # (а) голод гонит на разведку: свободный муравей после кормёжки в гнезде с вероятностью h_probe·голод^h_pow идёт проверять пятно зала,
    #     даже слабо контрастное (порог снижен на h_dth·голод); голод = 1 − СВОЯ сытость. Без пятен-кандидатов — просто бродит.
    hunger_explore: bool = False  # (а1) голодные разведчики — на сидах настройки только вредило (см. tune_5c_log.md), по умолчанию выключено
    h_probe: float = 0.1
    h_pow: float = 2.0
    h_dth: float = 0.1
    # (а2) голодный подтверждённый вахтёр (своя сытость после смены < s_hungry) бросает пост с вероятностью h_leave и снова свободен
    hunger_leave: bool = True
    s_hungry: float = 0.2
    h_leave: float = 0.3
    # (б) метка «сытость» — прирост своей сытости за вылазку: S += g_k·max(0, s_после − s_при_уходе) + g_lvl·s_после
    gain_mark: bool = False
    g_k: float = 1.0
    g_lvl: float = 1.0
    g_who: str = "post"            # "all" — прирост метят все; "post" — только стоявшие в блоке (разведчик/вахтёр), бродяги метят уровень
    # (в) «пустая» метка мягче: V += ext_V·множитель; "const" — 1, "sat" — своя сытость s, "hunger" — голод 1 − s
    ext_mode: str = "hunger"
    # (г) основатель в одиночку: разведчик, простоявший T_solo тиков в блоке без запаха гарнизона, с вероятностью p_solo встаёт основателем
    #     сам (без кворума); проверка отдачи — та же, по своей сытости; «кворум пропал» касается только тех, у кого он был
    solo: bool = False
    T_solo: int = 40
    p_solo: float = 0.1
    c_solo: float = 0.3           # ...только если пятно тянуло его хотя бы так сильно (контраст при выборе, своё ощущение)
    rng_burn: int = 0             # измерение шума: сжечь столько случайных чисел в начале (модель та же, другой поток случайностей)

# старый 5C (до исправлений 5C.2) — для сравнения и абляций
OLD5C = dict(hunger_explore=False, hunger_leave=False, gain_mark=False, ext_mode="const", ext_V=20.0, solo=False)
# все четыре исправления включены (значения «включённого» варианта — лучшие из опробованных на сидах настройки)
ALL4 = dict(hunger_explore=True, hunger_leave=True, gain_mark=True, ext_mode="hunger", solo=True)

def run(p: PC, seed: int, rec=None):
    rng = np.random.default_rng(seed)
    if p.rng_burn: rng.random(p.rng_burn)
    N, L = p.N, p.L; Pn = NB * NB
    nest = np.array([L // 2, L // 2]); nest_pl = place_of(*nest)
    zc = [[L // 2, L // 2 - p.zone_dist], [L // 2, L // 2 + p.zone_dist]]
    for k in range(p.decoys): zc.append([L // 2 + (-1) ** k * p.decoy_dist, L // 2])
    zc = np.array(zc)
    zone_map = -np.ones((L, L), int)
    for k, (r0, c0) in enumerate(zc): zone_map[r0 - p.zone_r:r0 + p.zone_r + 1, c0 - p.zone_r:c0 + p.zone_r + 1] = k
    zpl = [place_of(*z) for z in zc]
    pl_map = _pl(*np.meshgrid(np.arange(L), np.arange(L), indexing="ij"))
    centers = np.array([place_center(b) for b in range(Pn)])
    # центральных органов нет: любое обращение к ним — ошибка
    camera = _NoCamera(); registry = _NoCamera(); belief = _NoCamera(); payoff = _NoCamera()
    REG = p.feeder_mode == "registry"
    if REG: reg = np.zeros(Pn); regd = np.exp(-1.0 / p.tau_reg)     # абляция: центральный реестр еды
    pedal = 0
    pos = np.tile(nest, (N, 1)); head = rng.normal(size=(N, 2)); head /= np.linalg.norm(head, axis=1)[:, None]
    state = np.zeros(N, int); carry = np.zeros(N, bool)
    kind = -np.ones(N, int); tpl = -np.ones(N, int)   # 1 вахтёр, 2 сборщик, 3 разведчик-пробник
    held_t = np.zeros(N, int); duty = np.zeros(N, int)
    pick_sp = -np.ones(N, int)
    # интегратор пути: шум на вылазку
    pid = rng.normal(0, p.pi_d, N); pia = np.deg2rad(rng.normal(0, p.pi_a, N))
    mem = _NoLogs(N, p.k_mark); last_blk = -np.ones(N, int)
    sat = np.zeros(N); sat_dep = np.zeros(N)
    # вахтёр
    founder = np.zeros(N, bool); valid = np.zeros(N, bool); s_rec = np.zeros(N); s_ref = np.zeros(N); career0 = np.zeros(N, int); quit_ = np.zeros(N, bool)
    enc = np.zeros(N); enc_sh = np.zeros(N); streak = np.zeros(N, int); low = np.zeros(N, int)
    # залы (физические запахи в гнезде) и запах гарнизона на земле блоков
    V = np.zeros(Pn); S = np.zeros(Pn); F = np.zeros(Pn); GS = np.zeros(Pn)
    dh = np.exp(-1.0 / p.tau_h); dF = np.exp(-1.0 / p.tau_F); dgs = np.exp(-1.0 / p.tau_gs); dG = np.exp(-1.0 / p.tau_g); de = 1.0 / p.tau_e
    G = 0.0
    Tfood = np.zeros((L, L)); syrup = 0.0; pipe = np.zeros(p.T + p.delay + 2)
    CEN = p.check == "central"
    if CEN: fq = 0.0; f_pre = 0.0; xq = 0.0; yq = 0.0; bel_prev = -1; bel_since = 0
    keys = ["frac_pedal", "frac_feeder", "food", "syrup_prod", "n_A", "n_H", "n_P", "n_free", "pedal_est", "hall_est", "gar_n", "conf", "dith_amp",
            "n_h_target", "qema", "n_cand", "sur_flag", "G"]
    out = {k: np.zeros(p.T) for k in keys}
    solo_tried = np.zeros(N, bool); c_pick = np.zeros(N); had_q = np.zeros(N, bool); n_hmis = 0; n_solo = 0; n_hleave = 0
    hist = []; ev_log = []; n_att = 0; n_tand = 0; wait_until = np.zeros(N, int); n_mis = 0; n_quor = 0; n_valid = 0; n_fail = 0; n_drop = 0

    def est_spot(idx, vec):
        """пятно зала по интегратору пути: шумная оценка вектора от гнезда"""
        c, s_ = np.cos(pia[idx]), np.sin(pia[idx])
        v = vec * (1 + pid[idx])[:, None]
        v = np.stack([c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1]], 1) + rng.normal(0, p.pi_j, (len(idx), 2))
        rc = np.clip(np.rint(nest + v).astype(int), 0, L - 1)
        return pl_map[rc[:, 0], rc[:, 1]]

    def depart(idx):
        """уход из гнезда: новая вылазка — новый шум интегратора пути, пустая память"""
        pid[idx] = rng.normal(0, p.pi_d, len(idx)); pia[idx] = np.deg2rad(rng.normal(0, p.pi_a, len(idx)))
        mem.clear(idx); last_blk[idx] = -1; sat_dep[idx] = sat[idx]

    def send(i, spot):
        """отправить муравья к пятну зала: цель — центр блока по шумному вектору"""
        v = (centers[spot] - nest)[None].astype(float)
        b = int(est_spot(np.array([i]), v)[0]); tpl[i] = b; state[i] = 3

    def contrast():
        """что чувствует муравей двумя рецепторами в зале разведки (адаптация к фону зала)"""
        Vm = V.copy(); Sm = S.copy(); Vm[nest_pl] = 0; Sm[nest_pl] = 0
        if Vm.sum() <= 1e-9: return np.zeros(Pn), np.zeros(Pn, bool)
        cand = Vm >= p.v_min
        if p.sat_scent:
            rb = (Sm.sum() + 1e-9) / (Vm.sum() + 1e-9)
            c_ = ((Sm + p.v0 * rb) / (Vm + p.v0) - rb) / (rb + p.r_floor)
        else:
            c_ = Vm / max(Vm[cand].mean() if cand.any() else 1.0, 1e-9) - 1.0
        c_ = np.where(cand, c_, 0.0)
        if p.lat:   # латеральное торможение — по всем пятнам, включая пятно кормушки
            cg = np.pad(c_.reshape(NB, NB), 1, constant_values=-9.0)
            nmax = np.max([cg[1 + dr:1 + dr + NB, 1 + dc:1 + dc + NB] for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc], 0).ravel()
            c_ = np.where(c_ >= nmax, c_, np.minimum(c_, 0.0))
        Fx = reg if REG else F                   # абляция «реестр»: кормушку знает центральный реестр
        if p.excl_feeder and Fx.max() > 0:
            fm = Fx >= 0.1 * Fx.max()
            if p.excl_nb:   # «район кормушки»: пятно кормушки и 8 соседних
                fg = np.pad(fm.reshape(NB, NB), 1)
                fm = np.any([fg[1 + dr:1 + dr + NB, 1 + dc:1 + dc + NB] for dr in (-1, 0, 1) for dc in (-1, 0, 1)], 0).ravel()
            cand = cand & ~fm; c_ = np.where(cand, c_, 0.0)
        return c_, cand

    for t in range(p.T):
        if p.t_rev and t == p.t_rev: pedal = 1 - pedal
        pedal_dead = False
        if p.dead_t and t >= p.dead_t and p.dead_mode == 1: pedal_dead = True
        if p.dead_t and t >= p.dead_t and p.dead_mode == 2: pedal_c = 2
        else: pedal_c = pedal
        feeder = 1 - pedal if pedal_c < 2 else 1
        zid = zone_map[pos[:, 0], pos[:, 1]]
        # ---------- сироп
        npedal = int((zid == pedal_c).sum())
        prod = rng.poisson(p.control_rate) if p.control else (0 if pedal_dead else p.c_syrup * npedal)
        out["syrup_prod"][t] = prod; pipe[t + p.delay] += prod
        syrup = min(syrup * (1 - p.syrup_decay) + pipe[t], p.syrup_cap)
        # ---------- кормёжка у кормушки
        stk = np.where((zid == feeder) & (~carry) & (kind != 1) & (kind != 3))[0]
        if len(stk) and syrup >= 1:
            n_take = min(len(stk), int(syrup)); tk = rng.choice(stk, n_take, replace=False)
            carry[tk] = True; state[tk] = 1; syrup -= n_take
            pick_sp[tk] = est_spot(tk, (pos[tk] - nest).astype(float))
            if REG:
                for i in tk: pick_sp[i] = pl_map[pos[i, 0], pos[i, 1]]
        # ---------- конец вылазок
        fr = np.where((state == 0) & (kind == -1))[0]
        state[fr[rng.random(len(fr)) < p.p_home]] = 1
        dz = np.where((state == 4) & ((kind == 1) | (kind == 3)) & (t - held_t > duty))[0]
        state[dz] = 1; enc_sh[dz] = enc[dz]
        hw = np.where((kind == 2) & (state == 4) & (~carry) & (t - held_t > p.T_search))[0]
        state[hw] = 1
        # ---------- движение
        tgt = np.where((tpl >= 0)[:, None], centers[np.maximum(tpl, 0)], nest)
        goal = np.where((state == 3)[:, None], tgt - pos, nest - pos)
        dist = np.linalg.norm(goal, axis=1)
        directed = (state == 1) | (state == 3)
        u = np.where(directed[:, None], goal / np.maximum(dist, 1e-9)[:, None], head)
        srch = (state == 4) & (kind == 2)                       # сборщик у цели ищет сироп сам: ходит по запаху тропы, не запертый в блоке
        kappa = np.where(directed, p.kh, np.where((state == 4) & ~srch, p.patrol_kp, p.kp))
        w = np.exp(kappa[:, None] * (u @ Dn.T))
        nbr = pos[:, None, :] + D[None]
        ok = (nbr[..., 0] >= 0) & (nbr[..., 0] < L) & (nbr[..., 1] >= 0) & (nbr[..., 1] < L)
        nr = np.clip(nbr[..., 0], 0, L - 1); nc = np.clip(nbr[..., 1], 0, L - 1)
        inblk = pl_map[nr, nc] == tpl[:, None]
        ok = ok & np.where(((state == 4) & ~srch)[:, None], inblk, True)
        ph = np.maximum(1 + p.gamma * Tfood[nr, nc], 0.05)
        w = w * np.where(((state == 0) | srch)[:, None], ph, 1.0) * ok
        sw = w.sum(1); still = sw <= 0
        w = np.where(still[:, None], 1.0 / 8, w / np.maximum(sw, 1e-12)[:, None])
        ch = (rng.random(N)[:, None] > np.cumsum(w, 1)).sum(1).clip(0, 7)
        newp = nbr[np.arange(N), ch]
        pos = np.where(still[:, None], pos, newp); head = np.where(still[:, None], head, Dn[ch])
        pos[state == 5] = nest                                  # вербовщик стоит у входа
        cpl = pl_map[pos[:, 0], pos[:, 1]]
        # ---------- память вылазки: последние k_mark разных блоков (только своя, по интегратору пути)
        if p.forager_mark:
            recm = (pos != nest).any(1) & (((state == 0) | (state == 4)) | ((kind == 2) & (state != 1)) | carry)
        else:
            recm = (~carry) & (kind != 2) & ((state == 0) | (state == 4)) & (pos != nest).any(1)
        chg = np.where(recm & (cpl != last_blk))[0]
        if len(chg):
            sp = est_spot(chg, (pos[chg] - nest).astype(float))
            for i, s_ in zip(chg, sp):
                if s_ != nest_pl: mem.push(i, int(s_))
            last_blk[chg] = cpl[chg]
        # ---------- прибытия в гнездо
        G *= dG
        arr = np.where((state == 1) & (pos == nest).all(1))[0]
        delivered = int(carry[arr].sum()); G += delivered
        if CEN: fq += (delivered - fq) / p.y_tau
        s_now = G / (G + p.K_s)
        def smark(i):
            """сколько запаха «сытость» кладёт метящий: уровень своей сытости или (б) её прирост за вылазку"""
            if not p.sat_scent: return 0.0
            if p.gain_mark and (p.g_who == "all" or kind[i] in (1, 3)): return p.g_k * max(0.0, s_now - sat_dep[i]) + p.g_lvl * s_now
            return s_now
        rnd_order = rng.permutation(arr); cc_ = None
        wx = np.where((state == 5) & (wait_until <= t))[0]
        for r_ in wx: send(int(r_), tpl[r_])
        for i in rnd_order:
            sat[i] = s_now                                  # накормили в гнезде (трофаллаксис)
            if carry[i]:
                if REG: reg[pick_sp[i]] += 1
                else: F[pick_sp[i]] += 1.0                  # зал кормушек: метит только вернувшийся С едой
                if p.forager_mark:
                    for sp_ in mem.own(i): V[sp_] += 1.0; S[sp_] += smark(i)
                carry[i] = False
                if kind[i] == 2 or p.free_to_col:
                    kind[i] = 2; send(i, pick_sp[i]); depart(np.array([i])); continue
                kind[i] = -1
            elif kind[i] == 2:                              # сборщик вернулся пустым
                if p.forager_mark:
                    for sp_ in mem.own(i): V[sp_] += 1.0; S[sp_] += smark(i)
                if rng.random() < p.p_quit: kind[i] = -1; tpl[i] = -1; state[i] = 0; depart(np.array([i])); continue
                send(i, tpl[i]); depart(np.array([i])); continue
            else:                                           # не-сборщик: метит зал разведки
                for sp_ in mem.own(i): V[sp_] += 1.0; S[sp_] += smark(i)
            if kind[i] == 1:                                # вахтёр после смены: своя проверка отдачи
                b = tpl[i]; leave = quit_[i]; ext = False
                if not leave and p.check == "local":
                    if valid[i]:
                        if s_now < (1 - p.d_drop) * s_ref[i]: leave = True; ext = True; n_drop += 1
                        elif p.hunger_leave and s_now < p.s_hungry and rng.random() < p.h_leave: leave = True; n_hleave += 1   # (а) голодный вахтёр уходит
                        else: s_ref[i] = 0.7 * s_ref[i] + 0.3 * s_now
                    else:
                        if cc_ is None: cc_ = contrast()[0]
                        if s_now >= s_rec[i] * (1 + p.d_up) + p.d_abs and cc_[b] >= p.theta_v: valid[i] = True; s_ref[i] = s_now; n_valid += 1; ev_log.append((t, "valid", int(b), round(float(s_rec[i]), 3), round(float(s_now), 3), round(float(cc_[b]), 2)))
                        elif t - career0[i] >= p.y_fail: leave = True; ext = True; n_fail += 1
                if not leave and valid[i] and rng.random() < p.p_att * (s_now if p.att_sat else 1.0): leave = True; n_att += 1
                if leave:
                    if ext and b >= 0: V[b] += p.ext_V * (s_now if p.ext_mode == "sat" else (1.0 - s_now) if p.ext_mode == "hunger" else 1.0)   # угасание: «был тут, а сытости нет»
                    kind[i] = -1; tpl[i] = -1; valid[i] = False; founder[i] = False; quit_[i] = False; had_q[i] = False
                elif valid[i] and enc_sh[i] < p.q_crowd and (not p.tand_c or (cc_ if cc_ is not None else contrast()[0])[b] >= p.theta_v) and rng.random() < p.p_tand * (1 - s_now):    # тандем: ждёт у входа свободного сородича
                    state[i] = 5; wait_until[i] = t + p.W_tand; depart(np.array([i])); continue
                else:
                    send(i, b); depart(np.array([i])); continue
            elif kind[i] == 3:
                kind[i] = -1; tpl[i] = -1
            # свободный: сначала — касание у входа: если там ждёт вахтёр-вербовщик, идёт за ним (тандем)
            state[i] = 0; tpl[i] = -1
            depart(np.array([i]))
            wt = np.where(state == 5)[0]
            if len(wt):
                r_ = int(wt[0]); b = tpl[r_]
                kind[i] = 1; valid[i] = True; founder[i] = False; s_rec[i] = s_now; s_ref[i] = s_now; career0[i] = t; quit_[i] = False; had_q[i] = False
                send(i, b); send(r_, b); n_tand += 1; continue
            if REG:
                if reg.max() > 0.02:
                    yb = int(np.argmax(reg)); pcol = min(p.pc_max, p.k_F * reg.max() * p.tau_F / p.tau_reg)
                    if rng.random() < pcol: kind[i] = 2; send(i, yb); continue
            elif F.max() >= p.F_thr:
                pcol = min(p.pc_max, p.k_F * F.max())
                if rng.random() < pcol:
                    cf = np.where(F >= p.F_thr, F, 0.0); kind[i] = 2; send(i, int(rng.choice(Pn, p=cf / cf.sum()))); continue
            c_, cand = contrast()
            wgt = np.maximum(c_ - p.theta, 0.0)
            if wgt.sum() > 0:
                pt = min(p.p_max5, p.beta5 * wgt.max())
                if rng.random() < pt:
                    wq = wgt ** p.sel_pow; kind[i] = 3; sp_ = int(rng.choice(Pn, p=wq / wq.sum())); c_pick[i] = c_[sp_]; send(i, sp_); n_mis += 1; continue
            if p.hunger_explore and cand.any():     # (а) голод: своя сытость низкая — идёт проверять и слабые пятна
                hg = 1.0 - sat[i]
                if rng.random() < p.h_probe * hg ** p.h_pow:
                    wh = np.where(cand, np.maximum(c_ - p.theta + p.h_dth * hg, 0.0), 0.0) ** p.sel_pow
                    if wh.sum() <= 0: wh = cand.astype(float)
                    kind[i] = 3; sp_ = int(rng.choice(Pn, p=wh / wh.sum())); c_pick[i] = c_[sp_]; send(i, sp_); n_mis += 1; n_hmis += 1
        if len(arr):
            h = rng.normal(size=(len(arr), 2)); head[arr] = h / np.linalg.norm(h, axis=1)[:, None]
        # ---------- прибытие на место задания
        en = np.where(state == 3)[0]
        if len(en):
            av = en[cpl[en] == tpl[en]]
            state[av] = 4; held_t[av] = t
            for i in av:
                if kind[i] == 3: duty[i] = p.T_dwell + rng.integers(0, 40); enc[i] = 0.0; streak[i] = 0; solo_tried[i] = False
                elif kind[i] == 1: duty[i] = p.T_duty + rng.integers(0, p.duty_jit); low[i] = 0
        # ---------- касания и кворум
        pat = np.where((state == 4) & ((kind == 1) | (kind == 3)))[0]
        if len(pat):
            if p.enc_who == "loiter": oth = pat
            else: oth = np.where((~carry) & (kind != 2) & (pos != nest).any(1))[0]
            if p.quorum_mode == "local":
                dd = np.abs(pos[pat][:, None, :] - pos[oth][None, :, :]).max(2)
                same = (cpl[pat][:, None] == cpl[oth][None, :]) & (dd <= 1) & (pat[:, None] != oth[None, :])
                ne = same.sum(1).astype(float)
            else:
                nb_ = np.bincount(cpl[oth], minlength=Pn); ne = (nb_[cpl[pat]] - 1) * 9.0 / 25.0   # абляция-чит: истинное число в блоке, в тех же единицах (ожидаемые касания)
            enc[pat] += de * (ne - enc[pat])
            hi = enc[pat] >= p.q_enc
            streak[pat] = np.where(hi, streak[pat] + 1, 0)
            for j, i in enumerate(pat):
                b = cpl[i]
                if kind[i] == 3 and streak[i] >= p.T_q5 and enc[i] < (p.q_crowd if GS[b] >= p.gs_thr else p.q_fcrowd):     # кворум (и не тесно): разведчик становится вахтёром
                    kind[i] = 1; tpl[i] = b; held_t[i] = t; duty[i] = p.T_duty + rng.integers(0, p.duty_jit); n_quor += 1
                    founder[i] = GS[b] < p.gs_thr; valid[i] = (not founder[i]) or p.check != "local"
                    s_rec[i] = sat_dep[i]; s_ref[i] = sat_dep[i]; career0[i] = t; low[i] = 0; quit_[i] = False; had_q[i] = True
                elif kind[i] == 3 and p.solo and not solo_tried[i] and t - held_t[i] >= p.T_solo:    # (г) основатель в одиночку
                    solo_tried[i] = True
                    if GS[b] < p.gs_thr and b == tpl[i] and c_pick[i] >= p.c_solo and rng.random() < p.p_solo:
                        kind[i] = 1; held_t[i] = t; duty[i] = p.T_duty + rng.integers(0, p.duty_jit); n_solo += 1
                        founder[i] = True; valid[i] = p.check != "local"
                        s_rec[i] = sat_dep[i]; s_ref[i] = sat_dep[i]; career0[i] = t; low[i] = 0; quit_[i] = False; had_q[i] = False
                elif kind[i] == 1:
                    if not valid[i] and GS[b] >= p.gs_thr: valid[i] = True; s_ref[i] = max(s_ref[i], sat_dep[i])
                    if enc[i] >= p.q_enc: had_q[i] = True
                    if p.solo and not had_q[i]: low[i] = 0          # (г) у одиночки кворума не было — пропасть нечему
                    else: low[i] = low[i] + 1 if enc[i] < p.q_off else 0
                    if low[i] >= p.T_off: quit_[i] = True; state[i] = 1     # кворум пропал: домой и бросить
            gv = pat[(kind[pat] == 1) & valid[pat] & (state[pat] == 4)]
            np.add.at(GS, cpl[gv], p.gs_dep)
        # ---------- феромон тропы
        hc = np.where((state == 1) & carry)[0]
        np.add.at(Tfood, (pos[hc, 0], pos[hc, 1]), p.q_food)
        Tfood *= (1 - p.evap); Tfood[:] = diffuse(Tfood, p.diff); np.clip(Tfood, 0, p.Tmax, out=Tfood)
        # ---------- гнездо: только испарение запахов (ничего не считает и не читает)
        with NestPhase():
            V *= dh; S *= dh; F *= dF; GS *= dgs
            if REG: reg *= regd
        # ---------- абляция: центральная проверка отдачи (как в 5A.2) — чит, только для сравнения
        gcount = np.bincount(tpl[(kind == 1) & (tpl >= 0)], minlength=Pn)
        if CEN:
            bb = int(np.argmax(gcount)) if gcount.max() >= p.q_bel else -1
            if bb != bel_prev: bel_since = t; xq = yq = 0.0; f_pre = fq; bel_prev = bb
            if bb >= 0:
                xq += (float(((kind == 1) & (state == 4) & (tpl == bb)).sum()) - xq) / p.y_tau; yq += (delivered - yq) / p.y_tau
                if t % 10 == 0 and t - bel_since >= p.y_age and xq >= 4.0 and (yq - f_pre) / xq < p.y_min:
                    gi = np.where((kind == 1) & (tpl == bb))[0]; quit_[gi] = True; state[gi[state[gi] == 4]] = 1
                    V[bb] += p.ext_V; bel_prev = -1
        # ---------- измерение (наблюдатель; колония этого не видит)
        bb = int(np.argmax(gcount)); out["gar_n"][t] = gcount[bb]
        out["pedal_est"][t] = bb if gcount[bb] >= p.q_bel else -1
        if t % 10 == 0:
            c_, cand = contrast(); out["n_cand"][t:t + 10] = cand.sum()
            he = int(np.argmax(np.where(cand, c_, -9))); out["hall_est"][t:t + 10] = he if cand.any() and c_[he] >= p.theta else -1
            if t % 200 == 0: hist.append((t, c_.copy(), V.copy(), S.copy(), F.copy(), GS.copy()))
        zid = zone_map[pos[:, 0], pos[:, 1]]
        out["frac_pedal"][t] = (zid == pedal_c).sum() / N; out["frac_feeder"][t] = (zid == feeder).sum() / N
        out["food"][t] = delivered; out["G"][t] = G
        out["n_A"][t] = (kind == 1).sum(); out["n_H"][t] = (kind == 2).sum(); out["n_P"][t] = (kind == 3).sum()
        out["n_free"][t] = ((kind == -1) & (state == 0)).sum()
        gb = (kind == 1) & (tpl == bb); out["conf"][t] = (valid & gb).sum() / max(gb.sum(), 1)
        if rec is not None:
            rec(t, dict(pos=pos.copy(), state=state.copy(), kind=kind.copy(), carry=carry.copy(), pedal=pedal, V=V.copy(), S=S.copy(), F=F.copy(), GS=GS.copy(), G=G))
    out["zpl"] = zpl; out["nest_pl"] = nest_pl; out["sur_events"] = []; out["maps"] = hist
    out["ev_log"] = ev_log; out["n_mis"] = n_mis; out["n_quor"] = n_quor; out["n_valid"] = n_valid; out["n_fail"] = n_fail; out["n_drop"] = n_drop; out["n_att"] = n_att; out["n_tand"] = n_tand
    out["n_hmis"] = n_hmis; out["n_solo"] = n_solo; out["n_hleave"] = n_hleave
    return out
