"""Агентная модель эксперимента Левина: муравьи, педаль (зона A) и кормушка (зона B).
Зоны физически слева (L) и справа (R) от гнезда. Роль «педаль/кормушка» задаётся извне
и в момент реверсала меняется местами; муравьи заранее не знают, какая зона какая."""
import numpy as np
from dataclasses import dataclass, field

@dataclass
class P:
    N: int = 100
    L: int = 41
    zone_r: int = 2          # зона = квадрат (2r+1)^2
    zone_dist: int = 10      # расстояние от гнезда до центра зоны
    T: int = 8000
    t_rev: int = 4000        # момент реверсала (None/0 — нет)
    c_syrup: float = 0.1     # сироп на B за тик на одного муравья в A
    syrup_cap: float = 30.0
    syrup_decay: float = 0.0  # порча/высыхание сиропа за тик
    p_leave: float = 0.05    # вероятность покинуть зону за тик
    kp: float = 1.5          # персистентность курса (исследование)
    kh: float = 3.0          # смещение к гнезду при возврате
    gamma: float = 5.0       # чувствительность к феромону
    q_food: float = 1.0      # феромон еды, который кладёт носильщик за тик
    evap: float = 0.003
    diff: float = 0.1
    Tmax: float = 10.0
    alpha: float = 0.05      # прирост сытости за единицу еды
    delta: float = 0.01      # убыль сытости за тик (потребление)
    tau_b: float = 100.0     # постоянная времени базовой линии сытости
    tau_e: float = 30.0      # постоянная времени следа «я был в зоне»
    eta: float = 2.0         # скорость обучения (трёхфакторное правило)
    q_mark: float = 0.2      # ARCH2: постоянная метка за тик
    arch: int = 3
    signed: bool = True
    control: bool = False    # сироп случайный, не зависит от муравьёв
    control_rate: float = 1.0
    snapshot: bool = False
    # --- стабилизаторы (арх. 4=3a, 5=3b, 6=3c) ---
    S_star: float = 2.8      # уставка сытости
    w_h: float = 0.4         # ширина сигмоиды «голода»
    sig_tau: float = 500.0   # окно скользящего σ награды
    budget: float = 150.0    # суммарный положительный вес обученных полей
    lam: float = 0.0005      # скорость интегрального регулятора коэффициента усиления G
    G0: float = 1.0
    Gmax: float = 4.0
    # --- «мир без остановок» (по умолчанию выключен, старые результаты не меняются) ---
    walk: bool = False       # True: никто не останавливается в зонах; считается каждый, кто пробегает
    walk_wait: bool = True   # True: в кормушке можно стоять в ожидании сиропа (только там); False: только на ходу
    p_home: float = 0.01     # вероятность закончить вылазку за тик (в мире без остановок)

D = np.array([(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)])
Dn = D / np.linalg.norm(D, axis=1)[:, None]

def diffuse(F, d):
    Fp = np.pad(F, 1)
    nb = Fp[:-2,1:-1] + Fp[2:,1:-1] + Fp[1:-1,:-2] + Fp[1:-1,2:]
    return F + d * (nb / 4 - F)

def run(p: P, seed: int):
    rng = np.random.default_rng(seed)
    N, L = p.N, p.L
    nest = np.array([L//2, L//2])
    zc = np.array([[L//2, L//2 - p.zone_dist], [L//2, L//2 + p.zone_dist]])  # 0 = левая, 1 = правая
    zone_map = -np.ones((L, L), int)
    for k in range(2):
        zone_map[zc[k,0]-p.zone_r:zc[k,0]+p.zone_r+1, zc[k,1]-p.zone_r:zc[k,1]+p.zone_r+1] = k
    pedal = 0  # какая зона сейчас педаль (кормушка — другая)
    pos = np.tile(nest, (N, 1))
    head = rng.normal(size=(N, 2)); head /= np.linalg.norm(head, axis=1)[:, None]
    state = np.zeros(N, int)       # 0 — ищет, 1 — идёт домой, 2 — стоит в зоне
    zone = -np.ones(N, int)
    carry = np.zeros(N, bool)
    e = np.zeros((N, 2))           # следы «стоял в зоне k»
    Tfood = np.zeros((L, L)); Tz = np.zeros((2, L, L)); TG = np.zeros((L, L))
    S = 0.0; Sb = 0.0; syrup = 0.0; sig2 = 0.1; G = p.G0
    out = {k: np.zeros(p.T) for k in ["G", "Tpos", "frac_pedal", "frac_feeder", "food", "S", "syrup_prod", "frac_left", "frac_right"]}
    ed = np.exp(-1.0 / p.tau_e)
    snap = {}
    for t in range(p.T):
        if p.t_rev and t == p.t_rev:
            pedal = 1 - pedal
        feeder = 1 - pedal
        # 1. сироп
        zon = zone_map[pos[:, 0], pos[:, 1]]
        if p.walk:   # все, кто сейчас на клетках педали (в том числе пробегающие)
            npedal = int((zon == pedal).sum())
            e[zon == 0, 0] = 1.0; e[zon == 1, 1] = 1.0
            # подхват сиропа на ходу: свободный муравей без ноши на клетке кормушки
            run_ = np.where((state == 0) & (zon == feeder) & (~carry))[0]
            if len(run_) and syrup >= 1:
                tk = rng.choice(run_, min(len(run_), int(syrup)), replace=False)
                carry[tk] = True; state[tk] = 1; syrup -= len(tk)
        else:
            npedal = int(((state == 2) & (zone == pedal)).sum())
        prod = rng.poisson(p.control_rate) if p.control else p.c_syrup * npedal
        syrup = min(syrup * (1 - p.syrup_decay) + prod, p.syrup_cap)
        out["syrup_prod"][t] = prod
        # 2. стоящие в зонах
        st = np.where(state == 2)[0]
        for k in (0, 1):
            e[st[zone[st] == k], k] = 1.0
        # кормёжка в зоне-кормушке
        cand = st[(zone[st] == feeder) & (~carry[st])]
        if len(cand) and syrup >= 1:
            n_take = min(len(cand), int(syrup))
            taker = rng.choice(cand, n_take, replace=False)
            carry[taker] = True; state[taker] = 1; syrup -= n_take
        # уход из зоны
        st = np.where(state == 2)[0]
        leave = st[rng.random(len(st)) < p.p_leave]
        state[leave] = 1; zone[leave] = -1
        # 3. движение
        mv = np.where(state < 2)[0]
        if len(mv):
            to_nest = nest - pos[mv]
            dist = np.linalg.norm(to_nest, axis=1)
            u = np.where((state[mv] == 1)[:, None], to_nest / np.maximum(dist, 1e-9)[:, None], head[mv])
            kappa = np.where(state[mv] == 1, p.kh, p.kp)
            w = np.exp(kappa[:, None] * (u @ Dn.T))
            nbr = pos[mv][:, None, :] + D[None]
            ok = (nbr[..., 0] >= 0) & (nbr[..., 0] < L) & (nbr[..., 1] >= 0) & (nbr[..., 1] < L)
            nr = np.clip(nbr[..., 0], 0, L-1); nc = np.clip(nbr[..., 1], 0, L-1)
            Pcomb = Tfood + Tz.sum(0) + TG
            if p.arch in (4, 6):   # голод управляет считыванием обученных следов
                hung = 1.0 / (1.0 + np.exp((S - p.S_star) / p.w_h))
                Pcomb = Tfood + hung * (Tz.sum(0) + TG)
            if p.arch == 7:        # 3c: считывается только положительная часть, усиление G — по голоду
                Pcomb = Tfood + G * np.maximum(Tz, 0).sum(0)
            elif p.arch == 8:      # 3c': контраст между зонами
                Pcomb = Tfood + G * np.abs(Tz[0] - Tz[1])
            ph = np.maximum(1 + p.gamma * Pcomb[nr, nc], 0.05)
            w = w * np.where((state[mv] == 0)[:, None], ph, 1.0) * ok
            w /= w.sum(1)[:, None]
            ch = (rng.random(len(mv))[:, None] > np.cumsum(w, 1)).sum(1).clip(0, 7)
            pos[mv] = nbr[np.arange(len(mv)), ch]
            head[mv] = Dn[ch]
        # прибытия
        arrive_nest = np.where((state == 1) & (pos == nest).all(1))[0]
        delivered = int(carry[arrive_nest].sum())
        carry[arrive_nest] = False; state[arrive_nest] = 0
        h = rng.normal(size=(len(arrive_nest), 2)); head[arrive_nest] = h / np.linalg.norm(h, axis=1)[:, None]
        sr = np.where(state == 0)[0]
        zid = zone_map[pos[sr, 0], pos[sr, 1]]
        inz = sr[zid >= 0]
        if p.walk:
            gh = sr[rng.random(len(sr)) < p.p_home]; state[gh] = 1   # конец вылазки
            sr = np.where(state == 0)[0]; zid = zone_map[pos[sr, 0], pos[sr, 1]]
            inz = sr[zid == feeder] if p.walk_wait else sr[:0]       # стоять можно только в кормушке
        state[inz] = 2; zone[inz] = zone_map[pos[inz, 0], pos[inz, 1]]
        # 4. сытость (общий сигнал, трофаллаксис)
        S = S * (1 - p.delta) + p.alpha * delivered
        Sb += (S - Sb) / p.tau_b
        r = S - Sb
        if p.arch in (7, 8):
            G = float(np.clip(G + p.lam * (p.S_star - S), 0.0, p.Gmax))
        # 5. феромоны
        home = np.where(state == 1)[0]
        hc = home[carry[home]]
        np.add.at(Tfood, (pos[hc, 0], pos[hc, 1]), p.q_food)
        if p.arch == 1:        # общий сигнал без следа: все метят «где сейчас»
            np.add.at(TG, (pos[:, 0], pos[:, 1]), p.eta * r * 0.1)
        elif p.arch == 2:      # след без награды: метка безусловна
            for k in (0, 1):
                hh = home[e[home, k] > 0.05]
                np.add.at(Tz[k], (pos[hh, 0], pos[hh, 1]), p.q_mark * e[hh, k])
        elif p.arch in (3, 4, 5, 6, 7, 8):      # след × награда
            rr = r
            if p.arch in (5, 6):   # награда, нормированная на скользящее σ
                sig2 = sig2 + (r * r - sig2) / p.sig_tau
                rr = r / (np.sqrt(sig2) + 0.05)
            for k in (0, 1):
                hh = home[e[home, k] > 0.05]
                np.add.at(Tz[k], (pos[hh, 0], pos[hh, 1]), p.eta * e[hh, k] * rr)
        for F in (Tfood, TG, Tz[0], Tz[1]):
            F *= (1 - p.evap)
        Tfood[:] = diffuse(Tfood, p.diff); TG[:] = diffuse(TG, p.diff)
        for k in (0, 1):
            Tz[k] = diffuse(Tz[k], p.diff)
        np.clip(Tfood, 0, p.Tmax, out=Tfood)
        # обученные поля могут быть знакопеременными (как веса: торможение/усиление)
        lo = -p.Tmax if p.signed else 0.0
        np.clip(TG, lo, p.Tmax, out=TG); np.clip(Tz, lo, p.Tmax, out=Tz)
        if p.arch in (5, 6):   # синаптическое масштабирование: бюджет суммарного положительного веса
            pos_sum = np.maximum(Tz, 0).sum()
            if pos_sum > p.budget:
                Tz[:] = np.where(Tz > 0, Tz * (p.budget / pos_sum), Tz)
        e *= ed
        # 6. метрики
        stand = state == 2
        if p.walk:   # в мире без остановок считаем всех на клетках зоны
            zn = zone_map[pos[:, 0], pos[:, 1]]; stand = zn >= 0; zone_m = zn
        else: zone_m = zone
        zone, zone_save = zone_m, zone
        out["frac_pedal"][t] = (stand & (zone == pedal)).sum() / N
        out["frac_feeder"][t] = (stand & (zone == feeder)).sum() / N
        out["frac_left"][t] = (stand & (zone == 0)).sum() / N
        out["frac_right"][t] = (stand & (zone == 1)).sum() / N
        zone = zone_save
        out["food"][t] = delivered; out["S"][t] = S; out["G"][t] = G; out["Tpos"][t] = np.maximum(Tz, 0).sum()
        if p.snapshot and (t == (p.t_rev or p.T) - 1 or t == p.T - 1):
            dens = np.zeros((L, L)); np.add.at(dens, (pos[:, 0], pos[:, 1]), 1)
            snap[t] = dict(Tfood=Tfood.copy(), Tz=Tz.copy(), TG=TG.copy(), dens=dens, zone_map=zone_map.copy(), pedal=pedal)
    out["snap"] = snap
    return out
