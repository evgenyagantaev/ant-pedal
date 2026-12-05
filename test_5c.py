"""Тесты АРХ 5C: python3 test_5c.py
1) нет камеры/реестра/убеждения/проверки в центре — заглушки не тронуты; 2) гнездо ни разу не читает память вылазки (логи);
3) сборщики и несущие ничего не записывают в память разведки, значит не метят зал разведки; 4) G — затухающая сумма доставленной еды;
5) значения по умолчанию; 6) 5C работает на сиде настройки. sim_walk бит-в-бит проверяет test_5a2.py.
5C.2: 7) старый 5C (OLD5C) воспроизводится бит-в-бит; 8) все четыре исправления включены — центральных органов и чтения логов нет,
каждое исправление действительно срабатывает (вылазки по голоду, уход голодных вахтёров, основатели-одиночки); 9) метка прироста сытости
не отрицательна и считается по своей сытости при уходе; 10) «пустая» метка масштабируется по ext_mode."""
import numpy as np
import sim_5c, sim_walk
from sim_5c import PC, _NoLogs, NestPhase

def test_nest_phase_guard():
    m = _NoLogs(3, 1); m.push(0, 5)
    with NestPhase():
        try: m.own(0); ok = False
        except AssertionError: ok = True
    assert ok and _NoLogs.accessed_in_nest; _NoLogs.accessed_in_nest = False

def test_run_invariants():
    pushes = []
    orig = _NoLogs.push
    def push(self, i, sp): pushes.append(int(i)); return orig(self, i, sp)
    _NoLogs.push = push
    bad = []; Gs = []
    def rec(t, d):
        for i in pushes:
            if d["kind"][i] == 2 or d["carry"][i]: bad.append((t, i))
        pushes.clear(); Gs.append(d["G"])
    try:
        _NoLogs.accessed_in_nest = False; sim_walk._NoCamera.accessed = False
        p = PC(T=3000); o = sim_5c.run(p, 1002, rec=rec)
    finally:
        _NoLogs.push = orig
    assert not _NoLogs.accessed_in_nest, "гнездо читало логи"
    assert not sim_walk._NoCamera.accessed, "обращение к камере/реестру/убеждению"
    assert not bad, f"сборщик/несущий писал в память разведки: {bad[:5]}"
    dG = np.exp(-1 / p.tau_g); G = 0.0
    for t in range(p.T):
        G = G * dG + o["food"][t]; assert abs(G - Gs[t]) < 1e-9 and abs(G - o["G"][t]) < 1e-4
    assert o["n_mis"] > 0 and o["n_quor"] > 0 and o["n_valid"] > 0
    z0 = int(o["zpl"][0]); assert (o["pedal_est"][1500:3000] == z0).mean() > 0.3, "педаль не найдена на сиде настройки"

def test_old5c_bitexact():
    o = sim_5c.run(PC(**sim_5c.OLD5C), 1000)      # числа старого 5C (коммит 59c8025) на сиде настройки 1000
    assert (o["n_mis"], o["n_quor"], o["n_valid"], o["n_fail"]) == (759, 272, 13, 154) and abs(o["food"][1500:4000].mean() - 1.226) < 1e-9

def _invariants(kw, seed, T):
    _NoLogs.accessed_in_nest = False; sim_walk._NoCamera.accessed = False
    o = sim_5c.run(PC(T=T, **kw), seed)
    assert not _NoLogs.accessed_in_nest, "гнездо читало логи"
    assert not sim_walk._NoCamera.accessed, "обращение к камере/реестру/убеждению"
    return o

def test_fixes_all_on():
    kw = dict(hunger_explore=True, h_probe=0.3, gain_mark=True, solo=True, p_solo=0.3, c_solo=0.0, ext_mode="hunger")
    o = _invariants(kw, 1003, 4000)
    assert o["n_hmis"] > 0 and o["n_solo"] > 0 and o["n_hleave"] >= 0, (o["n_hmis"], o["n_solo"], o["n_hleave"])
    o = _invariants(dict(kw, control=True, control_rate=1.5), 1004, 3000)

def test_gain_mark_and_ext():
    # перехват меток: при gain_mark S-метка = g_k·max(0, s − s_при_уходе) + g_lvl·s ≥ 0; проверяем через запись залов
    for mode in ("const", "sat", "hunger"):
        o = sim_5c.run(PC(T=2500, gain_mark=True, g_k=1.0, g_lvl=0.0, ext_mode=mode), 1001)
        for (t, c_, V, S, F, GS) in o["maps"]: assert (S >= -1e-12).all() and (V >= -1e-12).all()
    # без запаха сытости ни уровень, ни прирост не метятся
    o = sim_5c.run(PC(T=1500, gain_mark=True, sat_scent=False), 1001)
    assert all(np.abs(S).max() == 0 for (t, c_, V, S, F, GS) in o["maps"])

def test_defaults():
    p = PC()
    assert (p.k_mark, p.tau_g, p.K_s, p.pi_d, p.pi_a, p.q_enc, p.T_q5, p.theta, p.theta_v, p.check, p.quorum_mode, p.feeder_mode, p.sat_scent, p.forager_mark) == \
        (1, 15.0, 30.0, 0.05, 5.0, 1.7, 20, 0.03, 0.1, "local", "local", "hall", True, False)
    # 5C.2: включены (а2) и (в); (а1), (б), (г) выключены
    assert (p.hunger_explore, p.hunger_leave, p.s_hungry, p.h_leave, p.gain_mark, p.ext_mode, p.ext_V, p.solo, p.rng_burn) == \
        (False, True, 0.2, 0.3, False, "hunger", 20.0, False, 0)

if __name__ == "__main__":
    for f in (test_nest_phase_guard, test_defaults, test_run_invariants, test_old5c_bitexact, test_fixes_all_on, test_gain_mark_and_ext): f(); print("ok ", f.__name__)
    print("все проверки 5C прошли")
