"""Тесты АРХ 5C: python3 test_5c.py
1) нет камеры/реестра/убеждения/проверки в центре — заглушки не тронуты; 2) гнездо ни разу не читает память вылазки (логи);
3) сборщики и несущие ничего не записывают в память разведки, значит не метят зал разведки; 4) G — затухающая сумма доставленной еды;
5) значения по умолчанию; 6) 5C работает на сиде настройки. sim_walk бит-в-бит проверяет test_5a2.py."""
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

def test_defaults():
    p = PC()
    assert (p.k_mark, p.tau_g, p.K_s, p.pi_d, p.pi_a, p.q_enc, p.T_q5, p.theta, p.theta_v, p.check, p.quorum_mode, p.feeder_mode, p.sat_scent, p.forager_mark) == \
        (1, 15.0, 30.0, 0.05, 5.0, 1.7, 20, 0.03, 0.1, "local", "local", "hall", True, False)

if __name__ == "__main__":
    for f in (test_nest_phase_guard, test_defaults, test_run_invariants): f(); print("ok ", f.__name__)
    print("все проверки 5C прошли")
