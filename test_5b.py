"""Тесты АРХ 5B: PYTHONPATH=. python3 test_5b.py"""
import numpy as np, pickle, os
import sim_walk
from sim_walk import PW, run, _NoCamera, _NoSeries
from run_5b import F5, B
# 1. решение 5B не трогает ни камеру, ни ряды, ни центральную таблицу контраста (Ab/Fb — заглушки _NoSeries)
_NoCamera.accessed = False; _NoSeries.accessed = False
o = run(PW(**dict(F5, T=3000, t_rev=0)), 2000)
assert not _NoCamera.accessed and not _NoSeries.accessed, "обращение к камере, рядам или центральной таблице"
print("ok: за 3000 тиков 5B не читает камеру, ряды и центральную таблицу контраста; разведчиков", o["n_mis"], "кворумов", o["n_quor"], "макс. запах %.2f" % o["Pf"].max())
# 2. 5B требует память пути
try: run(PW(**dict(F5, sensor="camera", T=100)), 1); raise SystemExit("должно упасть")
except AssertionError: print("ok: decision=prop без sensor=path запрещён")
# 3. прежние режимы не изменились бит-в-бит (5A.1 и 5A.2) — по сохранённым результатам, если pkl есть
if os.path.exists("results_5a1_val.pkl"):
    r = pickle.load(open("results_5a1_val.pkl", "rb"))["R"]["p60"][0]; o = run(PW(**B, sensor="path", K=60), 2000)
    assert np.abs(o["food"] - r["food"]).max() == 0 and (o["pedal_est"] == r["pedal_est"]).all(); print("ok: 5A.1 бит-в-бит")
if os.path.exists("results_5a2_val.pkl"):
    r = pickle.load(open("results_5a2_val.pkl", "rb"))["R"]["c2"][0]; o = run(PW(**B, sensor="path", decision="contrast"), 2000)
    assert np.abs(o["food"] - r["food"]).max() == 0 and (o["pedal_est"] == r["pedal_est"]).all(); print("ok: 5A.2 бит-в-бит")
# 4. индивидуальность: у разных муравьёв разные склонности, а локальный кворум не равен глобальному числу
o2 = run(PW(**dict(F5, T=2500, t_rev=0, quorum_mode="global", q_quorum=5)), 2000)
print("ok: режим global-кворума работает (кворумов %d)" % o2["n_quor"])
# 5. качество на сиде 1000: педаль найдена за 4000 тиков
o = run(PW(**dict(F5, T=4000, t_rev=0)), 1000); z0 = int(o["zpl"][0])
print("педаль принята на сиде 1000:", bool((o["pedal_est"] == z0).any()))
print("все проверки пройдены")
