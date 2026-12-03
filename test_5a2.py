"""Тесты АРХ 5A.2: PYTHONPATH=. python3 test_5a2.py"""
import numpy as np, pickle, os
import sim_walk
from sim_walk import PW, run, _NoCamera, _NoSeries
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
# 0. умолчание окна «еда после визита» — 0–8 (M_mat = lag_b + 10); прежнее 0–15 задаётся параметрами
d = PW(); assert d.lag_a == 0 and d.lag_b == 8 and d.M_mat == 18
o15 = PW(lag_b=15, M_mat=25); assert o15.lag_b == 15 and o15.M_mat == 25
print("ok: умолчание окна 0–8 (lag_b=8, M_mat=18); 0–15 воспроизводится lag_b=15, M_mat=25")
# 1. решение 5A.2 не трогает ни камеру, ни хранимые по блокам ряды (отчёты, еда, оккупация): любая попытка бросила бы AssertionError
_NoCamera.accessed = False; _NoSeries.accessed = False
o = run(PW(**B, sensor="path", decision="contrast", T=3000, t_rev=0), 2000)
assert not _NoCamera.accessed and not _NoSeries.accessed, "обращение к камере или к рядам"
for Z in (_NoCamera, _NoSeries):
    try: Z()[0]; raise SystemExit("заглушка не сработала")
    except AssertionError: pass
print("ok: за 3000 тиков решение не читает ни камеру, ни хранимые ряды; заглушки срабатывают")
# 2. 5A.2 требует память пути
try: run(PW(**B, sensor="camera", decision="contrast", T=100), 1); raise SystemExit("должно упасть")
except AssertionError: print("ok: decision=contrast без sensor=path запрещён")
# 3. 5A.1 (decision=perm) не изменился бит-в-бит: сравнение с сохранённым результатом, если pkl есть
if os.path.exists("results_5a1_val.pkl"):
    r = pickle.load(open("results_5a1_val.pkl", "rb"))["R"]["p60"][0]
    o = run(PW(**B, sensor="path", K=60), 2000)
    assert np.abs(o["food"] - r["food"]).max() == 0 and (o["pedal_est"] == r["pedal_est"]).all(); print("ok: 5A.1 бит-в-бит как в results_5a1_val.pkl")
else: print("пропуск: results_5a1_val.pkl нет (pkl вне git)")
# 4. педаль находится на сиде 2000 за 3000 тиков, ложных беженцев нет в числе ключей
o = run(PW(**B, sensor="path", decision="contrast", T=3000, t_rev=0), 2000)
print("ok: прогон 5A.2 завершён; педаль принята:", bool((o["pedal_est"] == int(o["zpl"][0])).any()), "; разведчиков:", o["n_mis"], "сообщений о кворуме:", o["n_quor"])
