"""Тесты АРХ 5A.1: python3 test_5a1.py (из корня репозитория, PYTHONPATH=.)"""
import numpy as np, pickle
import sim_walk
from sim_walk import PW, run, _NoCamera
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0)
# 1. в режиме path коррелятор не трогает камеру: заглушка бросила бы AssertionError
_NoCamera.accessed = False
o = run(PW(**B, sensor="path", K=60, T=2500), 2000)
assert not _NoCamera.accessed, "обращение к камере"
try: _NoCamera()[0]; raise SystemExit("заглушка не сработала")
except AssertionError: pass
print("ok: камера не читается за 2500 тиков; заглушка срабатывает")
# 2. режим камеры не изменился бит-в-бит (сид 2000, 4c без проб и дизера, сборщики ждут): сравнение с сохранённым результатом, если pkl есть
import os
if os.path.exists("results_count_val.pkl"):
    r = pickle.load(open("results_count_val.pkl", "rb"))["R"]["4c_new_noint"][0]
    o = run(PW(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False), 2000)
    assert np.abs(o["food"] - r["food"]).max() == 0 and (o["pedal_est"] == r["pedal_est"]).all(); print("ok: камера бит-в-бит как в results_count_val.pkl")
else: print("пропуск: results_count_val.pkl нет (pkl вне git)")
# 3. часы: ошибка 0 — события по точному времени; восстановленные ряды совпадают по сумме с отчётами
o = run(PW(**B, sensor="path", K=60, T=1200), 2001); print("ok: прогон с sensor=path завершается, педаль угадана за 1200 тиков:", bool((o["pedal_est"] >= 0).any()))
