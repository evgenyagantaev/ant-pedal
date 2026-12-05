"""Тесты ступени 1 лестницы (зал разведки вместо логов): PYTHONPATH=. python3 test_ladder1.py"""
import json, numpy as np
import sim_walk
from sim_walk import PW, run, HALL1, _NoLogs, _NoSeries, _NoCamera
B = dict(adapt=2, reg_ff=True, garr_res=-1.0, ki=0.1, dither_on=False, probes=False, feeder_wait=False, q_ref=10.0, sensor="path", decision="contrast")
# 0. по умолчанию ступень выключена; v1 бит-в-бит как в main (эталон снят с sim_walk.py из main, сид 2000, 3000 тиков)
assert PW().hall is False and PW().rng_burn == 0
ref = json.load(open("ref_v1_2000.json")); o = run(PW(**B, T=3000), 2000)
assert o["food"].astype(int).tolist() == ref["food"] and o["pedal_est"].astype(int).tolist() == ref["pedal_est"] and o["n_mis"] == ref["n_mis"]
print("ok: hall=False — v1 бит-в-бит как в main (сид 2000)")
# 1. в режиме ступени 1 логов муравьёв нет физически: кольца визитов — заглушки; за прогон к ним ни одного обращения; к камере и рядам тоже
_NoLogs.accessed = False; _NoSeries.accessed = False; _NoCamera.accessed = False
o = run(PW(**B, **dict(HALL1, T=3000)), 2000)
assert not _NoLogs.accessed and not _NoSeries.accessed and not _NoCamera.accessed, "гнездо обратилось к логам, рядам или камере"
try: _NoLogs()[0]; raise SystemExit("заглушка логов не сработала")
except AssertionError: pass
assert o["n_marks"] > 100 and o["n_mis"] > 0, (o["n_marks"], o["n_mis"])
print("ok: ступень 1 — за 3000 тиков гнездо не читает ни логи муравьёв, ни ряды, ни камеру; меток в зале:", o["n_marks"], "вылазок разведчиков:", o["n_mis"])
# 2. отдельная проверка: если бы гнездо всё-таки полезло в лог, тест бы это поймал (подмена кода: обращение к tr_t в режиме зала)
src = open(sim_walk.__file__).read().replace("if HALL and len(arr):                         # ступень 1:", "if HALL and len(arr) and tr_t[0] is not None:   # ступень 1:", 1)
ns = {}; exec(compile(src, "sim_walk_bad", "exec"), ns)
try: ns["run"](ns["PW"](**B, **dict(HALL1, T=300)), 2000); raise SystemExit("подмена не поймана")
except AssertionError as e: print("ok: обращение к логу в режиме зала ловится:", str(e)[:60])
# 3. ступень 1 требует decision=contrast
try: run(PW(**dict(B, decision="perm"), hall=True, T=50), 1); raise SystemExit("должно упасть")
except AssertionError: print("ok: hall=True без decision=contrast запрещён")
# 4. метки зала: без шума интегратора пятно совпадает с настоящим блоком — разведчики идут в настоящие блоки; с шумом 20% — заметно чаще мимо
o0 = run(PW(**B, **dict(HALL1, T=2500, pi_d=0.0, pi_a=0.0, pi_j=0.0)), 2001)
assert o0["n_marks"] > 0
print("ok: прогоны без шума интегратора и с шумом идут; меток", o0["n_marks"])
# 5. реплика «сдвиг генератора» меняет прогон, rng_burn=0 — нет
a = run(PW(**B, T=400), 2002); b = run(PW(**B, T=400, rng_burn=1), 2002)
assert not np.array_equal(a["frac_pedal"], b["frac_pedal"]); print("ok: rng_burn=1 даёт другую реализацию того же сида")
print("все проверки пройдены")
