#!/bin/bash
# АРХ 5C.2, дополнительно: (б) поверх 5C.2 на свежих сидах и пол шума на сидах настройки. Ждёт окончания chain_5c2.sh
export PYTHONPATH=.
while [ ! -f chain_5c2.done ]; do sleep 20; done
python3 run_5c.py fresh2x 6000 results_5c2x_fresh_a.pkl > run_5c2x_fresh_a.log 2>&1
python3 run_5c.py fresh2x 6016 results_5c2x_fresh_b.pkl > run_5c2x_fresh_b.log 2>&1
python3 run_5c.py noise 1000 results_5c2_noise.pkl main,ctrl > run_5c2_noise.log 2>&1
echo done > chain_5c2x.done
