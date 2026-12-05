#!/bin/bash
# АРХ 5C.2: абляции на сидах настройки, затем свежие сиды 6000–6031 (не использовались раньше)
export PYTHONPATH=.
python3 run_5c.py abl2 1000 results_5c2_abl.pkl > run_5c2_abl.log 2>&1
python3 run_5c.py fresh2 6000 results_5c2_fresh_a.pkl > run_5c2_fresh_a.log 2>&1
python3 run_5c.py fresh2 6016 results_5c2_fresh_b.pkl > run_5c2_fresh_b.log 2>&1
echo done > chain_5c2.done
