#!/bin/bash
# Свежие сиды 7000–7031 (раньше не использовались): основная батарея, контроль, сломанная педаль; затем реплики и абляции
set -e
python3 run_ladder1.py fresh 7000 results_ladder1_fresh.pkl main,ctrl,dead > run_ladder1_fresh.log 2>&1
python3 run_ladder1.py noise 7000 results_ladder1_noise.pkl main,ctrl > run_ladder1_noise.log 2>&1
python3 run_ladder1.py abl 7000 results_ladder1_abl.pkl main,ctrl > run_ladder1_abl.log 2>&1
touch chain_ladder1.done
