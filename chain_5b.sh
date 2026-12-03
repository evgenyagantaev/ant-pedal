#!/bin/bash
export PYTHONPATH=.
python3 run_5b.py abl 1000 results_5b_abl.pkl > run_5b_abl.log 2>&1
python3 run_5b.py fresh 4000 results_5b_fresh_a.pkl > run_5b_fresh_a.log 2>&1
python3 run_5b.py fresh 4016 results_5b_fresh_b.pkl > run_5b_fresh_b.log 2>&1
python3 run_5b.py fresh_abl 4000 results_5b_fabl_a.pkl > run_5b_fabl_a.log 2>&1
python3 run_5b.py fresh_abl 4016 results_5b_fabl_b.pkl > run_5b_fabl_b.log 2>&1
echo done > chain_5b.done
