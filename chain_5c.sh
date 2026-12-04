#!/bin/bash
export PYTHONPATH=.
python3 run_5c.py abl 1000 results_5c_abl.pkl > run_5c_abl.log 2>&1
python3 run_5c.py fresh 5000 results_5c_fresh_a.pkl > run_5c_fresh_a.log 2>&1
python3 run_5c.py fresh 5016 results_5c_fresh_b.pkl > run_5c_fresh_b.log 2>&1
echo done > chain_5c.done
