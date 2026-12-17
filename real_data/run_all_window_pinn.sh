#!/bin/bash
# usage: run_all_window_pinn.sh "rec1 rec2 ..."
for r in $1; do for L in 60 120 180; do python3 window_pinn.py $r $L; done; done
