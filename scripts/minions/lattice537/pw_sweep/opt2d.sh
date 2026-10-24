#!/bin/bash
# opt2d.sh N: the widening optimum at N tier-1 visits (one process per N).
python3 /home/matir/playground/data/models/minions/lattice537/pw_sweep/opt2d.py ${1:-800}
