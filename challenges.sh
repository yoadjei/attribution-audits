set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scale_reduce.py
python graph.py
python cutsolver.py
python graphcheck.py
python graphplot.py
