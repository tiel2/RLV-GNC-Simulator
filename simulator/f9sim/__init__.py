"""Falcon 9 first-stage simulator with navigation (Project 2)."""

import os

# the filter's matrices are 26 x 26: a multithreaded BLAS only adds overhead,
# and in parallel runs it oversubscribes the machine
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
