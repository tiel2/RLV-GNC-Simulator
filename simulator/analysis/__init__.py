"""RLV flight campaigns, verification and postprocessing."""
import os

# one BLAS thread per process: the matrices are small, and a hundred workers
# each starting a machine-wide thread pool bury the machine
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
