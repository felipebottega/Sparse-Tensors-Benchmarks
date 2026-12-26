#!/usr/bin/env python
# coding: utf-8

# # Sparse CPD benchmark — overrank_fast (Linux / WSL 2)
# 
# ## 1. Protocol and dependencies
# 
# Install NumPy, SciPy, pandas, psutil, TensorFox and pygenten in the Linux Jupyter kernel environment (`tfx_env_linux`). SPLATT must be installed and available in PATH. The number of threads is determined automatically from the process CPU affinity, as in the Linux overrank benchmark. Run the script directly without arguments.
# 
# The balanced full-rank generator, seed scheme, rank pairs and strict adaptive MLSVD criterion of `overrank_fast` are unchanged. GenTen CP-ALS supplies the reference; SPLATT CP-ALS is included. Workers persist per solver and order, following the Linux notebook; a Tensor Fox worker performs one untimed same-instance warm-up per session. A resource failure affects only that task, as in the original fast protocol. Successful tasks are retained on resume; non-ok tasks are retried once per run.
# 
# Results go to `cpd_sparse_results_overrank_fast`, separate from the old Windows results. Only the manifest, results CSV and temporary-incomplete adaptive search checkpoints are persisted. COO inputs, worker communication, diagnostic logs and SPLATT outputs use a native Linux temporary workspace and are not saved in the results directory. No figures or extra exports are generated. The optional single-solver examples at the end are disabled by default and do not alter campaign results.
# 
# 
# This uniform-fit campaign writes to a new results directory; earlier campaigns are not reused.

# ## 2. Experiment configuration
# 
# - `smoke`: four configurations, two trials each, 24 solver tasks.
# - `overrank`: orders 3 through 10, dimensions 2,000 and 32,000, rank pairs `(R,K) = (10,10), (10,20), (10,40), (20,20), (40,40)`, 15 trials. 80 configurations, 1,200 tensors, 3,600 solver tasks.
# 
# Tensor Fox dGN min searches `svd_n_components = 1, 2, ..., R` for the first finite error strictly below the same-case GenTen error; otherwise the best finite result is retained as `target_unmet` if the search finishes.
# 
# **SPLATT:** the CLI compacts empty slices before CPD and restores zero rows to the original dimensions. Its common solve time includes compaction, CLI input/output and factor restoration. Native times and active dimensions are also recorded. Text factor export and cancellation in the common Gram-based error can affect near-exact errors. The installed SPLATT build must support the requested orders; native failures are recorded rather than assumed successful.
# 
# 
# 
# **Fit-improvement tolerance:** `4e-4`, with `fit = 1 - relative Frobenius error`. GenTen uses `tol`, SPLATT uses `--tol` (also stops for exact fit), and Tensor Fox uses `tol_improv` and `small_cpd_threshold=0` (requires the updated Tensor Fox). All native stopping criteria, iteration limits, numerical safeguards and solver-specific iteration timing are retained; no package code or functions are modified. For compressed methods the fit applies to the tensor being optimized (including individual TT cores), not the original full tensor; reported errors still use the original common metric. The adaptive MLSVD search is unchanged. Former ALS max variants remain consolidated because their tolerances are identical.

# In[1]:


from pathlib import Path
from datetime import datetime, timezone
import json, os, platform, sys, hashlib, importlib.util
import itertools, math, subprocess, time, traceback, uuid, atexit, tempfile, shutil, resource, signal
from collections import defaultdict

# Configure parallel libraries before importing NumPy or SciPy.
if platform.system() != 'Linux':
    raise RuntimeError('Run this script in the Linux environment.')
THREADS = len(os.sched_getaffinity(0))
THREAD_ENV = {k: str(THREADS) for k in ('OMP_NUM_THREADS', 'KOKKOS_NUM_THREADS',
    'NUMBA_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')}
THREAD_ENV.update(OMP_PROC_BIND='false', OMP_MAX_ACTIVE_LEVELS='1')
os.environ.update(THREAD_ENV)

import numpy as np
import pandas as pd
import psutil
from scipy.sparse import coo_matrix

PROFILE = 'overrank'            # 'smoke' or 'overrank'
RUN_DIR = Path(f'cpd_sparse_results_{PROFILE}_fast')
FIT_TOL = 4e-4
BASE_SEED = 20261118
NONZEROS_PER_COLUMN = 3
RANK_PAIRS = [(10,10), (10,20), (10,40), (20,20), (40,40)]  # (R,K)
N_VALUES = (2000, 32000)

# GenTen must precede the adaptive Tensor Fox series.
SOLVERS = ['genten_cpals', 'tensorfox_dgn_min', 'splatt_cpals']
RUN_SOLVERS = SOLVERS.copy()

print(f'Available logical CPUs / configured threads: {THREADS}', flush=True)
SPLATT_EXEC = shutil.which('splatt')
if not SPLATT_EXEC:
    raise RuntimeError('SPLATT not found in PATH; see the WSL installation guide.')

RESUME = True                    # Keep 'ok'; retry non-ok tasks independently.
TIMEOUT_S = 10000                # Per attempt, including first-session initialization/warm-up.
RAM_LIMIT_GIB = 48.0             # Process tree limit; None disables. Safe to change on resume.
RSS_SAMPLE_S = 0.05              # RSS sampling interval.
MAX_TENSOR_NONZEROS = 20_000_000  # Reject explosive sparse support products.
MAX_GENERATION_ATTEMPTS = 150

# Optional: skip extremely slow solvers at large dimensions.
# Example: SOLVER_MAX_N = {'splatt_cpals': 2500}
SOLVER_MAX_N = {}

FAMILY = 'full_rank'
if PROFILE == 'overrank':
    ORDERS = tuple(range(3, 11))
    CASES = [(L, NONZEROS_PER_COLUMN*K, n, K, R) for L in ORDERS
             for n in N_VALUES for R, K in RANK_PAIRS]
    TRIALS = 15
elif PROFILE == 'smoke':
    ORDERS = (3, 4)
    CASES = [(L, NONZEROS_PER_COLUMN*K, 60, K, R) for L in ORDERS for R, K in ((2,2),(2,3))]
    TRIALS = 2
else:
    raise ValueError('Invalid PROFILE')

# Verify the support bound for the entire grid before generating any dataset.
assert all(K*NONZEROS_PER_COLUMN**L <= MAX_TENSOR_NONZEROS
           for L, NZ, n, K, R in CASES)

RUN_DIR.mkdir(parents=True, exist_ok=True)
# Temporary native Linux workspace, not part of the benchmark results directory.
# A single dataset and request are retained at a time. Adaptive search checkpoints
# are the only additional persistent state needed for restartability.
if globals().get('ACTIVE_SESSION') is not None:
    close_solver_session()
if globals().get('_WORK_TMP') is not None:
    _WORK_TMP.cleanup()
_WORK_TMP = tempfile.TemporaryDirectory(prefix='cpd_overrank_fast_', dir='/tmp')
WORK_DIR = Path(_WORK_TMP.name)
CHECKPOINT_DIR = RUN_DIR / 'adaptive_checkpoints'
DATASET_INFO = {}
print('Profile:', PROFILE, '| Family:', FAMILY, '| Cases:', len(CASES),
      '| Trials:', TRIALS, '| Solvers:', len(SOLVERS),
      '| Total tasks:', len(CASES)*TRIALS*len(SOLVERS))


# ## 3. Reproducible sparse tensor generator (CP rank K)
# 
# The tensor is generated from $L$ factor matrices $W^{(\ell)}\in\mathbb R^{n\times K}$:
# 
# $$T=\sum_{k=1}^{K}w_k^{(1)}\circ\cdots\circ w_k^{(L)}.$$
# 
# Each column has exactly three distinct nonzero entries with Gaussian values. Each factor reserves one exclusive pivot row per column, and the remaining two rows are sampled without replacement from the nonpivot rows. Nonpivot rows may be shared between columns. The pivot submatrix guarantees column rank $K$ in exact arithmetic, which also implies multilinear rank $(K,\ldots,K)$ and CP rank $K$.
# 
# Each rank-one term has exactly $3^L$ nonzero coordinates. Two terms can share a coordinate only if their column supports intersect in **every** mode. The generator rejects such draws before assembling the tensor. Consequently,
# 
# $$NZ=3K,\qquad \operatorname{nnz}(T)=K3^L.$$
# 
# The rejection conditions the sampling distribution on disjoint tensor supports, not on disjoint factor supports in every mode. No solver result is used to accept or reject a draw. The factors are still sampled independently across modes before this check. A bounded attempt limit is retained.
# 
# | L | K = 10 | K = 20 | K = 40 |
# |---:|---:|---:|---:|
# | 3 | 270 | 540 | 1,080 |
# | 4 | 810 | 1,620 | 3,240 |
# | 5 | 2,430 | 4,860 | 9,720 |
# | 6 | 7,290 | 14,580 | 29,160 |
# | 7 | 21,870 | 43,740 | 87,480 |
# | 8 | 65,610 | 131,220 | 262,440 |
# | 9 | 196,830 | 393,660 | 787,320 |
# | 10 | 590,490 | 1,180,980 | 2,361,960 |
# 
# The support limit is satisfied by every configuration. Coordinates and values are assembled directly into preallocated COO arrays, without a Python dictionary of tensor entries or a dense $n^L$ allocation. The requested approximation rank is $R$, with $K=R$ for exact-rank cases and $K>R$ for overrank cases.

# In[2]:


def stable_seed(*parts):
    key = ':'.join(map(str, (BASE_SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little')


def random_sparse_factor(n, K, nz, rng, family):
    """Generate a full-column-rank factor with three nonzeros per column."""
    if family != 'full_rank':
        raise ValueError('This benchmark uses only the balanced full_rank family.')
    if nz != NONZEROS_PER_COLUMN*K or n < K + NONZEROS_PER_COLUMN - 1:
        raise ValueError('Expected NZ=3*K and at least two nonpivot rows.')

    # Reserve an exclusive pivot row for each column to guarantee independence.
    pivots = rng.choice(n, K, replace=False)
    available = np.setdiff1d(np.arange(n), pivots, assume_unique=True)
    entries = {}
    for k, pivot in enumerate(pivots):
        # Sample two other distinct rows, allowing overlap between columns.
        rows = np.concatenate(([pivot], rng.choice(available, NONZEROS_PER_COLUMN-1, replace=False)))
        values = rng.standard_normal(NONZEROS_PER_COLUMN)
        while np.any(values == 0):
            values[values == 0] = rng.standard_normal(np.count_nonzero(values == 0))
        for row, value in zip(rows, values):
            entries[(int(row), k)] = float(value)
    return entries


def factor_columns(sparse_factors, K):
    """Group each sparse factor by column."""
    columns = []
    for f in sparse_factors:
        col = [[] for _ in range(K)]
        for (row, k), value in f.items():
            col[k].append((row, value))
        columns.append(col)
    return columns


def disjoint_tensor_supports(sparse_factors, K):
    """Check pairwise disjoint rank-one supports without expanding the tensor."""
    columns = factor_columns(sparse_factors, K)
    supports = [[{row for row, _ in col} for col in mode] for mode in columns]
    for j in range(K):
        for k in range(j+1, K):
            # A common coordinate requires intersection in every mode.
            if all(mode[j] & mode[k] for mode in supports):
                return False
    return True


def factors_to_sparse_tensor(sparse_factors, dims, K, max_nnz):
    """Assemble the disjoint rank-one supports directly in COO format."""
    L = len(dims)
    columns = factor_columns(sparse_factors, K)
    if any(len(col) != NONZEROS_PER_COLUMN for mode in columns for col in mode):
        raise ValueError('Every factor column must have exactly three nonzeros.')
    block_size = NONZEROS_PER_COLUMN**L
    total_candidates = K*block_size
    if total_candidates > max_nnz:
        raise MemoryError(f'Sparse expansion requires {total_candidates} terms > {max_nnz}.')
    if not disjoint_tensor_supports(sparse_factors, K):
        raise ValueError('Rank-one tensor supports must be disjoint.')

    # Generate the local Cartesian-product indices once and reuse them for each term.
    local = np.indices((NONZEROS_PER_COLUMN,)*L, dtype=np.intp).reshape(L, -1)
    coords = np.empty((total_candidates, L), dtype=np.int64)
    values = np.empty(total_candidates, dtype=np.float64)
    for k in range(K):
        start, stop = k*block_size, (k+1)*block_size
        block = values[start:stop]
        block.fill(1.0)
        for l in range(L):
            rows, weights = zip(*columns[l][k])
            coords[start:stop, l] = np.asarray(rows, dtype=np.int64)[local[l]]
            block *= np.asarray(weights, dtype=np.float64)[local[l]]
    if not np.all(np.isfinite(values)) or np.any(values == 0):
        raise FloatingPointError('Nonfinite or zero product in the COO expansion.')
    return values, coords, total_candidates


def factor_rank(factor, n, K):
    rr = np.fromiter((i for i, j in factor), dtype=np.int64)
    cc = np.fromiter((j for i, j in factor), dtype=np.int64)
    vv = np.fromiter(factor.values(), dtype=np.float64)
    W = coo_matrix((vv, (rr, cc)), shape=(n, K)).tocsr()
    # Small n x K factor; no dense tensor is formed.
    return int(np.linalg.matrix_rank(W.toarray()))


def prepare_dataset(L, NZ, n, K, R, trial):
    case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    path = WORK_DIR / 'dataset.npz'
    dims = (n,) * L
    seed = stable_seed(FAMILY, L, NZ, n, K, R, trial)
    rng = np.random.default_rng(seed)
    # Reject intersecting tensor supports before allocating any COO array.
    for attempt in range(1, MAX_GENERATION_ATTEMPTS+1):
        factors = [random_sparse_factor(n, K, NZ, rng, FAMILY) for _ in range(L)]
        if disjoint_tensor_supports(factors, K):
            break
    else:
        raise RuntimeError('No disjoint tensor support generated within the attempt limit.')
    values, coords, n_candidates = factors_to_sparse_tensor(
        factors, dims, K, MAX_TENSOR_NONZEROS)
    assert len(values) == n_candidates == K*NONZEROS_PER_COLUMN**L
    ranks = tuple(factor_rank(f, n, K) for f in factors)
    if FAMILY == 'full_rank' and any(rank != K for rank in ranks):
        raise AssertionError('full_rank construction must have column rank K.')
    np.savez_compressed(path, data=values, idxs=coords, dims=np.asarray(dims, np.int64))
    info = dict(case_id=case_id, family=FAMILY, L=L, NZ=NZ, n=n, K=K, R=R,
                trial=trial, seed=seed, generated_nnz=int(len(values)),
                generation_attempts=attempt, factor_ranks=list(ranks),
                all_factor_ranks_gt_R=all(rank > R for rank in ranks),
                input_norm=float(np.linalg.norm(values)))
    DATASET_INFO[case_id] = info
    return path, info


# ## 4. Uniform full-tensor Frobenius error (without densification)
# 
# For a CP model `M = [[A^(1), ..., A^(L)]]`:
# 
# $$\mathrm{relative\_error}=\frac{\|T-M\|_F}{\|T\|_F},\qquad
# \|T-M\|_F^2=\|T\|_F^2+\|M\|_F^2-2\langle T,M\rangle.$$
# 
# The input norm uses stored nonzeros. The CP model norm uses factor Gram matrices. The inner product needs model evaluations **only at input nonzeros**. Consequently, this includes the contribution of **all known zeros** without allocating the full tensor. Near an exact reconstruction, the quadratic identity can lose precision through cancellation; the small dense self-test checks consistency.

# In[3]:


# Worker source, generated in the temporary native-Linux workspace.
WORKER_SOURCE = f'FIT_TOL = {FIT_TOL!r}\n' + r'''# Generated by the notebook; no manual editing required.
import os, sys, json, time, traceback, warnings, importlib.metadata, random, gc
from pathlib import Path
import numpy as np
import subprocess, tempfile, resource, re, shutil


def as_dense(a):
    if hasattr(a, 'todense'):
        a = a.todense()
    return np.asarray(a, dtype=np.float64)


def unfold_model(raw_factors, weights=None):
    ff = [as_dense(A) for A in raw_factors]
    if not ff or any(A.ndim != 2 for A in ff):
        raise ValueError('Missing or invalid factor matrices.')
    rr = ff[0].shape[1]
    if any(A.shape[1] != rr for A in ff):
        raise ValueError('Inconsistent factor ranks.')
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if len(w) != rr:
            raise ValueError('CP weights do not match factor rank.')
        ff[0] = ff[0] * w[None, :]
    return ff


def relative_frobenius_sparse(data, idxs, factors, chunk=5000):
    data = np.asarray(data, dtype=np.float64).reshape(-1)
    idxs = np.asarray(idxs, dtype=np.int64)
    if len(data) == 0:
        raise ValueError('Zero tensor has undefined relative error.')
    if any(not np.all(np.isfinite(A)) for A in factors):
        raise ValueError('Nonfinite CP factors.')
    RR = factors[0].shape[1]
    grams = np.ones((RR, RR), dtype=np.float64)
    for A in factors:
        grams *= A.T @ A
    normM2 = float(np.sum(grams))
    normT2 = float(data @ data)
    dot = 0.0
    for begin in range(0, len(data), chunk):
        end = min(begin + chunk, len(data))
        b = idxs[begin:end]
        prod = np.ones((len(b), RR), dtype=np.float64)
        for l, A in enumerate(factors):
            prod *= A[b[:, l], :]
        dot += float(data[begin:end] @ prod.sum(axis=1))
    resid2 = normT2 + normM2 - 2.0 * dot
    if resid2 < -1e-7 * max(1.0, normT2):
        raise FloatingPointError(f'Negative squared residual: {resid2}')
    return float(np.sqrt(max(0.0, resid2) / normT2))


def run_solver(name, data, idxs, dims, R, seed, conf=None):
    # Each request has its own solver invocation configuration.
    conf = {} if conf is None else conf
    if name in ('tensorfox_dgn', 'tensorfox_dgn_min', 'tensorfox_dgn_smart',
                'tensorfox_dgn_ttcpd'):
        import TensorFox as tfx

        class Options:
            method = 'dGN'
            tol_improv = FIT_TOL
            small_cpd_threshold = 0
        X = [np.asarray(data, np.float64), np.asarray(idxs, np.int64), np.asarray(dims, np.int64)]
        if name == 'tensorfox_dgn_min':
            Options.svd_n_components = int(conf['svd_n_components'])
        elif name == 'tensorfox_dgn_smart':
            Options.initialization = 'smart'
        elif name == 'tensorfox_dgn_ttcpd':
            Options.method = 'ttcpd'
        factors, info = tfx.cpd(X, R, Options)
        return unfold_model(factors)
    if name == 'genten_cpals':
        import pygenten as gt
        T = gt.Sptensor(tuple(dims), np.ascontiguousarray(idxs, dtype=np.uint64),
                        np.ascontiguousarray(data, dtype=np.float64))
        kw = dict(rank=R, seed=int(seed), tol=FIT_TOL)
        if conf.get('genten_fallback', False):
            kw.update(conf['genten_fallback_options'])
        kw['tol'] = FIT_TOL
        M, init, hist = gt.cp_als(T, **kw)
        return unfold_model(M.factor_matrices, M.weights)
    if name == 'splatt_cpals':
        return run_splatt(name, data, idxs, dims, R, seed, conf)
    raise ValueError('Unknown solver: '+name)


def preload_solver(name):
    # Imports outside the solver timer, but included in full process peak RSS.
    if name.startswith('tensorfox'):
        import TensorFox

    elif name.startswith('genten'):
        import pygenten
    elif name.startswith('splatt'):
        if shutil.which('splatt') is None:
            raise FileNotFoundError('SPLATT executable not found in PATH.')


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def run_splatt(name, data, idxs, dims, R, seed, conf=None):
    """CLI adapter: compact empty slices, solve, restore original zero rows.

    The native CLI cannot represent arbitrary trailing empty slices and the
    library recommends removing empty slices before CPD. All adaptation and
    CLI I/O are inside the measured solve. Output uses the installed CLI's
    text precision; do not mistake it for full-precision factor export.
    """
    conf = {} if conf is None else conf
    exe = shutil.which('splatt')
    if exe is None:
        raise FileNotFoundError('SPLATT executable not found in PATH.')
    active = []
    compact = np.empty_like(idxs, dtype=np.int64)
    for j in range(len(dims)):
        rows, inverse = np.unique(idxs[:, j], return_inverse=True)
        active.append(rows)
        compact[:, j] = inverse
    # CLI uses atoi for --seed; stay within the nonnegative signed int range.
    cli_seed = int(seed) % (2**31)
    args = [exe, 'cpd', 'tensor.tns', '-r', str(R), '-t', os.environ['OMP_NUM_THREADS'],
            '--seed='+str(cli_seed)]
    args.append(f'--tol={FIT_TOL:g}')
    if conf.get('splatt_verbose'):
        args.append('-v')
    with tempfile.TemporaryDirectory(prefix='splatt_', dir=conf.get('scratch_dir')) as tmp:
        d = Path(tmp)
        with (d / 'tensor.tns').open('w') as f:
            for begin in range(0, len(data), 100000):
                end = min(begin+100000, len(data))
                np.savetxt(f, np.column_stack((compact[begin:end]+1, data[begin:end])),
                           fmt=['%d']*len(dims)+['%.17g'])
        # Release the COO copy before the native solver allocates its CSF.
        del compact
        t = time.perf_counter()
        p = subprocess.run(args, cwd=d, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, errors='replace')
        cli_wall = time.perf_counter()-t
        if conf.get('splatt_verbose'):
            print(p.stdout, flush=True)
        if p.returncode != 0:
            raise RuntimeError(f'SPLATT exit {p.returncode}: {p.stdout[-4000:]}')
        if re.search(r'\b(?:nan|inf)\b', p.stdout, re.I):
            raise FloatingPointError('SPLATT reported a nonfinite value: '+p.stdout[-2000:])
        factors = []
        for j, rows in enumerate(active):
            A = np.loadtxt(d / f'mode{j+1}.mat', ndmin=2)
            if A.shape != (len(rows), R):
                raise ValueError(f'SPLATT returned {A.shape} for mode {j}, expected {(len(rows), R)}')
            B = np.zeros((dims[j], R), dtype=np.float64)
            B[rows, :] = A
            factors.append(B)
        weights = np.loadtxt(d / 'lambda.mat', ndmin=1)
        def native_time(label):
            match = re.search(r'^\s*'+label+r'\s+([0-9.eE+-]+)s\s*$', p.stdout, re.M)
            return float(match.group(1)) if match else None
        conf['_splatt_metrics'] = dict(
            splatt_active_dims=json.dumps([int(len(rows)) for rows in active]),
            splatt_seed=cli_seed, splatt_cli_wall_s=cli_wall,
            splatt_native_cpd_s=native_time('CPD'), splatt_native_total_s=native_time('TOTAL'))
    return unfold_model(factors, weights)


def run_request(infile, config_file, outfile, state):
    conf = json.loads(config_file.read_text(encoding='utf-8'))
    output = {'status':'error', 'solver':conf['solver']}
    worker_cpu_start = time.process_time() + child_cpu_seconds()
    warmup_s = cpu_warmup_s = import_s = 0.0
    warmup_performed = False
    data = idxs = None
    try:
        t_load = time.perf_counter()
        with np.load(infile, allow_pickle=False) as d:
            data = np.asarray(d['data'], dtype=np.float64)
            idxs = np.asarray(d['idxs'], dtype=np.int64)
            dims = tuple(int(v) for v in d['dims'])
        load_s = time.perf_counter() - t_load
        seed = int(conf['seed'])
        np.random.seed(seed % (2**32))
        random.seed(seed)
        t_import = time.perf_counter()
        if not state['imported']:
            preload_solver(conf['solver'])
            state['imported'] = True
            import_s = time.perf_counter() - t_import
        import psutil
        baseline_rss_mib = psutil.Process().memory_info().rss / (1024 ** 2)
        # Full same-instance Tensor Fox warm-up compiles exercised JIT paths.
        # It is a complete untimed solve, NOT a direct measurement of compilation time.
        warmup_s = 0.0
        cpu_warmup_s = 0.0
        if conf['solver'].startswith('tensorfox') and not state['warmed']:
            warm_start = time.perf_counter()
            cpu_warm_start = time.process_time()
            _ = run_solver(conf['solver'], data, idxs, dims, int(conf['R']), seed, conf)
            warmup_s = time.perf_counter() - warm_start
            cpu_warmup_s = time.process_time() - cpu_warm_start
            del _
            state['warmed'] = True
            warmup_performed = True
            # Ensure random initialization of the measured solve is not affected by warm-up.
            np.random.seed(seed % (2**32))
            random.seed(seed)
        np.random.seed(seed % (2**32))
        random.seed(seed)
        # Sampling baseline is after warm-up, which can increase process RSS.
        baseline_rss_mib = psutil.Process().memory_info().rss / (1024 ** 2)
        # Timer includes conversion, compression, refinement, and solver; excludes warm-up.
        start = time.perf_counter()
        cpu_start = time.process_time() + child_cpu_seconds()
        ff = run_solver(conf['solver'], data, idxs, dims, int(conf['R']), seed, conf)
        elapsed = time.perf_counter() - start
        cpu_solver_s = time.process_time() + child_cpu_seconds() - cpu_start
        if len(ff) != len(dims) or any(A.shape != (dims[l], int(conf['R'])) for l,A in enumerate(ff)):
            raise ValueError('Returned factor dimensions do not match the requested rank.')
        metric_start = time.perf_counter()
        rel = relative_frobenius_sparse(data, idxs, ff)
        metric_s = time.perf_counter() - metric_start
        output.update(conf.get('_splatt_metrics', {}))
        output.update(status='ok', elapsed_s=elapsed, rel_error=rel,
                      load_s=load_s, import_s=import_s, metric_s=metric_s, warmup_s=warmup_s,
                      cpu_solver_s=cpu_solver_s, cpu_warmup_s=cpu_warmup_s,
                      cpu_solver_avg_cores=(cpu_solver_s / elapsed if elapsed > 0 else None),
                      baseline_rss_mib=baseline_rss_mib)
    except BaseException as exc:
        message = str(exc)
        memory_error = (isinstance(exc, MemoryError)
                        or 'memoryerror' in type(exc).__name__.lower()
                        or any(phrase in message.lower() for phrase in (
                            'unable to allocate', 'cannot allocate memory',
                            'out of memory', 'bad_alloc', 'memory allocation failed')))
        category = ('memory_allocation' if memory_error
                    else 'singular_refinement' if 'refinement function' in message.lower() and 'singular' in message.lower()
                    else 'implicit_densification' if 'sparse array to dense' in message.lower()
                    else 'missing_dependency' if isinstance(exc, (ImportError, ModuleNotFoundError))
                    else 'solver_error')
        output.update(status='memory_error' if memory_error else 'error', failure_category=category,
                      error_type=type(exc).__name__, error=message,
                      traceback=traceback.format_exc(limit=12))
    finally:
        # Close the owned input mappings before the parent deletes temporary files.
        for arr in (data, idxs):
            if isinstance(arr, np.memmap):
                arr._mmap.close()
    output.update(warmup_s=warmup_s, cpu_warmup_s=cpu_warmup_s, import_s=import_s,
                  warmup_performed=warmup_performed)
    output['cpu_worker_s'] = time.process_time() + child_cpu_seconds() - worker_cpu_start
    return output


def main():
    solver, order = sys.argv[1], int(sys.argv[2])
    if len(os.sched_getaffinity(0)) != int(os.environ['OMP_NUM_THREADS']):
        raise RuntimeError(f'Worker CPU affinity differs from configured thread count: {os.sched_getaffinity(0)}')
    state = dict(imported=False, warmed=False)
    for line in sys.stdin:
        request = json.loads(line)
        if request is None:
            break
        infile, config_file, outfile = map(Path, request)
        conf = json.loads(config_file.read_text(encoding='utf-8'))
        if conf['solver'] != solver or conf['L'] != order:
            raise ValueError('Request does not match worker session.')
        print(f'\n=== BEGIN {outfile.stem} ===', flush=True)
        output = run_request(infile, config_file, outfile, state)
        gc.collect()
        print(f'=== END {outfile.stem}: {output["status"]} ===', flush=True)
        # Completion signal is published only after request-local arrays have been released.
        temp = outfile.with_suffix('.tmp')
        temp.write_text(json.dumps(output, allow_nan=False), encoding='utf-8')
        os.replace(temp, outfile)
        if output['status'] != 'ok':
            return 2  # Failed native/library state is never reused.
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
'''
WORKER_PATH = WORK_DIR / '_benchmark_worker.py'
WORKER_PATH.write_text(WORKER_SOURCE, encoding='utf8')
print('Generated temporary worker:', WORKER_PATH)


# ## 5. Mathematical self-tests
# 
# These tests do not require CPD libraries. On a tiny synthetic tensor, they check factor rank, three entries per column, disjoint tensor supports, exact nonzero count, COO assembly, exact reconstruction, and agreement between dense and sparse relative-error calculations. Only this tiny test is allowed to form a dense tensor.

# In[4]:


# Local self-test: no external CPD solver required.
rng_test = np.random.default_rng(100)
for _ in range(MAX_GENERATION_ATTEMPTS):
    ff = [random_sparse_factor(12, 3, 3*NONZEROS_PER_COLUMN, rng_test, 'full_rank')
          for i in range(3)]
    if disjoint_tensor_supports(ff, 3):
        break
else:
    raise AssertionError('Could not generate the self-test supports.')
vals, sub, candidate_count = factors_to_sparse_tensor(ff, (12,12,12), 3, 100000)
A = []
for f in ff:
    W = np.zeros((12,3))
    for (i,r), value in f.items(): W[i,r] = value
    A.append(W)
D = np.zeros((12,12,12))
for r in range(3):
    D += np.einsum('i,j,k->ijk', A[0][:,r], A[1][:,r], A[2][:,r])
assert np.allclose(D[tuple(sub.T)], vals)
assert np.count_nonzero(D) == len(vals) == candidate_count == 3*3**3
assert len(np.unique(sub, axis=0)) == len(vals)
assert all(np.all(np.count_nonzero(W, axis=0) == NONZEROS_PER_COLUMN) for W in A)
for l in range(3): assert np.linalg.matrix_rank(A[l]) == 3
# Compile worker source into a test namespace to reuse its error routine.
worker_globals = {'__name__': '_benchmark_worker_test'}
exec(compile(WORKER_SOURCE, str(WORKER_PATH), 'exec'), worker_globals)
err = worker_globals['relative_frobenius_sparse'](vals, sub, A)
assert err < 1e-7, f'validation error: {err}'
# Check a deliberately inexact model.
B = [w.copy() for w in A]
B[0] *= 0.8
err_sparse = worker_globals['relative_frobenius_sparse'](vals, sub, B)
rebuild = sum((np.einsum('i,j,k->ijk', B[0][:,r], B[1][:,r], B[2][:,r])
               for r in range(3)), np.zeros_like(D))
err_dense = np.linalg.norm(D-rebuild) / np.linalg.norm(D)
assert np.isclose(err_sparse, err_dense, rtol=1e-7, atol=1e-9)
print(f'PASS: nonzeros={len(vals)}, exact error={err:.2e}, '
      f'sparse error={err_sparse:.5e}, dense error={err_dense:.5e}')



# ## 6. Monitoring, checkpointing and persistent workers
# 
# The Linux runner uses persistent processes per solver and tensor order, with one untimed Tensor Fox warm-up per session. CPU time includes reaped children; RSS is sampled across the worker process tree. Short peaks may be missed. The original fast policy is retained: a timeout or memory failure does not block later trials, and non-ok tasks are retried on a subsequent run. Adaptive checkpoints persist only for interrupted searches; completed searches store the selected attempt and accumulated cost in `results.csv`. No persistent datasets, logs or figures are generated.
# 
# `elapsed_s` measures the selected solve. For `tensorfox_dgn_min`, `adaptive_total_elapsed_s`, `adaptive_total_wall_s`, `adaptive_peak_rss_mib`, `adaptive_last_svd` and `adaptive_total_cpu_solver_s` describe the whole search. The common SPLATT timer includes CLI overhead; native timing fields remain separate.
# 

# In[6]:


import importlib.metadata as metadata

def installed_version(pkg):
    if pkg == 'splatt':
        exe = shutil.which('splatt')
        if exe is None: return None
        p = subprocess.run([exe, 'cpd', '--version'], capture_output=True, text=True, check=True)
        return p.stdout.strip() or p.stderr.strip()
    try: return metadata.version(pkg)
    except metadata.PackageNotFoundError: return None

PACKAGE_FOR = {'genten_cpals': 'pygenten', 'tensorfox_dgn_min': 'TensorFox',
               'splatt_cpals': 'splatt'}
VERSIONS = {p: installed_version(p) for p in sorted(set(PACKAGE_FOR.values()))}
SPLATT_SHA256 = hashlib.sha256(Path(SPLATT_EXEC).read_bytes()).hexdigest()
VERSIONS.update(numpy=np.__version__, scipy=installed_version('scipy'),
                psutil=psutil.__version__)
print(pd.Series(VERSIONS, name='Installed version').to_string())

manifest = dict(protocol_revision='linux-overrank-fast-splatt-v3-fit-4e-4-native-v3-auto-threads', profile=PROFILE, family=FAMILY, cases=CASES, trials=TRIALS,
                solvers=SOLVERS, rank_pairs=RANK_PAIRS, nonzeros_per_column=NONZEROS_PER_COLUMN, base_seed=BASE_SEED,
                timeout_s=TIMEOUT_S,
                ram_limit_gib=RAM_LIMIT_GIB, rss_sample_s=RSS_SAMPLE_S,
                thread_policy=f'{THREADS} threads, no explicit OpenMP binding',
                cpu_affinity=sorted(os.sched_getaffinity(0)), splatt_executable_sha256=SPLATT_SHA256,
                inherited_thread_env={k: THREAD_ENV.get(k, os.environ.get(k)) for k in (
                    'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS',
                    'KOKKOS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_PROC_BIND','OMP_PLACES','OMP_MAX_ACTIVE_LEVELS')},
                generator_max_nnz=MAX_TENSOR_NONZEROS,
                max_generation_attempts=MAX_GENERATION_ATTEMPTS,
                solver_max_n=SOLVER_MAX_N, versions=VERSIONS,
                platform=platform.platform(), python=sys.version,
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                data_policy='full tensor Frobenius / zeros known',
                memory_policy='per-attempt sampled process-tree RSS including retained session state and warm-up if performed',
                execution_policy='persistent Python process per solver and L; SPLATT CLI child per task; deterministic regenerated input' ,
                cpu_policy='worker process_time plus reaped children CPU for solver/request; sampled process-tree peak cores and threads',
                optimization_policy='native solver stopping criteria; fit-improvement tolerance; local optimization tensor; original adaptive MLSVD search',
                fit_tolerance=FIT_TOL,
                tensorfox_small_cpd_threshold=0,
                fit_policy='native stopping rules preserved; no solver code modifications; fit tolerance passed via supported interfaces',
                solver_option_overrides={
                    'genten_cpals': {'tol': FIT_TOL},
                    'splatt_cpals': {'threads': THREADS, 'tol': FIT_TOL, 'empty_slices': 'compact and restore', 'interface': 'CLI text factors'},
                    'tensorfox_dgn_min': dict(start_svd_n_components=1, step=1,
                                              max_svd_n_components='requested rank R',
                                              target='strictly smaller than same-case genten_cpals error')})
manifest = json.loads(json.dumps(manifest))  # Normalize tuples/lists for reliable JSON manifest comparisons.
MANIFEST = RUN_DIR / 'manifest.json'
RESULTS_CSV = RUN_DIR / 'results.csv'


def atomic_write_text(path, contents):
    """Replace one file in-place only after its new contents have been flushed."""
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with open(temp, 'w', encoding='utf8') as f:
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


# Fresh Linux campaign; never silently reuse Windows results.
old_memory_limit = RAM_LIMIT_GIB
history = [RAM_LIMIT_GIB]
if MANIFEST.exists():
    previous = json.loads(MANIFEST.read_text(encoding='utf8'))
    old_memory_limit = previous.get('ram_limit_gib')
    ignored = {'ram_limit_gib', 'ram_limit_history', 'resume_policy'}
    if MAX_TENSOR_NONZEROS >= previous.get('generator_max_nnz', float('inf')):
        ignored.add('generator_max_nnz')
    differing = [k for k in set(previous) | set(manifest)
                 if k not in ignored and previous.get(k) != manifest.get(k)]
    if differing:
        raise RuntimeError('Scientific or environment settings changed: '+', '.join(sorted(differing))
                           +'. Do not mix incompatible campaigns.')
    history = previous.get('ram_limit_history', [old_memory_limit])
    if RAM_LIMIT_GIB not in history:
        history.append(RAM_LIMIT_GIB)
elif RESULTS_CSV.exists():
    raise RuntimeError('results.csv exists without manifest.json; do not reuse unverified results.')
manifest['ram_limit_history'] = history
manifest['resume_policy'] = 'skip ok; retry other non-ok independently; atomic upsert'

if RESULTS_CSV.exists() and not RESUME:
    raise RuntimeError('results.csv already exists. Enable RESUME or use a new RUN_DIR.')
atomic_write_text(MANIFEST, json.dumps(manifest, indent=2))

# Stable order of a clean first-pass run: CASES -> trial -> SOLVERS.
TASK_ORDER = {}
for L, NZ, n, K, R in CASES:
    for trial in range(TRIALS):
        case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
        for solver in SOLVERS:
            TASK_ORDER[(case_id, solver)] = len(TASK_ORDER)


# Exact keys of the removed configuration, for migration of existing results.
EXCLUDED_CASE_IDS = set()
if PROFILE == 'overrank':
    EXCLUDED_CASE_IDS = {
        f'{FAMILY}_L{L}_NZ{NONZEROS_PER_COLUMN*40}_n{n}_K40_R20_t{trial:02d}'
        for L in ORDERS for n in N_VALUES for trial in range(TRIALS)
    }
EXCLUDED_TASKS = {(case_id, solver) for case_id in EXCLUDED_CASE_IDS for solver in SOLVERS}


def task_key(row):
    return (str(row['case_id']), str(row['solver']))


def ordered_unique_results(frame):
    """One record per planned task; prefer an existing ok to any failed duplicate."""
    if frame.empty:
        return frame.copy()
    if not {'case_id','solver','status'}.issubset(frame.columns):
        raise ValueError('results.csv lacks case_id, solver or status.')
    df = frame.copy()
    keys = [task_key(row) for row in df.to_dict('records')]
    unknown = sorted(set(keys) - set(TASK_ORDER))
    if unknown:
        raise ValueError(f'{len(unknown)} result keys are not in the active configuration; example: {unknown[0]}.')
    df['_ok_priority'] = df['status'].astype(str).str.strip().str.lower().eq('ok').astype(int)
    # Stable sorting plus keep=last prefers a successful row; otherwise the latest attempt.
    df = df.sort_values('_ok_priority', kind='stable')
    df = df.drop_duplicates(['case_id', 'solver'], keep='last')
    df['_task_order'] = [TASK_ORDER[task_key(r)] for r in df.to_dict('records')]
    df = df.sort_values('_task_order', kind='stable').drop(columns=['_task_order', '_ok_priority'])
    return df.reset_index(drop=True)


def write_results_atomic(frame):
    temp = RESULTS_CSV.with_name(f'.{RESULTS_CSV.name}.{os.getpid()}.tmp')
    try:
        with open(temp, 'w', newline='', encoding='utf8') as f:
            frame.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, RESULTS_CSV)
    finally:
        temp.unlink(missing_ok=True)


def current_results():
    return pd.read_csv(RESULTS_CSV, float_precision='round_trip') if RESULTS_CSV.exists() else pd.DataFrame()


# Restore canonical CSV order on resume; preserve original RAM caps.
results_state = current_results()
if not results_state.empty:
    if 'ram_limit_gib' not in results_state.columns:
        results_state['ram_limit_gib'] = old_memory_limit
    if not {'case_id', 'solver', 'status'}.issubset(results_state.columns):
        raise ValueError('results.csv lacks case_id, solver or status.')
    retired = results_state['solver'].eq('tensorfox_dgn_out_of_core')
    if retired.any():
        print(f'Removed {int(retired.sum())} retired out-of-core result rows.')
        results_state = results_state.loc[~retired].copy()
    excluded = np.array([task_key(row) in EXCLUDED_TASKS
                         for row in results_state.to_dict('records')], dtype=bool)
    removed = int(excluded.sum())
    results_state = ordered_unique_results(results_state.loc[~excluded])
    write_results_atomic(results_state)
    if removed:
        print(f'Removed {removed} existing result rows for K=40, R=20.')

# Remove only adaptive checkpoints belonging to the excluded cases.
for case_id in EXCLUDED_CASE_IDS:
    (CHECKPOINT_DIR / (case_id + '.json')).unlink(missing_ok=True)


def save_result(row):
    """Atomic upsert: replace any previous row for this case/solver."""
    global results_state
    key = task_key(row)
    if key not in TASK_ORDER:
        raise ValueError(f'Unknown task key: {key}')
    if not results_state.empty:
        good = results_state.loc[(results_state['case_id'] == key[0]) &
                                 (results_state['solver'] == key[1]) &
                                 (results_state['status'] == 'ok')]
        if len(good):
            raise RuntimeError(f'Refusing to overwrite successful result: {key}')
        retained = results_state.loc[~((results_state['case_id'] == key[0]) &
                                       (results_state['solver'] == key[1]))]
    else:
        retained = results_state
    results_state = ordered_unique_results(
        pd.concat([retained, pd.DataFrame([row])], ignore_index=True))
    write_results_atomic(results_state)


print(f'Resumable results: {len(results_state)}/{len(TASK_ORDER)} recorded; '
      f'{int(results_state["status"].eq("ok").sum()) if len(results_state) else 0} ok. '
      f'RAM limit: {old_memory_limit} -> {RAM_LIMIT_GIB} GiB.')


def rss_tree_bytes(proc):
    total = 0
    try: family = [proc] + proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied): family = [proc]
    for p in family:
        try: total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    return total


def sample_cpu_tree(proc):
    """Read cumulative CPU seconds and OS threads for a process and its children.

    Missing or exited processes are ignored. This sampling function imposes no additional CPU affinity or thread limits.
    """
    try:
        family = [proc] + proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        family = [proc]
    cpu_by_pid = {}
    threads = 0
    for p in family:
        try:
            t = p.cpu_times()
            cpu_by_pid[p.pid] = float(t.user + t.system)
            threads += p.num_threads()
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return cpu_by_pid, threads


def terminate_tree(proc):
    # Workers have their own process group, including the native SPLATT child.
    # Kill the entire group even if a child was created after the last sample.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def blank_solver_result(info, solver):
    row = dict(info)
    row.update(ram_limit_gib=RAM_LIMIT_GIB, solver=solver, status='pending', elapsed_s=np.nan, warmup_s=np.nan,
               rel_error=np.nan, peak_rss_mib=np.nan, baseline_rss_mib=np.nan,
               incremental_peak_rss_mib=np.nan, wall_s=np.nan,
               cpu_solver_s=np.nan, cpu_solver_avg_cores=np.nan, cpu_warmup_s=np.nan,
               cpu_worker_s=np.nan, cpu_worker_avg_cores=np.nan,
               cpu_peak_cores_sampled=np.nan, cpu_peak_threads_sampled=np.nan,
               load_s=np.nan, import_s=np.nan, metric_s=np.nan,
               error='', error_type='', failure_category='', traceback='',
               svd_n_components=np.nan, target_rel_error=np.nan,
               adaptive_attempts=np.nan, adaptive_total_wall_s=np.nan,
               adaptive_total_elapsed_s=np.nan, adaptive_peak_rss_mib=np.nan,
               adaptive_last_svd=np.nan, adaptive_total_cpu_solver_s=np.nan, target_met=False,
               adaptive_total_warmup_s=np.nan,
               genten_fallback_used=False, primary_error='', primary_error_type='',
               primary_elapsed_s=np.nan, primary_wall_s=np.nan, primary_peak_rss_mib=np.nan,
               timeout_inherited=False, timeout_source_trial=np.nan,
               memory_inherited=False, memory_source_trial=np.nan,
               session_id='', session_log='', session_first_attempt=False, warmup_performed=False,
               splatt_active_dims='', splatt_seed=np.nan, splatt_cli_wall_s=np.nan,
               splatt_native_cpd_s=np.nan, splatt_native_total_s=np.nan, tol_mlsvd=np.nan)
    return row


ACTIVE_SESSION = None


def close_solver_session():
    global ACTIVE_SESSION
    session = ACTIVE_SESSION
    ACTIVE_SESSION = None
    if session is None:
        return
    process = session['process']
    try:
        if process.poll() is None:
            try:
                process.stdin.write('null\n')
                process.stdin.flush()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                terminate_tree(session['monitor'])
                process.wait()
    finally:
        # An abnormal worker exit can leave a live native child.
        if process.returncode not in (0, None):
            terminate_tree(session['monitor'])
        try:
            if process.stdin is not None:
                process.stdin.close()
        except OSError:
            pass
        finally:
            session['log'].close()
            session['log_path'].unlink(missing_ok=True)


atexit.register(close_solver_session)


def get_solver_session(solver, L):
    global ACTIVE_SESSION
    key = (solver, int(L))
    if ACTIVE_SESSION is not None:
        if ACTIVE_SESSION['key'] == key and ACTIVE_SESSION['process'].poll() is None:
            return ACTIVE_SESSION, False
        close_solver_session()
    session_id = f'{solver}_L{L}_{uuid.uuid4().hex[:12]}'
    log_path = WORK_DIR / (session_id + '.session.log')
    env = dict(os.environ)
    env.update(THREAD_ENV)
    env['PYTHONHASHSEED'] = str(BASE_SEED % (2**32))
    log = open(log_path, 'w', encoding='utf8')
    process = None
    try:
        process = subprocess.Popen([sys.executable, '-u', str(WORKER_PATH.resolve()), solver, str(L)],
                                   stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, text=True, encoding='utf8', start_new_session=True)
        monitor = psutil.Process(process.pid)
    except BaseException:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        log.close()
        raise
    ACTIVE_SESSION = dict(key=key, id=session_id, process=process, monitor=monitor,
                          log=log, log_path=log_path)
    print(f'  Session {session_id}', flush=True)
    return ACTIVE_SESSION, True


def run_one_solver(path, info, solver, *, attempt_name=None, worker_options=None):
    row = blank_solver_result(info, solver)
    # Any non-ok task is a fresh attempt: remove all artifacts of its old run.
    # This deliberately never runs for tasks already marked ok.
    stem = info['case_id'] + '__' + solver + (('__' + attempt_name) if attempt_name else '')
    output_file = WORK_DIR/'request_result.json'
    config_file = WORK_DIR/'request_config.json'
    worker_options = {} if worker_options is None else dict(worker_options)
    if 'svd_n_components' in worker_options:
        row['svd_n_components'] = int(worker_options['svd_n_components'])
    for obsolete in (output_file, config_file):
        obsolete.unlink(missing_ok=True)
    if solver in SOLVER_MAX_N and info['n'] > SOLVER_MAX_N[solver]:
        row.update(status='skipped_n', failure_category='skipped_by_policy', error='Configured dimension limit')
        return row
    if VERSIONS[PACKAGE_FOR[solver]] is None:
        row.update(status='missing', failure_category='missing_dependency', error=f"Package not installed: {PACKAGE_FOR[solver]}")
        return row

    # Pair each variant with the same initialization seed as its base solver.
    seed_solver = {
                   'tensorfox_dgn_min': 'tensorfox_dgn',
                   'tensorfox_dgn_smart': 'tensorfox_dgn',
                   'tensorfox_dgn_ttcpd': 'tensorfox_dgn'}.get(solver, solver)
    scratch = WORK_DIR / 'native_scratch'
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir()
    conf = dict(solver=solver, L=int(info['L']), R=info['R'],
                seed=stable_seed(info['case_id'], seed_solver), scratch_dir=str(scratch))
    conf.update(worker_options)
    config_file.write_text(json.dumps(conf), encoding='utf8')
    started = time.perf_counter()
    max_rss = 0
    peak_threads = 0
    peak_cores = 0.0
    last_cpu_by_pid = {}
    last_sample_time = None
    end_reason = None
    process = None
    monitor = None
    try:
        session, first = get_solver_session(solver, info['L'])
        process, monitor = session['process'], session['monitor']
        row.update(session_id=session['id'], session_first_attempt=first)
        # Only keep diagnostics for the current request, not a session history.
        session['log'].truncate(0)
        session['log'].seek(0)
        # Baseline includes the live session, before sending this task.
        max_rss = rss_tree_bytes(monitor)
        last_cpu_by_pid, peak_threads = sample_cpu_tree(monitor)
        last_sample_time = time.perf_counter()
        request = [str(path.resolve()), str(config_file.resolve()), str(output_file.resolve())]
        process.stdin.write(json.dumps(request) + '\n')
        process.stdin.flush()
        while True:
            now = time.perf_counter()
            rss = rss_tree_bytes(monitor)
            max_rss = max(max_rss, rss)
            cpu_by_pid, threads_seen = sample_cpu_tree(monitor)
            peak_threads = max(peak_threads, threads_seen)
            dt = now - last_sample_time
            if dt > 0:
                delta = sum(max(0.0, value - last_cpu_by_pid.get(pid, 0.0))
                            for pid, value in cpu_by_pid.items())
                peak_cores = max(peak_cores, delta / dt)
            last_cpu_by_pid, last_sample_time = cpu_by_pid, now
            if RAM_LIMIT_GIB is not None and max_rss > RAM_LIMIT_GIB*1024**3:
                end_reason = 'ram_limit'
                terminate_tree(monitor)
                process.wait()
                break
            if now - started > TIMEOUT_S:
                end_reason = 'timeout'
                terminate_tree(monitor)
                process.wait()
                break
            if output_file.exists() or process.poll() is not None:
                break
            time.sleep(RSS_SAMPLE_S)
    except (BrokenPipeError, OSError) as exc:
        end_reason = 'error'
        row['error'] = str(exc)
        if process is not None and process.poll() is None:
            terminate_tree(monitor)
            process.wait()
    except BaseException:
        if process is not None and process.poll() is None:
            terminate_tree(monitor)
            process.wait()
        close_solver_session()
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    row.update(peak_rss_mib=max_rss/2**20, wall_s=time.perf_counter()-started,
               cpu_peak_cores_sampled=peak_cores, cpu_peak_threads_sampled=peak_threads)
    if end_reason:
        row.update(status=end_reason, failure_category=end_reason, error=row['error'] or f'Worker interrupted: {end_reason}')
    elif output_file.exists():
        try:
            out = json.loads(output_file.read_text(encoding='utf8'))
            row.update(status=out['status'], warmup_performed=out.get('warmup_performed', False),
                       elapsed_s=out.get('elapsed_s', np.nan),
                       rel_error=out.get('rel_error', np.nan), warmup_s=out.get('warmup_s', np.nan),
                       cpu_solver_s=out.get('cpu_solver_s', np.nan),
                       cpu_solver_avg_cores=out.get('cpu_solver_avg_cores', np.nan),
                       cpu_warmup_s=out.get('cpu_warmup_s', np.nan),
                       cpu_worker_s=out.get('cpu_worker_s', np.nan),
                       baseline_rss_mib=out.get('baseline_rss_mib', np.nan),
                       load_s=out.get('load_s', np.nan),
                       import_s=out.get('import_s', np.nan),
                       metric_s=out.get('metric_s', np.nan),
                       error=out.get('error', ''), error_type=out.get('error_type', ''),
                       failure_category=out.get('failure_category', ''),
                       traceback=out.get('traceback', ''))
            for field in ('splatt_active_dims','splatt_seed','splatt_cli_wall_s',
                          'splatt_native_cpd_s','splatt_native_total_s'):
                if out.get(field) is not None:
                    row[field] = out[field]
            if np.isfinite(row['cpu_worker_s']) and row['wall_s'] > 0:
                row['cpu_worker_avg_cores'] = row['cpu_worker_s'] / row['wall_s']
            base = row['baseline_rss_mib']
            if np.isfinite(base):
                row['incremental_peak_rss_mib'] = max(0.0, row['peak_rss_mib'] - base)
        except Exception as exc:
            row.update(status='error', error=f'Could not read worker output: {exc}')
    else:
        row.update(status='error', failure_category='worker_exit', error=f'Worker exited with return code {process.returncode}')
    # Keep a bounded diagnostic excerpt in CSV only for failures.
    if row['status'] != 'ok':
        if ACTIVE_SESSION is not None:
            try:
                with ACTIVE_SESSION['log_path'].open('rb') as f:
                    f.seek(max(0, f.seek(0, os.SEEK_END)-4000))
                    tail = f.read().decode('utf8', errors='replace').strip()
                if tail:
                    row['traceback'] = (row['traceback']+'\n'+tail).strip()
            except OSError:
                pass
        close_solver_session()
    for artifact in (output_file, config_file):
        artifact.unlink(missing_ok=True)
    shutil.rmtree(scratch, ignore_errors=True)
    return row


def same_case_genten_error(frame, case_id):
    """Reference from the successful GenTen task for this exact tensor."""
    if frame.empty:
        return None
    reference = frame.loc[(frame['case_id'] == case_id) &
                          (frame['solver'] == 'genten_cpals') &
                          (frame['status'] == 'ok'), 'rel_error']
    return pd.to_numeric(reference, errors='coerce').iloc[0] if len(reference) else None


def run_tensorfox_dgn_min(path, info, target_error):
    """First MLSVD size 1..R with strictly smaller error than GenTen."""
    solver = 'tensorfox_dgn_min'
    row = blank_solver_result(info, solver)
    if target_error is None or not np.isfinite(target_error):
        row.update(status='skipped_target', failure_category='reference_unavailable',
                   error='GenTen CP-ALS has no successful finite relative error for this case.')
        return row

    max_svd = int(info['R'])
    checkpoint = CHECKPOINT_DIR / (info['case_id'] + '.json')
    attempts = []
    if checkpoint.exists():
        try:
            saved = json.loads(checkpoint.read_text(encoding='utf8'))
            if (saved.get('case_id') == info['case_id']
                    and saved.get('target_error') == target_error
                    and saved.get('max_svd') == max_svd):
                attempts = saved['attempts']
                # Increasing the RAM limit invalidates only the old resource
                # failure (and any subsequent search steps), not prior successes.
                for j, item in enumerate(attempts):
                    old_cap = pd.to_numeric(item.get('ram_limit_gib'), errors='coerce')
                    if (item['status'] in ('memory_error', 'ram_limit')
                            and (RAM_LIMIT_GIB is None or
                                 (pd.notna(old_cap) and old_cap < RAM_LIMIT_GIB))):
                        attempts = attempts[:j]
                        break
        except (ValueError, KeyError, TypeError):
            pass

    for components in range(1, max_svd + 1):
        prior = next((item for item in attempts if item['svd_n_components'] == components), None)
        if prior is None:
            result = run_one_solver(path, info, solver, attempt_name=f'svd{components}',
                                    worker_options={'svd_n_components': components})
            # The complete monitor row is checkpointed, allowing an interrupted
            # notebook to resume without repeating already measured dimensions.
            attempts.append(result)
            CHECKPOINT_DIR.mkdir(exist_ok=True)
            atomic_write_text(checkpoint, json.dumps({
                'case_id': info['case_id'], 'target_error': target_error,
                'max_svd': max_svd, 'attempts': attempts},
                default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))
        else:
            result = prior
        err = pd.to_numeric(result.get('rel_error'), errors='coerce')
        print(f"  Tensor Fox min: svd_n_components={components}, "
              f"status={result['status']}, error={err:.6g}, target={target_error:.6g}" +
              (' [cached]' if prior is not None else ''), flush=True)
        final = result
        if result['status'] == 'ok' and np.isfinite(err) and err < target_error:
            final_status = 'ok'
            break
        if result['status'] in ('timeout', 'ram_limit', 'memory_error', 'missing', 'skipped_n') or result.get('failure_category') == 'worker_exit':
            final_status = result['status']
            break
    else:
        successful = [item for item in attempts if item['status'] == 'ok'
                      and np.isfinite(pd.to_numeric(item.get('rel_error'), errors='coerce'))]
        final_status = 'target_unmet' if successful else 'error'
        if successful:
            # Preserve the best observed approximation, not a final failed worker.
            final = min(successful, key=lambda item: float(item['rel_error']))

    total_wall = sum(float(item['wall_s']) for item in attempts
                     if pd.notna(item.get('wall_s')))
    total_solve = sum(float(item['elapsed_s']) for item in attempts
                      if pd.notna(item.get('elapsed_s')))
    peak_rss = max((float(item['peak_rss_mib']) for item in attempts
                    if pd.notna(item.get('peak_rss_mib'))), default=np.nan)
    final = dict(final)
    final.update(status=final_status, target_rel_error=target_error,
                 target_met=(final_status == 'ok'), adaptive_attempts=len(attempts),
                 adaptive_last_svd=attempts[-1]['svd_n_components'],
                 adaptive_total_cpu_solver_s=sum(float(item['cpu_solver_s']) for item in attempts if pd.notna(item.get('cpu_solver_s'))),
                 adaptive_total_wall_s=total_wall,
                 adaptive_total_elapsed_s=total_solve, adaptive_peak_rss_mib=peak_rss,
                 adaptive_total_warmup_s=sum(float(item['warmup_s']) for item in attempts if pd.notna(item.get('warmup_s'))))
    if final_status == 'target_unmet':
        final.update(failure_category='target_unmet',
                     error=f'No error < {target_error:.17g} through svd_n_components={max_svd}.')
    elif final_status == 'error':
        final.update(failure_category='adaptive_search_failed',
                     error=f'All {len(attempts)} MLSVD sizes failed; see adaptive checkpoint.')
    return final


# ## 7. Run experiments
# 
# GenTen precedes dGN Min. Results and adaptive checkpoints are retained only within the new uniform-fit campaign. Old campaign manifests are not migrated. Successful results are skipped; unsuccessful results are retried independently. Never run two campaigns into the same output directory simultaneously. The legacy grid migration for (R,K) = (20,40) is unchanged.
# 
# The optional single-solver examples below are disabled by default.
# 

# In[7]:


# Fail fast before starting the campaign if a required dependency is absent.
for solver in RUN_SOLVERS:
    if VERSIONS[PACKAGE_FOR[solver]] is None:
        raise ImportError(f'Missing dependency: {PACKAGE_FOR[solver]}')
if len(set(RUN_SOLVERS)) != len(RUN_SOLVERS) or not set(RUN_SOLVERS).issubset(SOLVERS):
    raise ValueError('RUN_SOLVERS must contain distinct registered solvers.')
if ('genten_cpals' in RUN_SOLVERS and 'tensorfox_dgn_min' in RUN_SOLVERS and
        RUN_SOLVERS.index('genten_cpals') > RUN_SOLVERS.index('tensorfox_dgn_min')):
    raise ValueError('GenTen must precede dGN Min.')
existing = current_results()
completed = (set(task_key(r) for r in existing.loc[existing['status'].eq('ok')].to_dict('records'))
             if RESUME and len(existing) else set())
print(f'Already ok: {len(completed)} | recorded: {len(existing)}/{len(TASK_ORDER)} | RAM limit: {RAM_LIMIT_GIB} GiB')


def case_info_without_generation(L, NZ, n, K, R, trial):
    case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    return dict(case_id=case_id, family=FAMILY, L=L, NZ=NZ, n=n, K=K, R=R,
                trial=trial, seed=stable_seed(FAMILY, L, NZ, n, K, R, trial),
                generated_nnz=np.nan, generation_attempts=np.nan, factor_ranks=np.nan,
                all_factor_ranks_gt_R=np.nan, input_norm=np.nan)


try:
    for solver in RUN_SOLVERS:
        for L_current in ORDERS:
            close_solver_session()
            for case_no, (L, NZ, n, K, R) in enumerate(CASES, start=1):
                if L != L_current:
                    continue
                for trial in range(TRIALS):
                    info = case_info_without_generation(L, NZ, n, K, R, trial)
                    case_id = info['case_id']
                    if (case_id, solver) in completed:
                        continue
                    data_path = None
                    checkpoint = CHECKPOINT_DIR / (case_id + '.json')
                    try:
                        target = (same_case_genten_error(results_state, case_id)
                                  if solver == 'tensorfox_dgn_min' else None)
                        if solver == 'tensorfox_dgn_min':
                            # A recorded non-ok adaptive search is retried from scratch;
                            # only an interrupted, unrecorded search uses its checkpoint.
                            if len(results_state) and ((results_state['case_id'] == case_id) &
                                    (results_state['solver'] == solver)).any():
                                checkpoint.unlink(missing_ok=True)
                        if solver == 'tensorfox_dgn_min' and (target is None or not np.isfinite(target)):
                            result = run_tensorfox_dgn_min(None, info, target)
                        else:
                            try:
                                data_path, info = prepare_dataset(L, NZ, n, K, R, trial)
                            except Exception as exc:
                                result = blank_solver_result(info, solver)
                                result.update(status='generation_failed',
                                    failure_category='generation_limit' if isinstance(exc, MemoryError) else 'generation_error',
                                    error_type=type(exc).__name__, error=str(exc))
                            else:
                                if solver == 'tensorfox_dgn_min':
                                    result = run_tensorfox_dgn_min(data_path, info, target)
                                else:
                                    result = run_one_solver(data_path, info, solver)
                        save_result(result)
                        if solver == 'tensorfox_dgn_min':
                            checkpoint.unlink(missing_ok=True)
                        if result['status'] == 'ok':
                            completed.add((case_id, solver))
                        print(f"[{case_no}/{len(CASES)} t={trial:02d}] {solver:25} "
                              f"{result['status']:14} L={L:2d} n={n:6d} K={K:2d} R={R:2d} "
                              f"t={result['elapsed_s']:.3g}s err={result['rel_error']:.3g} "
                              f"RSS={result['peak_rss_mib']:.1f} MiB CPU={result['cpu_solver_avg_cores']:.2f} cores", flush=True)
                    finally:
                        (WORK_DIR / 'dataset.npz').unlink(missing_ok=True)
finally:
    close_solver_session()
    (WORK_DIR / 'dataset.npz').unlink(missing_ok=True)
    shutil.rmtree(WORK_DIR / 'native_scratch', ignore_errors=True)
    if CHECKPOINT_DIR.exists() and not any(CHECKPOINT_DIR.iterdir()):
        CHECKPOINT_DIR.rmdir()

results = current_results()
print(f'\nResults saved: {RESULTS_CSV} ({len(results)} rows).')
if len(results):
    print(results.groupby(['solver','status']).size().unstack(fill_value=0).to_string())


# In[ ]:

# Optional standalone examples; excluded from the default campaign.
RUN_SINGLE_TESTS = False
if RUN_SINGLE_TESTS:
    # Single Tensor Fox test - no files saved.
    L = 9
    K = 40
    n = 2000
    trial = 0
    NZ = NONZEROS_PER_COLUMN*K
    R = 40
    ooc = False

    # Tensor Fox parameters.
    fox_params = dict(tol_improv=FIT_TOL, method='dGN', display=3, profile=False, svd_n_components=10, small_cpd_threshold=0)

    # Generate the tensor using the benchmark's generator and seed.
    family = 'full_rank'
    case_id = f'{family}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    seed = stable_seed(family, L, NZ, n, K, R, trial)
    rng = np.random.default_rng(seed)
    dims = (n,) * L

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        factors = [random_sparse_factor(n, K, NZ, rng, family) for _ in range(L)]
        if disjoint_tensor_supports(factors, K):
            break
    else:
        raise RuntimeError('No disjoint tensor support generated within the attempt limit.')

    data, idxs, candidates = factors_to_sparse_tensor(factors, dims, K, MAX_TENSOR_NONZEROS)
    assert len(data) == candidates == K*NONZEROS_PER_COLUMN**L

    ranks = [factor_rank(f, n, K) for f in factors]
    assert all(rank == K for rank in ranks)

    # Reuse the benchmark's error routines.
    worker = {'__name__': '_single_tensorfox_test'}
    exec(WORKER_SOURCE, worker)
    relative_error = worker['relative_frobenius_sparse']
    unfold_model = worker['unfold_model']

    import TensorFox as tfx

    # Configure Tensor Fox.
    class Options:
        pass

    for key, value in fox_params.items():
        setattr(Options, key, value)

    X = [np.asarray(data, dtype=np.float64), np.asarray(idxs, dtype=np.int64), np.asarray(dims, dtype=np.int64)]

    if ooc:
        names = ["data", "idxs", "dims"]
        for name, arr in zip(names, X):
            np.save(f"{name}.npy", arr)
        X = [np.load(f"{n}.npy", mmap_mode="r") for n in names]

    solver_seed = stable_seed(case_id, 'tensorfox_dgn')
    np.random.seed(solver_seed % (2**32))
    worker['random'].seed(solver_seed)

    process = psutil.Process()
    rss_before = process.memory_info().rss / 2**20

    # Measured execution.
    t0 = time.perf_counter()
    c0 = time.process_time()

    factors, output = tfx.cpd(X, R, Options)
    solution = unfold_model(factors)

    elapsed_s = time.perf_counter() - t0
    cpu_solver_s = time.process_time() - c0
    rss_after = process.memory_info().rss / 2**20

    # Full-tensor Frobenius error, including implicit zeros.
    error = relative_error(data, idxs, solution)

    results[svd_n_components] = [error, elapsed_s]

    print('\n' + '=' * 55)
    print('Tensor Fox - single test')
    print('=' * 55)
    print(f'L = {L}, n = {n}, K = {K}, R = {R}, NZ = {NZ}')
    print(f'Trial:                  {trial}')
    print(f'Factor ranks:           {ranks}')
    print(f'Tensor nonzeros:        {len(data)}')
    print(f'Tensor density:         {len(data) / n**L:.6e}')
    print(f'Tensor Fox parameters:  {fox_params}')
    print('-' * 55)
    print(f'Relative error:         {error:.12g}')
    print(f'Solve time:             {elapsed_s:.4f} s')
    print(f'Average CPU cores:      {cpu_solver_s / elapsed_s:.2f}')
    print(f'RSS before solve:       {rss_before:.2f} MiB')
    print(f'RSS after solve:        {rss_after:.2f} MiB')
    print(output.stop_msg())
    print('=' * 55)


    # In[ ]:


    # Single GenTen CP-ALS test - no files saved.
    L = 11
    K = 40
    n = 512000
    trial = 4
    NZ = NONZEROS_PER_COLUMN*K
    R = 40

    # GenTen CP-ALS parameters.
    als_params = dict(tol=FIT_TOL)

    # Generate the tensor using the benchmark's generator and seed.
    family = 'full_rank'
    case_id = f'{family}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    seed = stable_seed(family, L, NZ, n, K, R, trial)
    rng = np.random.default_rng(seed)
    dims = (n,) * L

    if K*NONZEROS_PER_COLUMN**L > MAX_TENSOR_NONZEROS:
        raise MemoryError('Requested tensor exceeds MAX_TENSOR_NONZEROS.')

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        factors = [random_sparse_factor(n, K, NZ, rng, family) for _ in range(L)]
        if disjoint_tensor_supports(factors, K):
            break
    else:
        raise RuntimeError('No disjoint tensor support generated within the attempt limit.')

    data, idxs, candidates = factors_to_sparse_tensor(factors, dims, K, MAX_TENSOR_NONZEROS)

    assert len(data) == candidates == K*NONZEROS_PER_COLUMN**L

    ranks = [factor_rank(f, n, K) for f in factors]
    assert all(rank == K for rank in ranks)

    # Reuse the benchmark's error routines.
    worker = {'__name__': '_single_genten_test'}
    exec(WORKER_SOURCE, worker)
    relative_error = worker['relative_frobenius_sparse']
    unfold_model = worker['unfold_model']

    import pygenten as gt

    solver_seed = stable_seed(case_id, 'genten_cpals')
    np.random.seed(solver_seed % (2**32))
    worker['random'].seed(solver_seed)

    process = psutil.Process()
    rss_before = process.memory_info().rss / 2**20

    # Measured execution.
    t0 = time.perf_counter()
    c0 = time.process_time()

    T = gt.Sptensor(tuple(dims), np.ascontiguousarray(idxs, dtype=np.uint64), np.ascontiguousarray(data, dtype=np.float64))

    M, init, hist = gt.cp_als(T, rank=R, seed=int(solver_seed), **als_params)

    solution = unfold_model(M.factor_matrices, M.weights)

    elapsed_s = time.perf_counter() - t0
    cpu_solver_s = time.process_time() - c0
    rss_after = process.memory_info().rss / 2**20

    # Full-tensor Frobenius error, including implicit zeros.
    error = relative_error(data, idxs, solution)

    print('\n' + '=' * 55)
    print('GenTen CP-ALS - single test')
    print('=' * 55)
    print(f'L = {L}, n = {n}, K = {K}, R = {R}, NZ = {NZ}')
    print(f'Trial:                  {trial}')
    print(f'Factor ranks:           {ranks}')
    print(f'Tensor nonzeros:        {len(data)}')
    print(f'Tensor density:         {len(data) / n**L:.6e}')
    print(f'GenTen parameters:      {als_params}')
    print('-' * 55)
    print(f'Relative error:         {error:.12g}')
    print(f'Solve time:             {elapsed_s:.4f} s')
    print(f'Average CPU cores:      {cpu_solver_s / elapsed_s:.2f}')
    print(f'RSS before solve:       {rss_before:.2f} MiB')
    print(f'RSS after solve:        {rss_after:.2f} MiB')
    print('=' * 55)


    # In[ ]:


    # Single SPLATT test - no persistent files saved.
    L = 3
    K = 40
    n = 2000
    trial = 5
    NZ = NONZEROS_PER_COLUMN*K
    R = 10

    # Generate the tensor using the benchmark's generator and seed.
    family = 'full_rank'
    case_id = f'{family}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    seed = stable_seed(family, L, NZ, n, K, R, trial)
    rng = np.random.default_rng(seed)
    dims = (n,) * L

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        factors = [random_sparse_factor(n, K, NZ, rng, family) for _ in range(L)]
        if disjoint_tensor_supports(factors, K):
            break
    else:
        raise RuntimeError('No disjoint tensor support generated within the attempt limit.')

    data, idxs, candidates = factors_to_sparse_tensor(factors, dims, K, MAX_TENSOR_NONZEROS)
    assert len(data) == candidates == K*NONZEROS_PER_COLUMN**L

    ranks = [factor_rank(f, n, K) for f in factors]
    assert all(rank == K for rank in ranks)

    worker = {'__name__': '_single_splatt_test'}
    exec(WORKER_SOURCE, worker)
    solver = 'splatt_cpals'
    solver_seed = stable_seed(case_id, 'splatt_cpals')
    conf = {'splatt_verbose': True}
    t0 = time.perf_counter()
    c0 = time.process_time() + worker['child_cpu_seconds']()
    solution = worker['run_splatt'](solver, data, idxs, dims, R, solver_seed, conf)
    elapsed_s = time.perf_counter() - t0
    cpu_solver_s = time.process_time() + worker['child_cpu_seconds']() - c0
    error = worker['relative_frobenius_sparse'](data, idxs, solution)
    print('\n' + '='*55)
    print(solver, '- single test')
    print(f'L = {L}, n = {n}, K = {K}, R = {R}, NZ = {NZ}')
    print(f'Trial:                  {trial}')
    print(f'Factor ranks:           {ranks}')
    print(f'Tensor nonzeros:        {len(data)}')
    print(f'Tensor density:         {len(data) / n**L:.6e}')
    print(f'Relative error:         {error:.12g}')
    print(f'Solve time:             {elapsed_s:.4f} s')
    print(f'Average CPU cores:      {cpu_solver_s / elapsed_s:.2f}')
    for key, value in conf['_splatt_metrics'].items():
        print(f'{key}: {value}')
    print('='*55)

