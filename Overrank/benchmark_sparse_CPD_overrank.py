#!/usr/bin/env python
# coding: utf-8

# # Sparse CPD Benchmark — Linux / WSL 2
# 
# A campaign using the same synthetic tensors, seeds, target ranks, error metric and non-stopping solver settings as the original overrank benchmark. All solvers run under the same Linux environment (`tfx_env_linux`) with the number of threads determined automatically from the process CPU affinity. Run the script directly without arguments.
# 
# Results are stored in `cpd_sparse_results_overrank`. Do not copy old Windows results into this directory. Successful rows are never overwritten on resume. This revision includes `tensorfox_dgn_out_of_core` in the regular solver list. On resume, all configured solvers follow the existing resume policy. Only the manifest, results CSV and necessary unfinished/adaptive retry checkpoints persist. Temporary COO datasets, worker communication and native outputs are placed in the Linux temporary filesystem and cleaned up during normal execution. No plots or auxiliary tables are generated.
# 
# 
# This uniform-fit campaign writes to a new results directory; earlier campaigns are not reused.

# ## 2. Experiment configuration
# 
# - `smoke`: four small configurations, two trials per configuration; 72 tasks.
# - `overrank`: orders 3, 4, 5; dimensions 500, 2000, 8000, 32000; generating ranks 10, 20, 40; 80 nonzero entries per generating factor; 15 trials; target rank 10. 36 configurations, 540 tensors, 4,860 tasks.
# 
# GenTen CP-ALS remains the reference for the adaptive Tensor Fox MLSVD search.
# 
# **SPLATT comparison caveat:** its CLI infers dimensions from the coordinates and the project recommends removing empty slices before CPD ([documentation](https://github.com/ShadenSmith/splatt)). The adapter compacts each active mode, runs SPLATT, and restores zero rows in the original dimensions before measuring the common error. This preserves the optimal rank-constrained approximation error, but changes the work SPLATT performs; record `splatt_active_dims` and do not interpret its curve as native scalability in the original dimension. The other solvers receive the unchanged original tensor. The installed CLI exports factors and weights as text with limited precision; near-exact errors can be affected by output rounding. The common Gram-based error itself also suffers cancellation near machine precision. For a precision-critical final comparison, use a full-precision SPLATT C-API adapter, not the rounded CLI output.
# 
# **Out-of-core dGN (last series):** identical tensor, rank, solver seed and native options to `tensorfox_dgn`, except that its input is stored as separate `.npy` files and opened as read-only memory maps. File generation is outside the solve timer, like the existing dataset generation; Tensor Fox's sorting, compression and internal disk I/O are inside it. All scratch files are on the native Linux temporary filesystem. The same full-tensor error metric and RSS sampling are retained. Out-of-core is not a fixed RAM cap: Tensor Fox can retain small sorted records and the compressed core in RAM.
# 
# 
# **Fit-improvement tolerance:** `4e-4`, with `fit = 1 - relative Frobenius error`. GenTen uses `tol`, SPLATT uses `--tol` (also stops for exact fit), and Tensor Fox uses `tol_improv` and `small_cpd_threshold=0` (requires the updated Tensor Fox). pyTensorlab CPD and CPD MLSVDS receive a public optimization callback with the additional exact absolute fit-change criterion, computed from consecutive logged squared residuals after two completed iterations. The standalone NLS series is excluded. All native stopping criteria, iteration limits, numerical safeguards and solver-specific iteration timing are retained; no package code or functions are modified. For compressed methods the fit applies to the tensor being optimized (including individual TT cores), not the original full tensor; reported errors still use the original common metric. The adaptive MLSVD search is unchanged. Former ALS max variants remain consolidated because their tolerances are identical. The former GenTen max error fallback is retained on the single GenTen series with the same tolerance.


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
RUN_DIR = Path(f'cpd_sparse_results_{PROFILE}')
FIT_TOL = 4e-4
BASE_SEED = 20261118
R_TARGET = 10

# All series are computed in this Linux campaign. GenTen precedes the adaptive method.
SOLVERS = [
    'tensorfox_dgn', 'pytensorlab_cpd', 'pytensorlab_cpd_mlsvds',
    'genten_cpals', 'splatt_cpals',
    'tensorfox_dgn_min', 'tensorfox_dgn_smart', 'tensorfox_dgn_ttcpd',
    'tensorfox_dgn_out_of_core',
]
# Run all configured solvers; resume logic skips completed tasks.
RUN_SOLVERS = SOLVERS.copy()

print(f'Available logical CPUs / configured threads: {THREADS}', flush=True)
SPLATT_EXEC = shutil.which('splatt')
if not SPLATT_EXEC:
    raise RuntimeError('SPLATT not found in PATH; see the WSL installation guide.')

RESUME = True                    # Keep 'ok'; reuse configuration timeout/RAM failures; retry other non-ok tasks.
TIMEOUT_S = 10000                # Per attempt, including first-session initialization/warm-up.
RAM_LIMIT_GIB = 48.0             # Process tree limit; None disables. Safe to change on resume.
RSS_SAMPLE_S = 0.05              # RSS sampling interval.
MAX_TENSOR_NONZEROS = 20_000_000  # Reject explosive sparse support products.
MAX_GENERATION_ATTEMPTS = 150

# Optional: skip extremely slow solvers at large dimensions.
# Example: SOLVER_MAX_N = {'splatt_cpals': 2500}
SOLVER_MAX_N = {}

if PROFILE == 'smoke':
    FAMILY = 'paper_uniform'
    CASES = [(L, nz, n, R_TARGET) for L in (3, 4) for nz in (15,)
             for n in (60, 120)]
    TRIALS = 2
elif PROFILE == 'overrank':
    FAMILY = 'full_rank'
    # Fixed NZ per factor; actual nnz(T) can vary with K.
    OVER_NZ = 80
    CASES = [(L, OVER_NZ, n, K)
             for L in (3, 4, 5) for n in (500, 2000, 8000, 32000) for K in (10, 20, 40)]
    TRIALS = 15
else:
    raise ValueError('Invalid PROFILE')

RUN_DIR.mkdir(parents=True, exist_ok=True)
# Temporary native Linux workspace, not part of the benchmark results directory.
# A single dataset and request are retained at a time. Adaptive search checkpoints
# are the only additional persistent state needed for restartability.
if globals().get('ACTIVE_SESSION') is not None:
    close_solver_session()
if globals().get('_WORK_TMP') is not None:
    _WORK_TMP.cleanup()
_WORK_TMP = tempfile.TemporaryDirectory(prefix='cpd_overrank_')
WORK_DIR = Path(_WORK_TMP.name)
CHECKPOINT_DIR = RUN_DIR / 'adaptive_checkpoints'
DATASET_INFO = {}
print('Profile:', PROFILE, '| Family:', FAMILY, '| Cases:', len(CASES),
      '| Trials:', TRIALS, '| Solvers:', len(SOLVERS),
      '| Total tasks:', len(CASES)*TRIALS*len(SOLVERS))


# ## 3. Reproducible sparse tensor generator (CP rank ≤ K)
# 
# The generator samples factor matrices `W^(l)` with exactly `NZ` distinct nonzero **matrix entries** and builds
# 
# $$T=\sum_{k=1}^{K}w_k^{(1)}\circ\cdots\circ w_k^{(L)}.$$
# 
# `paper_uniform` uses uniformly sampled factor coordinates with Gaussian values. It rejects only zero tensors; empty factor columns and reduced effective rank remain possible and are recorded. `full_rank` reserves an exclusive pivot row for every factor column and ensures `rank(W^(l)) = K`; this implies multilinear rank `(K, ..., K)` and CP rank `K` in exact arithmetic. **The two families have different sampling distributions**, so their results must not be pooled as though they were identically distributed.
# 
# For the overrank study, solvers fit **rank R**, while `K > R` guarantees the truncation to `(R, ..., R)` cannot represent the tensor exactly. Tensor coordinates are assembled from matching factor **columns**, with no dense `n**L` tensor allocation.


def stable_seed(*parts):
    key = ':'.join(map(str, (BASE_SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little')


def random_sparse_factor(n, K, nz, rng, family):
    if nz > n*K:
        raise ValueError('NZ exceeds the number of factor entries.')
    if family == 'full_rank' and nz > K + (n-K)*K:
        raise ValueError('NZ is too large for exclusive pivot rows.')
    entries = {}
    if family == 'full_rank':
        if nz < K or n < K:
            raise ValueError('full_rank requires n >= K and NZ >= K.')
        pivots = rng.choice(n, K, replace=False)
        forbidden = set(map(int, pivots))
        for r, row in enumerate(pivots):
            entries[(int(row), r)] = float(rng.standard_normal())
        # Pivot rows never appear in another column: independence is guaranteed.
        while len(entries) < nz:
            row, col = int(rng.integers(0, n)), int(rng.integers(0, K))
            if row not in forbidden and (row, col) not in entries:
                entries[(row, col)] = float(rng.standard_normal())
    else:
        while len(entries) < nz:
            row, col = int(rng.integers(0, n)), int(rng.integers(0, K))
            if (row, col) not in entries:
                entries[(row, col)] = float(rng.standard_normal())
    return entries


def factors_to_sparse_tensor(sparse_factors, dims, K, max_nnz):
    L = len(dims)
    columns = []
    for f in sparse_factors:
        col = [[] for _ in range(K)]
        for (row, r), value in f.items():
            col[r].append((row, value))
        columns.append(col)

    # Conservative upper bound on the number of tuples enumerated.
    total_candidates = sum(math.prod(len(columns[l][k]) for l in range(L))
                           for k in range(K))
    if total_candidates > max_nnz:
        raise MemoryError(f'Sparse expansion requires {total_candidates} terms > {max_nnz}.')

    tensor = defaultdict(float)
    for k in range(K):
        supports = [columns[l][k] for l in range(L)]
        if any(not s for s in supports):
            continue
        for combination in itertools.product(*supports):
            coord = tuple(item[0] for item in combination)
            value = math.prod(item[1] for item in combination)
            tensor[coord] += value

    # Coalesce contributions and remove exact zeros.
    tensor = {coord: val for coord, val in tensor.items() if val != 0.0}
    coords = np.asarray(list(tensor), dtype=np.int64).reshape(-1, L)
    values = np.asarray(list(tensor.values()), dtype=np.float64)
    return values, coords, total_candidates


def factor_rank(factor, n, K):
    rr = np.fromiter((i for i, j in factor), dtype=np.int64)
    cc = np.fromiter((j for i, j in factor), dtype=np.int64)
    vv = np.fromiter(factor.values(), dtype=np.float64)
    W = coo_matrix((vv, (rr, cc)), shape=(n, K)).tocsr()
    # Small n x K factor; no dense tensor is formed.
    return int(np.linalg.matrix_rank(W.toarray()))


def prepare_dataset(L, NZ, n, K, R, trial, *, out_of_core=False):
    case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    path = WORK_DIR / 'dataset.npz'
    dims = (n,) * L
    seed = stable_seed(FAMILY, L, NZ, n, K, R, trial)
    rng = np.random.default_rng(seed)
    if FAMILY == 'paper_uniform' and NZ > n*K:
        raise ValueError('NZ > n*K')
    for attempt in range(1, MAX_GENERATION_ATTEMPTS+1):
        factors = [random_sparse_factor(n, K, NZ, rng, FAMILY) for _ in range(L)]
        values, coords, n_candidates = factors_to_sparse_tensor(
            factors, dims, K, MAX_TENSOR_NONZEROS)
        if len(values):
            break
    else:
        raise RuntimeError('No nonzero tensor generated within the attempt limit.')
    ranks = tuple(factor_rank(f, n, K) for f in factors)
    if FAMILY == 'full_rank' and any(rank != K for rank in ranks):
        raise AssertionError('full_rank construction must have column rank K.')
    if out_of_core:
        path = WORK_DIR / 'dataset_ooc'
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir()
        np.save(path / 'data.npy', values, allow_pickle=False)
        np.save(path / 'idxs.npy', coords, allow_pickle=False)
        np.save(path / 'dims.npy', np.asarray(dims, np.int64), allow_pickle=False)
    else:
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


# Worker source, generated in the temporary native-Linux workspace.
WORKER_SOURCE = f'FIT_TOL = {FIT_TOL!r}\n' + r'''# Generated by the notebook; no manual editing required.
import os, sys, json, time, traceback, warnings, importlib.metadata, random, gc
from pathlib import Path
import numpy as np
import subprocess, tempfile, resource, re, shutil


# Common GenTen CP-ALS stopping rule (tolerance from configuration cell).

def fit_change_reached(fval, norm_sq, tolerance=FIT_TOL):
    # fval[0] is the initialization, not a completed iteration.
    if len(fval) < 3:
        return False
    a, b = map(float, fval[-2:])
    if not (np.isfinite(a) and np.isfinite(b) and a >= 0 and b >= 0):
        return False
    return abs(np.sqrt(2*a/norm_sq) - np.sqrt(2*b/norm_sq)) < tolerance


def pytensorlab_fit_optimizer(T, Tinit, options=None):
    # Public optimization callback for tl.cpd; no changes to package functions.
    import pytensorlab as tl
    from pytensorlab.optimization import (
        IterativeSolverOptions, NewtonDirectProblem, NewtonIterativeProblem,
        OptimizationOptions, OptimizationProgressLogger, ProgressPrinter,
        StoppingCriterionCustom, VoidPrinter, minimize_trust_region)

    # Same problem setup and defaults as cpd_nls for these real CPD benchmarks.
    options = tl.CPDNlsOptions.from_options(options)
    large_scale = options.large_scale
    if large_scale is None:
        large_scale = sum(A.size for A in Tinit.factors) > 500
    preconditioner = options.preconditioner and large_scale
    kernel = tl.PolyadicKernel(T, use_gramian=True, use_preconditioner=preconditioner)
    kernel.isvalid(Tinit)
    log = OptimizationProgressLogger(tl.cpd_nls)
    if large_scale:
        problem = NewtonIterativeProblem(
            kernel.objfun, kernel.gradient, kernel.hessian_vector,
            preconditioner=kernel.M_blockJacobi if preconditioner else None,
            solver=options.internal_solver,
            solver_options=IterativeSolverOptions(
                tolerance=options.tol_internal_residual,
                max_iterations=options.max_internal_iterations))
        log.add_custom_list_field('matvecs_cg', 'nmatvec')
        log.add_custom_list_field('residual_cg', 'residual')
    else:
        problem = NewtonDirectProblem(kernel.objfun, kernel.gradient, kernel.hessian)
    problem.serialize = kernel.serialize
    problem.deserialize = kernel.deserialize
    printer = VoidPrinter() if options.display == 0 else ProgressPrinter(display=options.display)

    norm_sq = float(tl.frob(T, squared=True))
    if not np.isfinite(norm_sq) or norm_sq <= 0:
        raise ValueError('Fit requires a finite nonzero tensor norm.')
    criterion = StoppingCriterionCustom(
        'absolute change in fit', f'absolute fit change < {FIT_TOL:g}',
        test=lambda log: fit_change_reached(log.fval, norm_sq))
    return minimize_trust_region(
        problem, Tinit, options=OptimizationOptions.from_options(options),
        log=log, printer=printer, extra_stopping_criteria=[criterion],
        stopping_criteria_protocol='append')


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
                'tensorfox_dgn_ttcpd', 'tensorfox_dgn_out_of_core'):
        import TensorFox as tfx

        class Options:
            method = 'dGN'
            tol_improv = FIT_TOL
            small_cpd_threshold = 0
        if name == 'tensorfox_dgn_out_of_core':
            # np.asarray would strip the memmap subclass and disable out-of-core.
            if not isinstance(data, np.memmap) or not isinstance(idxs, np.memmap):
                raise TypeError('Out-of-core dGN requires memory-mapped data and indices.')
            X = [data, idxs, np.asarray(dims, np.int64)]
            Options.out_of_core_tempdir = conf['scratch_dir']
        else:
            X = [np.asarray(data, np.float64), np.asarray(idxs, np.int64), np.asarray(dims, np.int64)]
        if name == 'tensorfox_dgn_min':
            Options.svd_n_components = int(conf['svd_n_components'])
        elif name == 'tensorfox_dgn_smart':
            Options.initialization = 'smart'
        elif name == 'tensorfox_dgn_ttcpd':
            Options.method = 'ttcpd'
        factors, info = tfx.cpd(X, R, Options)
        return unfold_model(factors)
    if name in ('pytensorlab_cpd', 'pytensorlab_cpd_mlsvds'):
        import pytensorlab as tl
        T = tl.SparseTensor(data, tuple(idxs[:, j] for j in range(len(dims))), tuple(dims))
        kwargs = dict(nterm=R, refinement=False, print_steps=False,
                      optimization=pytensorlab_fit_optimizer, optimization_options=tl.CPDNlsOptions())
        if name == 'pytensorlab_cpd_mlsvds':
            kwargs['compression'] = tl.mlsvds
        M, info = tl.cpd(T, **kwargs)
        return unfold_model(M.factors)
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

    elif name.startswith('pytensorlab'):
        import pytensorlab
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
        if conf['solver'] == 'tensorfox_dgn_out_of_core':
            data = np.load(infile / 'data.npy', mmap_mode='r', allow_pickle=False)
            idxs = np.load(infile / 'idxs.npy', mmap_mode='r', allow_pickle=False)
            dims = tuple(int(v) for v in np.load(infile / 'dims.npy', allow_pickle=False))
        else:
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
# These tests do not require CPD libraries. On a tiny synthetic tensor, they check factor rank, COO assembly, exact reconstruction, and agreement between dense and sparse relative-error calculations. Only this tiny test is allowed to form a dense tensor.


# Local self-test: no external CPD solver required.
ff = [random_sparse_factor(12, 3, 8, np.random.default_rng(100+i), 'full_rank')
      for i in range(3)]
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
assert np.count_nonzero(D) == len(vals)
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

# pyTensorlab fit callback: do not compare the first completed iteration to initialization.
fit_test = {"__name__": "_fit_criterion_test"}
exec(WORKER_SOURCE, fit_test)
fit_stop = fit_test["fit_change_reached"]
assert not fit_stop([0.5, 0.125], 1.0)
assert fit_stop([0.5, 0.5*0.2**2, 0.5*0.1998**2], 1.0)
assert not fit_stop([0.5, 0.5*0.2**2, 0.5*0.199**2], 1.0)
assert fit_stop([0.5, 0.5*0.2**2, 0.5*0.2002**2], 1.0)
assert not fit_stop([0.5, 0.02, float("nan")], 1.0)
print("pyTensorlab fit stopping criterion: ok")


# ## 6. Isolated execution, RAM and CPU tracking, and checkpointing
# 
# Persistent Python worker processes are grouped by solver and tensor order; Tensor Fox warms up once per session using the original same-instance untimed solve. GenTen fallback and adaptive Tensor Fox MLSVD logic are retained. SPLATT starts its native executable inside the monitored worker. The original common solve timer includes solver invocation and conversions; for SPLATT this includes compaction, temporary text input/output, process startup and factor restoration. Native SPLATT CPD and total times (rounded as printed by the executable) are separately recorded, not substituted for `elapsed_s`.
# 
# CPU time includes reaped child CPU time as well as Python worker CPU. RSS and peak CPU/thread counts are sampled across the process tree, including SPLATT. Fast children may escape individual peak samples; average CPU time includes them. The affinity guard checks that each worker has access to the configured number of logical CPUs. The thread environment is set automatically and recorded in the manifest. The 48 GiB cap and timeout retain the original semantics.
# 
# The manifest prevents combining incompatible campaigns. The CSV is atomically updated after each result and keeps its original column names (new SPLATT-specific fields added). Successful tasks are skipped and configuration-level timeout/RAM failures reused as before. The adaptive search retains per-case checkpoints when needed for resumption, removing them after a successful or conclusive search. No permanent datasets, log directories, or figures are produced. Temporary diagnostics are retained only as bounded failure excerpts in the CSV.
# 


import importlib.metadata as metadata

def installed_version(pkg):
    if pkg == 'splatt':
        exe = shutil.which('splatt')
        if exe is None: return None
        p = subprocess.run([exe, 'cpd', '--version'], capture_output=True, text=True, check=True)
        return p.stdout.strip() or p.stderr.strip()
    try: return metadata.version(pkg)
    except metadata.PackageNotFoundError: return None

PACKAGE_FOR = {
    'tensorfox_dgn':'TensorFox', 'tensorfox_dgn_min':'TensorFox',
    'tensorfox_dgn_smart':'TensorFox', 'tensorfox_dgn_ttcpd':'TensorFox',
    'tensorfox_dgn_out_of_core':'TensorFox',
    'pytensorlab_cpd':'pytensorlab', 'pytensorlab_cpd_mlsvds':'pytensorlab',
    'genten_cpals':'pygenten',
    'splatt_cpals':'splatt',
}
VERSIONS = {p: installed_version(p) for p in sorted(set(PACKAGE_FOR.values()))}
SPLATT_SHA256 = hashlib.sha256(Path(SPLATT_EXEC).read_bytes()).hexdigest()
VERSIONS.update(numpy=np.__version__, scipy=installed_version('scipy'),
                psutil=psutil.__version__)
print(pd.Series(VERSIONS, name='Installed version').to_string())

manifest = dict(protocol_revision='linux-overrank-splatt-fit-4e-4-native-v3-auto-threads', profile=PROFILE, family=FAMILY, cases=CASES, trials=TRIALS,
                solvers=SOLVERS, R=R_TARGET, base_seed=BASE_SEED,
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
                fit_policy='native stopping rules preserved; no solver code modifications; fit tolerance passed via supported interfaces; pyTensorlab exact fit callback appended to native criteria after two completed iterations',
                solver_option_overrides={
                    'pytensorlab_cpd': {'fit_tolerance': FIT_TOL, 'stopping_criteria_protocol': 'append', 'refinement': False},
                    'pytensorlab_cpd_mlsvds': {'compression': 'mlsvds', 'refinement': False, 'fit_tolerance': FIT_TOL, 'stopping_criteria_protocol': 'append'},
                    'genten_cpals': {
                        'tol': FIT_TOL,
                        'fallback_on_error': dict(maxiters=100, tol=FIT_TOL, full_gram=True,
                                                  rank_def_solver=True, rcond=1e-8, penalty=1e-6)},
                    'splatt_cpals': {'threads': THREADS, 'tol': FIT_TOL, 'empty_slices': 'compact and restore', 'interface': 'CLI text factors'},
                    'tensorfox_dgn_smart': {'initialization': 'smart'},
                    'tensorfox_dgn_ttcpd': {'method': 'ttcpd'},
                    'tensorfox_dgn_out_of_core': {'method': 'dGN', 'input': 'read-only .npy memmaps',
                                                  'out_of_core_tempdir': 'native Linux temporary workspace',
                                                  'input_preparation': 'outside solve timer'}, 
                    'tensorfox_dgn_min': dict(start_svd_n_components=4, step=2,
                                              max_svd_n_components='even ceiling of generating rank K',
                                              target='genten_cpals same-case full Frobenius error')})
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
manifest['resume_policy'] = 'skip ok and solver/configuration timeout or memory failures; retry other non-ok; atomic upsert'

if RESULTS_CSV.exists() and not RESUME:
    raise RuntimeError('results.csv already exists. Enable RESUME or use a new RUN_DIR.')
atomic_write_text(MANIFEST, json.dumps(manifest, indent=2))

# Stable order of a clean first-pass run: CASES -> trial -> SOLVERS.
TASK_ORDER = {}
for L, NZ, n, K in CASES:
    for trial in range(TRIALS):
        case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R_TARGET}_t{trial:02d}'
        for solver in SOLVERS:
            TASK_ORDER[(case_id, solver)] = len(TASK_ORDER)


def task_key(row):
    return (str(row['case_id']), str(row['solver']))


def failure_key(row):
    """Solver and tensor configuration, intentionally excluding the trial."""
    return (str(row['family']), int(row['L']), int(row['NZ']),
            int(row['n']), int(row['K']), int(row['R']), str(row['solver']))


def blocking_failure(row):
    """Return the failure status to reuse, including legacy MemoryError records."""
    status = str(row.get('status', '')).strip().lower()
    # An adaptive search failure at a high SVD dimension does not imply that
    # later trials will need that dimension: their GenTen targets can differ.
    if str(row.get('solver', '')) == 'tensorfox_dgn_min':
        attempted = pd.to_numeric(row.get('svd_n_components', np.nan), errors='coerce')
        if pd.notna(attempted) and attempted > 4:
            return None
    if status == 'timeout':
        return status
    if status not in ('ram_limit', 'memory_error', 'error'):
        return None
    # A failure under a smaller RAM cap must not block trials after raising the cap.
    previous_limit = pd.to_numeric(row.get('ram_limit_gib', np.nan), errors='coerce')
    if (RAM_LIMIT_GIB is not None and pd.notna(previous_limit)
            and previous_limit < RAM_LIMIT_GIB):
        return None
    if status in ('ram_limit', 'memory_error'):
        return status
    error_type = str(row.get('error_type', '')).strip().lower()
    message = str(row.get('error', '')).lower()
    category = str(row.get('failure_category', '')).strip().lower()
    if ('memoryerror' in error_type or category == 'memory_allocation'
            or any(phrase in message for phrase in (
                'unable to allocate', 'cannot allocate memory',
                'out of memory', 'bad_alloc', 'memory allocation failed'))):
        return 'memory_error'
    return None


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
    results_state = ordered_unique_results(results_state)
    write_results_atomic(results_state)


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
               genten_fallback_used=False, primary_error='', primary_error_type='',
               primary_elapsed_s=np.nan, primary_wall_s=np.nan, primary_peak_rss_mib=np.nan,
               timeout_inherited=False, timeout_source_trial=np.nan,
               memory_inherited=False, memory_source_trial=np.nan,
               session_id='', session_log='', session_first_attempt=False, warmup_performed=False,
               splatt_active_dims='', splatt_seed=np.nan, splatt_cli_wall_s=np.nan,
               splatt_native_cpd_s=np.nan, splatt_native_total_s=np.nan)
    return row


def inherited_failure_result(info, solver, source_trial, status):
    """Record an inherited timeout or RAM failure without launching a worker."""
    row = blank_solver_result(info, solver)
    if status == 'timeout':
        row.update(status='timeout', failure_category='timeout_inherited',
                   timeout_inherited=True, timeout_source_trial=int(source_trial),
                   error=(f'Not executed: {solver} already exceeded the {TIMEOUT_S} s timeout '
                          f'for this configuration in trial {int(source_trial)}.'))
    else:
        row.update(status=status, failure_category=status + '_inherited',
                   memory_inherited=True, memory_source_trial=int(source_trial),
                   error=(f'Not executed: {solver} already failed due to memory '
                          f'for this configuration in trial {int(source_trial)}.'))
    return row


# Only one solver/order process is active at any moment.
if globals().get('ACTIVE_SESSION') is not None:
    close_solver_session()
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
                   'tensorfox_dgn_ttcpd': 'tensorfox_dgn',
                   'tensorfox_dgn_out_of_core': 'tensorfox_dgn',
                   'pytensorlab_cpd_mlsvds': 'pytensorlab_cpd'}.get(solver, solver)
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
        row.update(status='error', error=f'Worker exited with return code {process.returncode}')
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


def run_genten_cpals_with_fallback(path, info):
    """Retain the original result unless it errors; then use ONLY fallback metrics."""
    first = run_one_solver(path, info, 'genten_cpals')
    if first['status'] != 'error':
        return first
    print(f"  GenTen CP-ALS: initial error ({first['error']}); invoking fallback.", flush=True)
    second = run_one_solver(path, info, 'genten_cpals', attempt_name='fallback',
                            worker_options=dict(genten_fallback=True, genten_fallback_options=dict(
                                maxiters=100, tol=FIT_TOL, full_gram=True,
                                rank_def_solver=True, rcond=1e-8, penalty=1e-6)))
    second.update(genten_fallback_used=True,
                  primary_error=first['error'], primary_error_type=first['error_type'],
                  primary_elapsed_s=first['elapsed_s'], primary_wall_s=first['wall_s'],
                  primary_peak_rss_mib=first['peak_rss_mib'])
    return second


def run_tensorfox_dgn_min(path, info, target_error):
    """First even MLSVD size meeting the same-case GenTen CP-ALS error.

    Each component size has its own monitored request and resumable search record.
    A generating rank K is an exact multilinear-rank upper bound for these
    synthetic tensors; beyond it, increasing the MLSVD dimension is redundant.
    """
    solver = 'tensorfox_dgn_min'
    row = blank_solver_result(info, solver)
    if target_error is None or not np.isfinite(target_error):
        row.update(status='skipped_target', failure_category='reference_unavailable',
                   error='GenTen CP-ALS has no successful finite relative error for this case.')
        return row

    # K bounds the mode ranks of the constructed tensor. The even ceiling
    # retains the requested progression 4, 6, 8, ... without an infinite loop.
    max_svd = max(4, 2 * math.ceil(info['K'] / 2))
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

    for components in range(4, max_svd + 1, 2):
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
        if result['status'] == 'ok' and np.isfinite(err) and err <= target_error:
            final_status = 'ok'
            break
        if result['status'] in ('timeout', 'ram_limit', 'memory_error', 'missing'):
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
                 adaptive_attempts=len(attempts), adaptive_total_wall_s=total_wall,
                 adaptive_total_elapsed_s=total_solve, adaptive_peak_rss_mib=peak_rss,
                 adaptive_total_warmup_s=sum(float(item['warmup_s']) for item in attempts if pd.notna(item.get('warmup_s'))))
    if final_status == 'target_unmet':
        final.update(failure_category='target_unmet',
                     error=f'No error <= {target_error:.17g} through svd_n_components={max_svd}.')
    elif final_status == 'error':
        final.update(failure_category='adaptive_search_failed',
                     error=f'All {len(attempts)} MLSVD sizes failed; see adaptive checkpoint.')
    return final


# ## 7. Run experiments
# 
# Set `PROFILE = 'smoke'` for integration validation, then use `PROFILE = 'overrank'` for the definitive campaign. Run the script again after changing profile. Do not run two campaigns into the same result directory simultaneously.
# 
# The loop is solver → order → configuration → trial, while the CSV remains in canonical case → trial → solver order. The deterministic generator reconstructs the same data independently of solver order, so old cached datasets are unnecessary. The adaptive MLSVD series searches the same even component sequence as before, using the same-case GenTen CP-ALS error as its target.
# 
# The script runs the configured campaign directly.
# 
# On resume, `RUN_SOLVERS = SOLVERS.copy()` selects all configured solvers. The existing resume policy skips completed tasks and handles previous failures as before. The manifest rejects incompatible campaign settings, including the fit tolerance.
# 


existing = current_results()
completed = (set(task_key(r) for r in existing.loc[existing['status'].eq('ok')].to_dict('records'))
             if RESUME and len(existing) else set())
# A completed finite adaptive sweep is conclusive for that saved tensor/target.
if RESUME and len(existing):
    completed.update(task_key(r) for r in
                     existing.loc[existing['solver'].eq('tensorfox_dgn_min') &
                                  existing['status'].eq('target_unmet')].to_dict('records'))
    # Resource failures beyond svd=4 cannot block other trials, but the failed
    # sweep itself is still terminal unless the RAM cap has increased.
    for row in existing.loc[existing['solver'].eq('tensorfox_dgn_min')].to_dict('records'):
        if row['status'] in ('timeout', 'ram_limit', 'memory_error'):
            if blocking_failure(row) is None:
                previous_cap = pd.to_numeric(row.get('ram_limit_gib'), errors='coerce')
                if (row['status'] == 'timeout' or RAM_LIMIT_GIB is None or
                        pd.isna(previous_cap) or previous_cap >= RAM_LIMIT_GIB):
                    completed.add(task_key(row))

# One timeout or memory failure blocks the same solver/configuration for later trials.
# Rebuild the index from results.csv on resume, preserving the original failure row.
blocked_failures = {}
if RESUME and len(existing):
    for row in existing.to_dict('records'):
        status = blocking_failure(row)
        if status is None:
            continue
        key = failure_key(row)
        source_field = 'timeout_source_trial' if status == 'timeout' else 'memory_source_trial'
        source = row.get(source_field, np.nan)
        source_trial = int(source) if pd.notna(source) else int(row['trial'])
        if key not in blocked_failures or source_trial < blocked_failures[key][0]:
            blocked_failures[key] = (source_trial, status)
        # Preserve genuine failures and inherited records, including their measured data.
        completed.add(task_key(row))

ok_count = int(existing['status'].eq('ok').sum()) if len(existing) else 0
retry_count = (sum(blocking_failure(row) is None and row['status'] != 'ok'
                   for row in existing.to_dict('records')) if len(existing) else 0)
missing_count = len(TASK_ORDER) - len(existing)
print(f'Already ok: {ok_count} | other non-ok rows: {retry_count} | '
      f'not yet recorded: {missing_count} | blocked solver/configurations: {len(blocked_failures)} | '
      f'RAM limit: {RAM_LIMIT_GIB} GiB')


def case_info_without_generation(L, NZ, n, K, R, trial):
    """Use metadata already available in memory/CSV; otherwise known fields."""
    case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R}_t{trial:02d}'
    if case_id in DATASET_INFO:
        return DATASET_INFO[case_id].copy()
    if len(results_state):
        prior = results_state.loc[(results_state['case_id'] == case_id) &
                                  results_state['generated_nnz'].notna()]
        if len(prior):
            keys = ('case_id','family','L','NZ','n','K','R','trial','seed','generated_nnz',
                    'generation_attempts','factor_ranks','all_factor_ranks_gt_R','input_norm')
            return {k: prior.iloc[0][k] for k in keys}
    return dict(case_id=case_id, family=FAMILY, L=L, NZ=NZ, n=n, K=K, R=R,
                trial=trial, seed=stable_seed(FAMILY, L, NZ, n, K, R, trial),
                generated_nnz=np.nan, generation_attempts=np.nan,
                factor_ranks=np.nan,
                all_factor_ranks_gt_R=np.nan,
                input_norm=np.nan)


# Solver -> L -> case -> trial. Keep the original canonical CSV order.
# The GenTen reference must precede the adaptive Tensor Fox series.
if 'tensorfox_dgn_min' in SOLVERS and ('genten_cpals' not in SOLVERS or SOLVERS.index('genten_cpals') > SOLVERS.index('tensorfox_dgn_min')):
    raise ValueError('genten_cpals must precede tensorfox_dgn_min in SOLVERS.')
try:
    for solver in RUN_SOLVERS:
        for L_current in dict.fromkeys(case[0] for case in CASES):
            if ACTIVE_SESSION is not None:
                close_solver_session()
            for case_no, (L, NZ, n, K) in enumerate(CASES, start=1):
                if L != L_current:
                    continue
                if K < R_TARGET:
                    raise ValueError('K must be at least the requested rank R.')
                for trial in range(TRIALS):
                    case_id = f'{FAMILY}_L{L}_NZ{NZ}_n{n}_K{K}_R{R_TARGET}_t{trial:02d}'
                    if (case_id, solver) in completed:
                        continue
                    key = (FAMILY, L, NZ, n, K, R_TARGET, solver)
                    if key in blocked_failures:
                        data_path = None
                        info = case_info_without_generation(L, NZ, n, K, R_TARGET, trial)
                    else:
                        try:
                            data_path, info = prepare_dataset(
                                L, NZ, n, K, R_TARGET, trial,
                                out_of_core=(solver == 'tensorfox_dgn_out_of_core'))
                        except Exception as exc:
                            print(f'[GENERATION FAILED] L={L}, NZ={NZ}, n={n}, K={K}, trial={trial}: {exc}', flush=True)
                            continue
                    if key in blocked_failures:
                        source_trial, status = blocked_failures[key]
                        result = inherited_failure_result(info, solver, source_trial, status)
                    else:
                        if solver == 'genten_cpals':
                            result = run_genten_cpals_with_fallback(data_path, info)
                        elif solver == 'tensorfox_dgn_min':
                            reference = (results_state.loc[
                                (results_state['case_id'] == case_id) &
                                (results_state['solver'] == 'genten_cpals') &
                                (results_state['status'] == 'ok'), 'rel_error']
                                if len(results_state) else pd.Series(dtype=float))
                            target = (pd.to_numeric(reference, errors='coerce').iloc[0]
                                      if len(reference) else None)
                            result = run_tensorfox_dgn_min(data_path, info, target)
                        else:
                            result = run_one_solver(data_path, info, solver)
                        status = blocking_failure(result)
                        if status is not None:
                            # Also normalize legacy-style MemoryError results returned as 'error'.
                            if result['status'] == 'error' and status == 'memory_error':
                                result['status'] = 'memory_error'
                                result['failure_category'] = 'memory_allocation'
                            blocked_failures[key] = (trial, status)
                            result['timeout_source_trial' if status == 'timeout' else 'memory_source_trial'] = trial
                    save_result(result)  # Atomic upsert and canonical row ordering after every outcome.
                    if data_path is not None:
                        if data_path.is_dir():
                            shutil.rmtree(data_path)
                        else:
                            data_path.unlink(missing_ok=True)
                    if solver == 'tensorfox_dgn_min' and result['status'] in ('ok', 'target_unmet'):
                        (CHECKPOINT_DIR / (case_id + '.json')).unlink(missing_ok=True)
                    if result['status'] == 'ok':
                        completed.add((case_id, solver))
                    print(f"[{case_no}/{len(CASES)} t={trial:02d}] {solver:22} "

                          f"{result['status']:10} n={n:6d} L={L} NZ={NZ} K={K} "
                          f"t={result['elapsed_s']:.2g}s err={result['rel_error']:.3g} "
                          f"RSS={result['peak_rss_mib']:.1f} MiB  "
                          f"CPU={result['cpu_solver_avg_cores']:.2f} cores  "
                          f"CPUpeak~{result['cpu_peak_cores_sampled']:.2f} cores"
                          + (' [reused timeout]' if result.get('timeout_inherited') else
                             ' [reused memory failure]' if result.get('memory_inherited') else ''), flush=True)

finally:
    close_solver_session()
    (WORK_DIR / 'dataset.npz').unlink(missing_ok=True)
    shutil.rmtree(WORK_DIR / 'dataset_ooc', ignore_errors=True)
    shutil.rmtree(WORK_DIR / 'native_scratch', ignore_errors=True)
    if CHECKPOINT_DIR.exists() and not any(CHECKPOINT_DIR.iterdir()):
        CHECKPOINT_DIR.rmdir()

results = current_results()
print(f'\nResults saved: {RESULTS_CSV} ({len(results)} rows).')
