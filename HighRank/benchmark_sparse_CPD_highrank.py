#!/usr/bin/env python
# coding: utf-8

# %% [markdown]
# # HighRank sparse CPD benchmark — Linux / WSL 2
#
# Exact-rank fourth-order sparse tensors with high CPD rank and independently
# controlled multilinear rank and mode expansions. Same execution infrastructure
# as Overrank: deterministic inputs, persistent solver/order sessions, warm-up,
# process-tree RSS/timeout monitoring, atomic CSV and manifest, resume.
# No solver receives the generating cores, factors or multilinear rank.
# Run directly without arguments. Only manifest.json and results.csv persist.
# Native solver adapters follow frostt_out-of-core.py. All solvers receive the
# same generated .npy arrays; GenTen uses uint64 memmaps and SPLATT uses text COO
# followed by native CSF construction. Native full-tensor relative errors are used.
# elapsed_s includes per-tensor solver-specific preparation and CPD, as in
# Overrank; native_cpd_s and preparation_s separate the FROSTT timing phases.

# %%
from pathlib import Path
import json, os, platform, sys, hashlib
import math, subprocess, time, traceback, uuid, atexit, tempfile, shutil, resource, signal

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
from math import prod

# %% [markdown]
# ## 2. Experiment configuration
# Each entry is (m, rank_per_block, blocks, q). q is a four-mode expansion.
# All campaign configurations have 15 independent, paired trials across solvers.
# The first trial uses seed 42; other trials share the core seed across expansion
# patterns. The smoke profile is only for integration checks.

# %%
PROFILE = 'highrank'            # 'smoke' or 'highrank'
RUN_DIR = Path('cpd_sparse_results_highrank_native' if PROFILE == 'highrank' else 'cpd_sparse_results_highrank_native_smoke')
FIT_TOL = 4e-4
BASE_SEED = 20261118
SOLVERS = ['tensorfox_dgn_out_of_core', 'tensorfox_dgn_out_of_core_smart',
           'genten_cpals', 'splatt_cpals']
RUN_SOLVERS = SOLVERS.copy()
RUN_BENCHMARK = True
RUN_SINGLE_TESTS = False

RESUME = True
TIMEOUT_S = 10000
RAM_LIMIT_GIB = 48.0
RSS_SAMPLE_S = 0.05
MAX_TENSOR_NONZEROS = 67_108_864

# Six configurations, each with a small and a large version.
# Columns: label, m, rank_per_block, blocks, q_small, q_large.
CONFIGURATIONS = [
    ('A',  8, 64, 4, (4,4,4,4),    (8,8,8,8)),
    ('B',  8, 32, 4, (1,4,8,8),    (1,16,16,16)),
    ('C',  4, 16, 8, (2,4,8,32),   (4,8,16,64)),
    ('D',  8, 64, 2, (1,1,16,32),  (1,1,64,128)),
    ('E', 16, 64, 4, (2,2,2,2),    (4,4,4,4)),
    ('F',  8, 64, 4, (1,1,1,256),  (1,1,1,4096)),
]
if PROFILE == 'smoke':
    CONFIGURATIONS = [
        ('A', 2, 4, 2, (2,2,2,2), (3,3,3,3)),
        ('F', 2, 4, 2, (1,1,1,16), (1,1,1,81)),
    ]
    TRIALS = 2
elif PROFILE == 'highrank':
    TRIALS = 15
else:
    raise ValueError('Invalid PROFILE')

CASES = [(m,r,B,q) for size_index in (0,1)
         for label,m,r,B,*qs in CONFIGURATIONS for q in (qs[size_index],)]
CASE_LABELS = {(m,r,B,q): (label,size)
               for label,m,r,B,qs,ql in CONFIGURATIONS
               for size,q in (('small',qs),('large',ql))}
assert len(CASES) == len(CASE_LABELS)
if PROFILE == 'highrank':
    assert all(B*m**4*prod(q) == (4_194_304 if CASE_LABELS[(m,r,B,q)][1]=='small' else 67_108_864)
               for m,r,B,q in CASES)
print(f'Available logical CPUs / configured threads: {THREADS}', flush=True)
SPLATT_EXEC = shutil.which('splatt')
if 'splatt_cpals' in RUN_SOLVERS and not SPLATT_EXEC:
    raise RuntimeError('SPLATT not found in PATH; see the WSL installation guide.')
if RUN_BENCHMARK:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
if globals().get('SESSIONS'):
    close_solver_session()
if globals().get('_WORK_TMP') is not None:
    _WORK_TMP.cleanup()
_WORK_TMP = tempfile.TemporaryDirectory(prefix='cpd_highrank_')
WORK_DIR = Path(_WORK_TMP.name)
DATASET_INFO = {}
print('Profile:', PROFILE, '| Cases:', len(CASES), '| Trials:', TRIALS,
      '| Solvers:', len(SOLVERS), '| Total tasks:', len(CASES)*TRIALS*len(SOLVERS))

# %% [markdown]
# ## 3. Reproducible sparse tensor generator
# B independent dense generating cores of size m^4, each with r rank-one terms.
# The grouped (12)|(34) matricization has rank r almost surely for m <= r <= m^2.
# Orthonormal lifts with disjoint supports preserve the rank of each block;
# the full grouped matricization is block diagonal up to permutations.
# Thus R=B*r, multilinear rank=(B*m,)*4, NNZ=B*m^4*prod(q), density=1/B^3.
# All slices are nonempty. No full dense tensor is constructed.

# %%
def generate_high_rank_sparse_tensor(folder, m=8, rank_per_block=32, blocks=4, q=4, seed=0, chunk_size=1_000_000, verify=True):
    """
    Generate a sparse fourth-order tensor with prescribed rank,
    low multilinear rank and a controllable number of nonzeros.

    Parameters
    ----------
    m : int
        Multilinear rank of each block.
    rank_per_block : int
        Rank of each block, satisfying m <= rank_per_block <= m**2.
    blocks : int
        Number of independent blocks.
    q : int or tuple of four ints
        Expansion factor for each mode.
    seed : int
        Random seed.
    chunk_size : int
        Maximum number of entries generated at once.
    folder : Path
        Temporary directory for the memory-mapped COO arrays.
    verify : bool
        Numerically verify the ranks of the small generating cores.

    Returns
    -------
    T : list
        Sparse tensor in COO format: [data, idxs, dims].
    info : dict
        Tensor properties.
    """

    if np.isscalar(q):
        q = (int(q),) * 4
    else:
        q = tuple(int(x) for x in q)

    if len(q) != 4 or min(q) < 1:
        raise ValueError("q must contain four positive integers.")

    if m < 1 or blocks < 1 or chunk_size < 1:
        raise ValueError("Invalid generation parameters.")

    if not m <= rank_per_block <= m**2:
        raise ValueError("Require m <= rank_per_block <= m**2.")

    seeds = np.random.SeedSequence(seed).spawn(2)
    core_rng = np.random.default_rng(seeds[0])
    lift_rng = np.random.default_rng(seeds[1])

    L = 4
    block_dims = tuple(m * x for x in q)
    dims = tuple(blocks * x for x in block_dims)

    nnz_per_block = prod(block_dims)
    nnz = blocks * nnz_per_block

    int_type = np.int32 if max(dims) <= np.iinfo(np.int32).max else np.int64

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / 'data.npy'
    idxs_path = folder / 'idxs.npy'
    data_tmp = folder / 'data.part.npy'
    idxs_tmp = folder / 'idxs.part.npy'

    data = np.lib.format.open_memmap(data_tmp, mode='w+', dtype=np.float64, shape=(nnz,))
    idxs = np.lib.format.open_memmap(idxs_tmp, mode='w+', dtype=int_type, shape=(nnz, L))

    # Randomly distribute the active indices among the blocks.
    positions = [lift_rng.permutation(n).reshape(blocks, b) for n, b in zip(dims, block_dims)]

    # Construct orthonormal expansion columns with disjoint supports.
    weights = []

    for b, rep in zip(block_dims, q):
        w = lift_rng.uniform(0.5, 1.5, size=(blocks, m, rep))
        w /= np.linalg.norm(w, axis=2, keepdims=True)
        weights.append(w.reshape(blocks, b))

    norm_sq = 0.0
    # Generate and expand each independent core.
    for g in range(blocks):
        factors = [core_rng.standard_normal((m, rank_per_block)) for _ in range(L)]
        factors = [W / np.linalg.norm(W, axis=0, keepdims=True) for W in factors]
        S = np.einsum("ir,jr,kr,lr->ijkl", *factors, optimize=True)

        if verify:
            cpd_rank = np.linalg.matrix_rank(S.reshape(m*m, m*m))

            if cpd_rank != rank_per_block:
                raise RuntimeError("Unexpected numerical rank.")

            for l in range(L):

                unfolding = np.moveaxis(S, l, 0).reshape(m, -1)

                if np.linalg.matrix_rank(unfolding) != m:
                    raise RuntimeError("Unexpected numerical multilinear rank.")

        offset = g * nnz_per_block

        for start in range(0, nnz_per_block, chunk_size):
            stop = min(start + chunk_size, nnz_per_block)
            linear = np.arange(start, stop, dtype=np.int64)
            coords = [None] * L

            for l in range(L - 1, -1, -1):
                linear, coords[l] = np.divmod(linear, block_dims[l])

            core_coords = tuple(coords[l] // q[l] for l in range(L))

            values = S[core_coords]
            sl = slice(offset + start, offset + stop)

            for l in range(L):
                idxs[sl, l] = positions[l][g, coords[l]]
                values *= weights[l][g, coords[l]]

            if not np.all(np.isfinite(values)) or np.any(values == 0):
                raise FloatingPointError("Nonfinite or zero generated entry.")
            norm_sq += float(values @ values)
            data[sl] = values

    data.flush()
    idxs.flush()
    del data, idxs

    data_tmp.replace(data_path)
    idxs_tmp.replace(idxs_path)

    data = np.load(data_path, mmap_mode='r')
    idxs = np.load(idxs_path, mmap_mode='r')

    ml_rank = (blocks * m,) * L

    info = {
        "input_norm": math.sqrt(norm_sq),
        "order": L,
        "dims": dims,
        "rank": blocks * rank_per_block,
        "ml_rank": ml_rank,
        "nnz": nnz,
        "density": nnz / prod(dims),
        "coo_size_gib": (data.nbytes + idxs.nbytes) / 2**30,
        "core_size_gib": 8 * prod(ml_rank) / 2**30,
    }

    return [data, idxs, dims], info

def stable_seed(*parts):
    key = ':'.join(map(str, (BASE_SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'little')


def case_info(case, trial):
    m, rank_per_block, blocks, q = case
    q = tuple(q)
    R = blocks * rank_per_block
    M = blocks * m
    dims = tuple(M * qi for qi in q)
    nnz = blocks * m**4 * math.prod(q)
    config_id = f'highrank_{m}-{rank_per_block}-{blocks}-{"x".join(map(str,q))}'
    seed = 42 if trial == 0 else stable_seed('highrank', m, rank_per_block, blocks, trial)
    # No q in the core seed: compare exactly the same core across expansion patterns.
    label, size = CASE_LABELS.get(case, ('single_test', 'custom'))
    return dict(case_id=f'{config_id}_t{trial:02d}', config_id=config_id,
                family='highrank', configuration=label, size=size,
                L=4, m=m, rank_per_block=rank_per_block, blocks=blocks,
                q1=q[0], q2=q[1], q3=q[2], q4=q[3], q=json.dumps(q),
                dimensions=json.dumps(dims), n=max(dims),
                n1=dims[0], n2=dims[1], n3=dims[2], n4=dims[3],
                expanded_modes=sum(x > 1 for x in q), aspect_ratio=max(dims)/min(dims),
                R=R, K=R, multilinear_rank=M, density=1/blocks**3,
                generated_nnz=nnz, core_entries=M**4, trial=trial, seed=seed,
                input_norm=np.nan)


def prepare_dataset(case, trial, seed=None):
    info = case_info(case, trial)
    if seed is not None:
        info['seed'] = int(seed)
    if info['generated_nnz'] > MAX_TENSOR_NONZEROS:
        raise MemoryError('Configured generator NNZ limit exceeded.')
    path = WORK_DIR / 'dataset_ooc'
    shutil.rmtree(path, ignore_errors=True)
    try:
        T, generated = generate_high_rank_sparse_tensor(path, *case, seed=info['seed'])
        data, idxs, dims = T
        assert generated['rank'] == info['R'] and generated['nnz'] == info['generated_nnz']
        assert tuple(dims) == tuple(json.loads(info['dimensions']))
        np.save(path / 'dims.npy', np.asarray(dims, np.int64), allow_pickle=False)
        info['input_norm'] = generated['input_norm']
        del T, data, idxs
    except BaseException:
        shutil.rmtree(path, ignore_errors=True)
        raise
    DATASET_INFO[info['case_id']] = info.copy()
    return path, info


# %% [markdown]
# ## 4. Native solver adapters (FROSTT)
# All trials start from the original tensor and use the exact target CPD rank.
# Native errors cover the full tensor, including known zeros. No additional
# full-tensor reconstruction is timed or performed in the campaign.
# Tensor Fox: elapsed_s includes the entire direct tfx.cpd call.
# GenTen/SPLATT: elapsed_s includes solver-specific preparation and native CPD.
# Native CPD and preparation phases are also recorded separately.

# %%
SPLATT_WORKER_SOURCE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <omp.h>
#include <dlfcn.h>
#include <splatt.h>

typedef void (*timer_fn)(void);

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    int threads = omp_get_max_threads();
    omp_set_num_threads(threads);
    double *opts = splatt_default_opts();
    opts[SPLATT_OPTION_NTHREADS] = threads;
    opts[SPLATT_OPTION_NITER] = 50;
    opts[SPLATT_OPTION_REGULARIZE] = 0;
    opts[SPLATT_OPTION_CSF_ALLOC] = SPLATT_CSF_TWOMODE;
    opts[SPLATT_OPTION_TILE] = SPLATT_NOTILE;
    opts[SPLATT_OPTION_VERBOSITY] = SPLATT_VERBOSITY_NONE;

    /* Optional internal timers: the public API is sufficient without them. */
    timer_fn reset = (timer_fn)dlsym(RTLD_DEFAULT, "splatt_init_timers");
    timer_fn more = (timer_fn)dlsym(RTLD_DEFAULT, "splatt_timer_inc_verbose");
    timer_fn report = (timer_fn)dlsym(RTLD_DEFAULT, "splatt_report_times");
    int timers = reset && more && report;
    if (timers) { reset(); more(); more(); }

    splatt_idx_t nmodes = 0;
    splatt_csf *tensor = NULL;
    int rc = splatt_csf_load(argv[1], &nmodes, &tensor, opts);
    if (rc != SPLATT_SUCCESS || tensor == NULL) {
        fprintf(stderr, "SPLATT CSF loading failed: %d\n", rc);
        splatt_free_opts(opts);
        return 2;
    }
    if (timers) report();
    printf("SPLATT_READY %llu %llu", (unsigned long long)nmodes,
           (unsigned long long)tensor[0].nnz);
    for (splatt_idx_t m = 0; m < nmodes; ++m)
        printf(" %llu", (unsigned long long)tensor[0].dims[m]);
    printf("\n");
    fflush(stdout);

    char line[256];
    while (fgets(line, sizeof(line), stdin)) {
        if (line[0] == 'Q') break;
        unsigned long long rank;
        unsigned int seed;
        double tol;
        int verbose;
        if (sscanf(line, "%llu %u %lf %d", &rank, &seed, &tol, &verbose) != 4 ||
            rank == 0 || (unsigned long long)(splatt_idx_t)rank != rank ||
            !isfinite(tol) || tol < 0) {
            puts("SPLATT_ERROR invalid request");
            continue;
        }
        opts[SPLATT_OPTION_TOLERANCE] = tol;
        opts[SPLATT_OPTION_RANDSEED] = seed;
        opts[SPLATT_OPTION_VERBOSITY] = verbose ? SPLATT_VERBOSITY_LOW : SPLATT_VERBOSITY_NONE;
        srand(seed); /* The CLI seeds the C RNG explicitly, too. */
        if (timers) { reset(); if (verbose) { more(); more(); } }
        splatt_kruskal factored = {0};
        if (verbose)
            printf("NFACTORS=%llu MAXITS=50 TOL=%.1e REG=0 SEED=%u THREADS=%u CSF=TWOMODE TILE=NO\n",
                   rank, tol, seed, threads);
        rc = splatt_cpd_als(tensor, (splatt_idx_t)rank, opts, &factored);
        if (rc != SPLATT_SUCCESS) {
            printf("SPLATT_ERROR CPD returned %d\n", rc);
            break;
        }
        double fit = factored.fit;
        splatt_free_kruskal(&factored);
        if (verbose && timers) report();
        printf("SPLATT_RESULT %.17g\n", fit);
        fflush(stdout);
    }
    splatt_free_csf(tensor, opts);
    splatt_free_opts(opts);
    return 0;
}
"""

WORKER_SOURCE = f'FIT_TOL = {FIT_TOL!r}\nSPLATT_WORKER_SOURCE = {SPLATT_WORKER_SOURCE!r}\n' + r'''
import os, sys, json, time, traceback, random, gc, ctypes, shlex
from pathlib import Path
from collections import deque
import numpy as np
import psutil
import subprocess, resource, shutil


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def release_memory():
    gc.collect()
    if sys.platform.startswith('linux'):
        ctypes.CDLL('libc.so.6').malloc_trim(0)


def preload_solver(name):
    if name.startswith('tensorfox'):
        import TensorFox
    elif name == 'genten_cpals':
        import pygenten
    elif name == 'splatt_cpals':
        if shutil.which('splatt') is None:
            raise FileNotFoundError('SPLATT executable not found in PATH.')


def build_splatt_worker(directory):
    splatt_exe = shutil.which('splatt')
    if splatt_exe is None:
        raise FileNotFoundError('SPLATT not found in PATH.')
    prefix = Path(splatt_exe).resolve().parent.parent
    include_dirs = [prefix / 'include', Path('/usr/local/include'), Path('/usr/include')]
    library_dirs = [prefix / 'lib', prefix / 'lib64', prefix / 'lib' / 'x86_64-linux-gnu',
                    Path(splatt_exe).resolve().parent, Path('/usr/local/lib'), Path('/usr/local/lib64')]
    if os.environ.get('SPLATT_INCLUDE_DIR'):
        include_dirs.insert(0, Path(os.environ['SPLATT_INCLUDE_DIR']))
    source = Path(directory) / 'splatt_worker.c'
    executable = Path(directory) / 'splatt_worker'
    source.write_text(SPLATT_WORKER_SOURCE, encoding='utf-8')
    args = shlex.split(os.environ.get('CC', 'cc')) + ['-O2', '-fopenmp', str(source), '-o', str(executable)]
    for path in dict.fromkeys(include_dirs):
        if path.is_dir():
            args += ['-I', str(path)]
    library = os.environ.get('SPLATT_LIBRARY')
    if library:
        library = Path(library).resolve()
        args += [str(library), f'-Wl,-rpath,{library.parent}']
    else:
        for path in dict.fromkeys(library_dirs):
            if path.is_dir():
                args += ['-L', str(path), f'-Wl,-rpath,{path}']
        args += ['-lsplatt']
    args += ['-llapack', '-lblas', '-ldl', '-lm']
    p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError('Could not build the native SPLATT worker. Install the matching '
                           'SPLATT C library and headers, or set SPLATT_INCLUDE_DIR and '
                           'SPLATT_LIBRARY.\n' + p.stdout)
    return executable


def read_splatt_marker(worker, marker):
    tail = deque(maxlen=30)
    while True:
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f'SPLATT worker exited (code {worker.poll()}).\n' + ''.join(tail))
        tail.append(line)
        if line.startswith('SPLATT_ERROR '):
            raise RuntimeError(line.strip())
        if line.startswith(marker + ' '):
            return line.split()[1:]
        print(line, end='', flush=True)


def run_splatt(data, idxs, dims, R, seed, conf):
    # All slices are active by construction. Write the original COO in bounded
    # chunks, using one-based coordinates and full double precision as in FROSTT.
    required = len(data) * (len(dims) + 1) * 8
    if required > psutil.virtual_memory().available:
        raise MemoryError('Insufficient available RAM for SPLATT COO alone.')
    scratch = Path(conf['scratch_dir'])
    # Build the exact FROSTT C-API adapter once per campaign workspace; compilation
    # is not part of the native loading or CPD time.
    build_dir = scratch.parent / 'splatt_build'
    build_dir.mkdir(exist_ok=True)
    executable = build_dir / 'splatt_worker'
    if not executable.exists():
        t = time.perf_counter()
        cpu = time.process_time()+child_cpu_seconds()
        try:
            executable = build_splatt_worker(build_dir)
        except BaseException:
            executable.unlink(missing_ok=True)
            raise
        conf['_solver_metrics']['splatt_build_s'] = time.perf_counter() - t
        conf['_solver_metrics']['splatt_build_cpu_s'] = time.process_time()+child_cpu_seconds()-cpu
    input_file = scratch / 'tensor.tns'
    t = time.perf_counter()
    with input_file.open('w') as f:
        for i in range(0, len(data), 1_000_000):
            j = min(i+1_000_000, len(data))
            block = np.empty((j-i, len(dims)+1), dtype=np.float64)
            for l in range(len(dims)):
                block[:,l] = idxs[i:j,l].astype(np.int64) + 1
            block[:,-1] = data[i:j]
            np.savetxt(f, block, fmt=['%d']*len(dims)+['%.17g'])
    del block
    text_s = time.perf_counter()-t
    conf['_solver_metrics'].update(splatt_text_preparation_s=text_s,
        splatt_input_file_size_gib=input_file.stat().st_size/2**30)
    # The native worker now reads the text COO. Release the input mappings as
    # in FROSTT, so mapped COO pages do not inflate the CSF-loading RSS.
    nnz = len(data)
    for arr in (data,idxs):
        arr._mmap.close()
    release_memory()
    env = dict(os.environ, OMP_DYNAMIC='FALSE')
    worker = None
    try:
        t = time.perf_counter()
        worker = subprocess.Popen([str(executable.resolve()), str(input_file.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace', bufsize=1, env=env)
        fields = read_splatt_marker(worker, 'SPLATT_READY')
        load_s = time.perf_counter()-t
        loaded_L, loaded_nnz, *loaded_dims = map(int, fields)
        if loaded_L != len(dims) or loaded_nnz != nnz or tuple(loaded_dims) != dims:
            raise ValueError(f'Unexpected SPLATT tensor: {loaded_dims}, nnz={loaded_nnz}')
        conf['_solver_metrics'].update(splatt_load_csf_s=load_s,
            splatt_active_dims=json.dumps(loaded_dims), preparation_s=text_s+load_s)
        cli_seed = int(seed) % (2**31-1) + 1
        conf['_solver_metrics']['splatt_seed'] = cli_seed
        t = time.perf_counter()
        worker.stdin.write(f'{R} {cli_seed} {FIT_TOL:.17g} 0\n')
        worker.stdin.flush()
        fields = read_splatt_marker(worker, 'SPLATT_RESULT')
        cpd_s = time.perf_counter()-t
        fit = float(fields[0])
        conf['_solver_metrics'].update(splatt_native_cpd_s=cpd_s, native_cpd_s=cpd_s)
        return 1-fit
    finally:
        if worker is not None:
            try:
                if worker.poll() is None:
                    worker.stdin.write('Q\n')
                    worker.stdin.flush()
                    worker.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                worker.kill()
                worker.wait()
            finally:
                worker.stdin.close()
                worker.stdout.close()


def run_genten(data, idxs, dims, R, seed, conf):
    import pygenten as gt
    # FROSTT uses a separately mapped uint64 index array and the existing data.
    t = time.perf_counter()
    index_path = Path(conf['scratch_dir']) / 'idxs_uint64.npy'
    converted = np.lib.format.open_memmap(index_path, mode='w+', dtype=np.uint64, shape=idxs.shape)
    for start in range(0, len(idxs), 10_000_000):
        stop = min(start+10_000_000, len(idxs))
        converted[start:stop] = idxs[start:stop]
    converted.flush()
    del converted
    idxs._mmap.close()  # Original index mapping is no longer needed.
    indices = np.load(index_path, mmap_mode='r')
    T = gt.Sptensor(dims, indices, data, copy=False)
    preparation_s = time.perf_counter()-t
    conf['_solver_metrics'].update(genten_input_preparation_s=preparation_s,
        preparation_s=preparation_s, genten_values_view=bool(T.is_values_view),
        genten_subscripts_view=bool(T.is_subs_view))
    perm_memory = len(data)*len(dims)*8
    available_memory = psutil.virtual_memory().available
    method = 'perm' if perm_memory < 0.5*available_memory else 'atomic'
    conf['_solver_metrics'].update(genten_initial_method=method, genten_method=method,
        genten_perm_memory_gib=perm_memory/2**30,
        genten_available_memory_gib=available_memory/2**30, genten_fallback_used=False)
    rng = np.random.default_rng(seed)
    t = time.perf_counter()
    try:
        M, M0, perf = gt.cp_als(T, rank=R, **{'--tol': FIT_TOL,
            '--mttkrp-method': method, '--seed': int(rng.integers(1,2**31)), '--printitn': 0})
    except Exception as exc:
        if method != 'perm':
            raise
        conf['_solver_metrics'].update(genten_fallback_used=True, genten_method='atomic',
            genten_primary_error=str(exc), genten_primary_error_type=type(exc).__name__)
        # Same FROSTT fallback; never reuse stale perf after a failed call.
        M, M0, perf = gt.cp_als(T, rank=R, **{'--tol': FIT_TOL,
            '--mttkrp-method': 'atomic', '--seed': int(rng.integers(1,2**31)), '--printitn': 0})
    rel = 1-float(perf.lastEntry().fit)
    cpd_s = time.perf_counter()-t
    conf['_solver_metrics'].update(genten_native_cpd_s=cpd_s, native_cpd_s=cpd_s)
    return rel


def run_solver(name, data, idxs, dims, R, seed, conf):
    conf['_solver_metrics'] = {}
    if name.startswith('tensorfox'):
        import TensorFox as tfx
        if not isinstance(data,np.memmap) or not isinstance(idxs,np.memmap):
            raise TypeError('Out-of-core dGN requires memory-mapped data and indices.')
        class Options:
            method = 'dGN'
            tol_improv = FIT_TOL
            small_cpd_threshold = 0
            out_of_core_tempdir = conf['scratch_dir']
        if name == 'tensorfox_dgn_out_of_core_smart':
            Options.initialization = 'smart'
        T = [data, idxs, np.asarray(dims, np.int64)]
        t = time.perf_counter()
        factors, info = tfx.cpd(T, R, Options)
        elapsed = time.perf_counter()-t
        rel = float(info.rel_error)
        if len(factors)!=len(dims) or any(A.shape!=(n,R) for A,n in zip(factors,dims)):
            raise ValueError('Returned factor dimensions do not match the requested rank.')
        conf['_solver_metrics'].update(tfx_native_cpd_s=elapsed, native_cpd_s=elapsed,
            preparation_s=0.0, tfx_native_rel_error=rel if np.isfinite(rel) else None,
            tfx_num_steps=int(info.num_steps),
            tfx_core_shape=json.dumps([int(A.shape[0]) for A in info.init_factors]))
        return rel
    if name == 'genten_cpals':
        return run_genten(data,idxs,dims,R,seed,conf)
    if name == 'splatt_cpals':
        return run_splatt(data,idxs,dims,R,seed,conf)
    raise ValueError('Unknown solver: '+name)


def run_request(infile, config_file, outfile, state):
    conf = json.loads(config_file.read_text(encoding='utf-8'))
    name = conf['solver']
    output = {'status':'error','solver':name}
    worker_cpu_start = time.process_time()+child_cpu_seconds()
    warmup_s = cpu_warmup_s = import_s = 0.0
    warmup_performed = False
    data = idxs = None
    try:
        t = time.perf_counter()
        data = np.load(infile/'data.npy', mmap_mode='r', allow_pickle=False)
        idxs = np.load(infile/'idxs.npy', mmap_mode='r', allow_pickle=False)
        dims = tuple(int(v) for v in np.load(infile/'dims.npy', allow_pickle=False))
        load_s = time.perf_counter()-t
        seed = int(conf['seed'])
        np.random.seed(seed % 2**32)
        random.seed(seed)
        t = time.perf_counter()
        if not state['imported']:
            preload_solver(name)
            state['imported'] = True
            import_s = time.perf_counter()-t
        # Same-instance, complete untimed warm-up, once per initialization in
        # the shared Tensor Fox process. No compressed tensor is retained.
        if name.startswith('tensorfox') and name not in state['warmed']:
            warmup_performed = True
            t = time.perf_counter()
            cpu = time.process_time()
            try:
                run_solver(name,data,idxs,dims,int(conf['R']),seed,conf)
            finally:
                warmup_s = time.perf_counter()-t
                cpu_warmup_s = time.process_time()-cpu
                conf['_solver_metrics'] = {}
            state['warmed'].add(name)
            release_memory()
        np.random.seed(seed % 2**32)
        random.seed(seed)
        baseline = psutil.Process().memory_info().rss/2**20
        t = time.perf_counter()
        cpu = time.process_time()+child_cpu_seconds()
        rel = float(run_solver(name,data,idxs,dims,int(conf['R']),seed,conf))
        cpu_s = time.process_time()+child_cpu_seconds()-cpu
        elapsed = time.perf_counter()-t
        if not np.isfinite(rel) or rel < -1e-12:
            raise FloatingPointError(f'Invalid relative error: {rel}')
        # Use the native fit/error as FROSTT does; no Python COO metric pass.
        # elapsed_s excludes compilation of the C adapter, which is one-time.
        elapsed -= conf['_solver_metrics'].get('splatt_build_s',0.0)
        cpu_s -= conf['_solver_metrics'].get('splatt_build_cpu_s',0.0)
        output.update(status='ok', elapsed_s=elapsed, rel_error=max(0.0,rel),
            load_s=load_s, metric_s=0.0, cpu_solver_s=cpu_s,
            cpu_solver_avg_cores=cpu_s/elapsed if elapsed>0 else None,
            baseline_rss_mib=baseline)
    except BaseException as exc:
        message = str(exc)
        memory_error = (isinstance(exc,MemoryError) or 'memoryerror' in type(exc).__name__.lower()
            or any(x in message.lower() for x in ('unable to allocate','cannot allocate memory',
                'out of memory','bad_alloc','memory allocation failed')))
        category = ('memory_allocation' if memory_error else
            'missing_dependency' if isinstance(exc,(ImportError,ModuleNotFoundError)) else 'solver_error')
        output.update(status='memory_error' if memory_error else 'error', failure_category=category,
            error_type=type(exc).__name__, error=message, traceback=traceback.format_exc(limit=12))
    finally:
        for arr in (data,idxs):
            if isinstance(arr,np.memmap) and not arr._mmap.closed:
                arr._mmap.close()
    output.update(conf.get('_solver_metrics',{}))
    output.update(warmup_s=warmup_s,cpu_warmup_s=cpu_warmup_s,import_s=import_s,
                  warmup_performed=warmup_performed)
    output['cpu_worker_s'] = time.process_time()+child_cpu_seconds()-worker_cpu_start
    return output


def main():
    solver, order = sys.argv[1], int(sys.argv[2])
    if len(os.sched_getaffinity(0)) != int(os.environ['OMP_NUM_THREADS']):
        raise RuntimeError('Worker CPU affinity differs from configured threads.')
    state = dict(imported=False,warmed=set())
    for line in sys.stdin:
        request = json.loads(line)
        if request is None:
            break
        infile,config_file,outfile = map(Path,request)
        conf = json.loads(config_file.read_text(encoding='utf-8'))
        expected = 'tensorfox' if conf['solver'].startswith('tensorfox') else conf['solver']
        if expected != solver or conf['L'] != order:
            raise ValueError('Request does not match worker session.')
        print(f"\n=== BEGIN {conf['solver']} ===",flush=True)
        output = run_request(infile,config_file,outfile,state)
        release_memory()
        print(f'=== END {outfile.stem}: {output["status"]} ===',flush=True)
        temp = outfile.with_suffix('.tmp')
        temp.write_text(json.dumps(output,allow_nan=False),encoding='utf-8')
        os.replace(temp,outfile)
        if output['status'] != 'ok':
            return 2
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
'''
WORKER_PATH = WORK_DIR / '_benchmark_worker.py'
WORKER_PATH.write_text(WORKER_SOURCE, encoding='utf8')
print('Generated temporary worker:', WORKER_PATH)


# %% [markdown]
# ## 5. Mathematical self-tests (no external solvers required)

# %%
with tempfile.TemporaryDirectory(dir=WORK_DIR, prefix='generator_test_') as tmp:
    T, info = generate_high_rank_sparse_tensor(tmp, 2, 4, 2, (1,2,1,3), seed=42)
    data, idxs, dims = T
    assert len(data) == 2*2**4*6 and np.all(data != 0)
    assert len(np.unique(idxs, axis=0)) == len(data)
    D = np.zeros(dims)
    D[tuple(idxs.T)] = data
    assert np.linalg.matrix_rank(D.reshape(dims[0]*dims[1], dims[2]*dims[3])) == 8
    for l in range(4):
        assert np.linalg.matrix_rank(np.moveaxis(D,l,0).reshape(dims[l],-1)) == 4
        assert len(np.unique(idxs[:,l])) == dims[l]
    compile(WORKER_SOURCE, str(WORKER_PATH), 'exec')
    assert np.isclose(info['input_norm'], np.linalg.norm(D))
    del T, data, idxs
print('PASS: sparse generator, exact ranks, active slices and tensor norm.')

# %% [markdown]
# ## 6. Isolated execution, RAM and CPU tracking, and checkpointing
# Persistent workers, resource monitoring and atomic resume follow Overrank.
# No adaptive solver, fallback max options or privileged compression parameters.

# %%
import importlib.metadata as metadata

def installed_version(pkg):
    if pkg == 'splatt':
        exe = shutil.which('splatt')
        if exe is None: return None
        p = subprocess.run([exe, 'cpd', '--version'], capture_output=True, text=True, check=True)
        return p.stdout.strip() or p.stderr.strip()
    try: return metadata.version(pkg)
    except metadata.PackageNotFoundError: return None

PACKAGE_FOR = {'tensorfox_dgn_out_of_core':'TensorFox', 'tensorfox_dgn_out_of_core_smart':'TensorFox', 'genten_cpals':'pygenten', 'splatt_cpals':'splatt'}
VERSIONS = {p: installed_version(p) for p in sorted(set(PACKAGE_FOR.values()))}
SPLATT_SHA256 = hashlib.sha256(Path(SPLATT_EXEC).read_bytes()).hexdigest() if SPLATT_EXEC else None
VERSIONS.update(numpy=np.__version__, scipy=installed_version('scipy'), psutil=psutil.__version__)
print(pd.Series(VERSIONS, name='Installed version').to_string())
manifest = dict(protocol_revision='linux-highrank-12cases-frostt-native-smart-v2', profile=PROFILE,
                family='highrank', cases=CASES, configurations=CONFIGURATIONS, trials=TRIALS,
                solvers=SOLVERS, base_seed=BASE_SEED, first_trial_seed=42,
                timeout_s=TIMEOUT_S, ram_limit_gib=RAM_LIMIT_GIB, rss_sample_s=RSS_SAMPLE_S,
                thread_policy=f'{THREADS} threads, no explicit OpenMP binding',
                cpu_affinity=sorted(os.sched_getaffinity(0)), splatt_executable_sha256=SPLATT_SHA256,
                inherited_thread_env={k: THREAD_ENV.get(k, os.environ.get(k)) for k in (
                    'OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS',
                    'KOKKOS_NUM_THREADS','NUMBA_NUM_THREADS','OMP_PROC_BIND','OMP_PLACES','OMP_MAX_ACTIVE_LEVELS')},
                generator_max_nnz=MAX_TENSOR_NONZEROS, versions=VERSIONS,
                platform=platform.platform(), python=sys.version,
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                data_policy='native full tensor Frobenius error / zeros known; same original .npy files across solvers; exact target rank',
                memory_policy='per-attempt sampled active process-tree RSS including warm-up; idle Tensor Fox RSS recorded separately',
                execution_policy='case/trial/solver; shared Tensor Fox process, warm-up per initialization; GenTen and native SPLATT isolated per tensor; shared original memmaps; no retained compression',
                cpu_policy='worker process_time plus reaped children CPU for solver/request',
                timing_policy='elapsed_s: CPD and solver-specific input preparation; excludes common generation, imports, warmup and one-time SPLATT build; native_cpd_s and preparation_s recorded separately',
                splatt_worker_sha256=hashlib.sha256(SPLATT_WORKER_SOURCE.encode()).hexdigest(),
                splatt_library_override=os.environ.get('SPLATT_LIBRARY'),
                splatt_include_override=os.environ.get('SPLATT_INCLUDE_DIR'),
                fit_tolerance=FIT_TOL, tensorfox_small_cpd_threshold=0,
                fit_policy='native stopping rules preserved; fit tolerance passed via supported interfaces',
                solver_option_overrides={
                    'genten_cpals': {'tol':FIT_TOL,'input':'uint64 index memmap, copy=False',
                        'mttkrp_method':'perm if nnz*L*8 < 0.5*available RAM; else atomic',
                        'fallback':'atomic on perm exception'},
                    'splatt_cpals': {'threads':THREADS,'tol':FIT_TOL,'interface':'native C API',
                        'maxiters':50,'regularize':0,'csf':'TWOMODE','tile':'NOTILE',
                        'input':'one-based text COO, all slices active'},
                    'tensorfox_dgn_out_of_core': {'method':'dGN','tol_improv':FIT_TOL,'small_cpd_threshold':0,
                        'input':'read-only .npy memmaps','compression':'native defaults; no privileged information'},
                    'tensorfox_dgn_out_of_core_smart': {'method':'dGN','initialization':'smart',
                        'tol_improv':FIT_TOL,'small_cpd_threshold':0,'input':'read-only .npy memmaps',
                        'compression':'native defaults; no privileged information'}})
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


old_memory_limit = RAM_LIMIT_GIB
if RUN_BENCHMARK:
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

# Canonical CSV order: configuration -> trial -> solver.
TASK_ORDER = {}
for case in CASES:
    for trial in range(TRIALS):
        for solver in SOLVERS:
            TASK_ORDER[(case_info(case, trial)['case_id'], solver)] = len(TASK_ORDER)


def task_key(row):
    return (str(row['case_id']), str(row['solver']))


def failure_key(row):
    """Solver and tensor configuration, intentionally excluding the trial."""
    return (str(row['config_id']), str(row['solver']))


def blocking_failure(row):
    """Return the failure status to reuse, including legacy MemoryError records."""
    status = str(row.get('status', '')).strip().lower()
    if row.get('failure_category') == 'generation_error':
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
    if not RESULTS_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(RESULTS_CSV, float_precision='round_trip')


results_state = pd.DataFrame()
if RUN_BENCHMARK:
    # Restore canonical CSV order on resume; preserve original RAM caps.
    results_state = current_results()
    if RESULTS_CSV.exists() and results_state.empty:
        write_results_atomic(results_state)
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


def terminate_tree(proc):
    # Workers have their own process group, including the native SPLATT child.
    # Kill the entire group even if a child was created after the last sample.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def blank_solver_result(info, solver):
    row = dict(info)
    row.update(ram_limit_gib=RAM_LIMIT_GIB, solver=solver, solver_seed=np.nan, status='pending', elapsed_s=np.nan, warmup_s=np.nan,
               rel_error=np.nan, peak_rss_mib=np.nan, baseline_rss_mib=np.nan,
               incremental_peak_rss_mib=np.nan, wall_s=np.nan,
               cpu_solver_s=np.nan, cpu_solver_avg_cores=np.nan, cpu_warmup_s=np.nan,
               cpu_worker_s=np.nan, cpu_worker_avg_cores=np.nan,
               load_s=np.nan, import_s=np.nan, metric_s=np.nan,
               error='', error_type='', failure_category='', traceback='',
               timeout_inherited=False, timeout_source_trial=np.nan,
               memory_inherited=False, memory_source_trial=np.nan,
               session_id='', session_log='', session_first_attempt=False, warmup_performed=False,
               splatt_active_dims='', splatt_seed=np.nan, splatt_build_s=np.nan, splatt_build_cpu_s=np.nan,
               splatt_native_cpd_s=np.nan, splatt_load_csf_s=np.nan, splatt_text_preparation_s=np.nan,
               splatt_input_file_size_gib=np.nan, preparation_s=np.nan, native_cpd_s=np.nan, idle_rss_mib=np.nan,
               tfx_native_cpd_s=np.nan, tfx_native_rel_error=np.nan, tfx_num_steps=np.nan,
               tfx_core_shape='', genten_input_preparation_s=np.nan, genten_native_cpd_s=np.nan,
               genten_initial_method='', genten_method='', genten_fallback_used=False,
               genten_primary_error='', genten_primary_error_type='', genten_values_view=None,
               genten_subscripts_view=None, genten_perm_memory_gib=np.nan, genten_available_memory_gib=np.nan)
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


# Only Tensor Fox stays resident between trials, sharing compiled code between
# default and smart initialization. Other solvers run serially in fresh workers.
# No native CPD requests execute concurrently.
SESSIONS = {}


def close_solver_session(key=None):
    if key is None:
        for k in list(SESSIONS):
            close_solver_session(k)
        return
    session = SESSIONS.pop(key, None)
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


def get_solver_session(solver,L):
    group = 'tensorfox' if solver.startswith('tensorfox') else solver
    key = (group,int(L))
    session = SESSIONS.get(key)
    if session is not None:
        if session['process'].poll() is None:
            return session, False
        close_solver_session(key)
    session_id = f'{solver}_L{L}_{uuid.uuid4().hex[:12]}'
    log_path = WORK_DIR / (session_id + '.session.log')
    env = dict(os.environ)
    env.update(THREAD_ENV)
    env['PYTHONHASHSEED'] = str(BASE_SEED % (2**32))
    log = open(log_path, 'w', encoding='utf8')
    process = None
    try:
        process = subprocess.Popen([sys.executable, '-u', str(WORKER_PATH.resolve()), group, str(L)],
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
    session = dict(key=key, id=session_id, process=process, monitor=monitor,
                          log=log, log_path=log_path)
    print(f'  Session {session_id}', flush=True)
    SESSIONS[key] = session
    return session, True


def run_one_solver(path, info, solver, *, attempt_name=None, worker_options=None):
    row = blank_solver_result(info, solver)
    # Any non-ok task is a fresh attempt: remove all artifacts of its old run.
    # This deliberately never runs for tasks already marked ok.
    stem = info['case_id'] + '__' + solver + (('__' + attempt_name) if attempt_name else '')
    output_file = WORK_DIR/'request_result.json'
    config_file = WORK_DIR/'request_config.json'
    worker_options = {} if worker_options is None else dict(worker_options)
    for obsolete in (output_file, config_file):
        obsolete.unlink(missing_ok=True)
    if VERSIONS[PACKAGE_FOR[solver]] is None:
        row.update(status='missing', failure_category='missing_dependency', error=f"Package not installed: {PACKAGE_FOR[solver]}")
        return row

    seed_solver = 'tensorfox_dgn' if solver.startswith('tensorfox') else solver
    scratch = WORK_DIR / 'native_scratch'
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir()
    conf = dict(solver=solver, L=int(info['L']), R=info['R'],
                seed=stable_seed(info['case_id'], info['seed'], seed_solver), scratch_dir=str(scratch))
    conf.update(worker_options)
    row['solver_seed'] = conf['seed']
    config_file.write_text(json.dumps(conf), encoding='utf8')
    started = time.perf_counter()
    max_rss = 0
    end_reason = None
    process = None
    monitor = None
    session = None
    try:
        session, first = get_solver_session(solver, info['L'])
        process, monitor = session['process'], session['monitor']
        row.update(session_id=session['id'], session_first_attempt=first)
        # Only keep diagnostics for the current request, not a session history.
        session['log'].truncate(0)
        session['log'].seek(0)
        # Baseline includes the live session, before sending this task.
        max_rss = rss_tree_bytes(monitor)
        row['idle_rss_mib'] = sum(rss_tree_bytes(x['monitor']) for x in SESSIONS.values() if x is not session)/2**20
        request = [str(path.resolve()), str(config_file.resolve()), str(output_file.resolve())]
        process.stdin.write(json.dumps(request) + '\n')
        process.stdin.flush()
        while True:
            now = time.perf_counter()
            rss = rss_tree_bytes(monitor)
            max_rss = max(max_rss, rss)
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
    row.update(peak_rss_mib=max_rss/2**20, wall_s=time.perf_counter()-started)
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
            for field in ('splatt_active_dims','splatt_seed','splatt_build_s','splatt_build_cpu_s','splatt_input_file_size_gib',
                          'splatt_native_cpd_s','splatt_load_csf_s','splatt_text_preparation_s',
                          'preparation_s','native_cpd_s','tfx_native_cpd_s','tfx_native_rel_error',
                          'tfx_num_steps','tfx_core_shape','genten_input_preparation_s','genten_native_cpd_s',
                          'genten_initial_method','genten_method','genten_fallback_used','genten_primary_error',
                          'genten_primary_error_type','genten_values_view','genten_subscripts_view',
                          'genten_perm_memory_gib','genten_available_memory_gib'):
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
        if session is not None:
            try:
                with session['log_path'].open('rb') as f:
                    f.seek(max(0, f.seek(0, os.SEEK_END)-4000))
                    tail = f.read().decode('utf8', errors='replace').strip()
                if tail:
                    row['traceback'] = (row['traceback']+'\n'+tail).strip()
            except OSError:
                pass
    if session is not None and (row['status'] != 'ok' or not solver.startswith('tensorfox')):
        close_solver_session(session['key'])
    for artifact in (output_file, config_file):
        artifact.unlink(missing_ok=True)
    shutil.rmtree(scratch, ignore_errors=True)
    return row


# %% [markdown]
# ## 7. Run experiments
# Configuration -> trial -> solver. Generate one tensor and reuse its .npy files.
# Each Tensor Fox initialization warms up once in the shared persistent session.
# Each measured trial recomputes the compression; no core is reused.
# Inherited resource failures are explicitly flagged, not measured trials.

# %%
def run_experiments():
    existing = current_results()
    completed = (set(task_key(r) for r in existing.loc[existing['status'].eq('ok')].to_dict('records'))
                 if RESUME and len(existing) else set())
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
            completed.add(task_key(row))
    print(f'Already ok: {sum(existing.status.eq("ok")) if len(existing) else 0} | '
          f'blocked solver/configurations: {len(blocked_failures)}', flush=True)
    try:
        for case_no, case in enumerate(CASES,start=1):
            for trial in range(TRIALS):
                info = case_info(case,trial)
                case_id = info['case_id']
                pending = [solver for solver in RUN_SOLVERS if (case_id,solver) not in completed]
                if not pending:
                    continue
                data_path = None
                generation_error = None
                if any(failure_key(dict(info,solver=solver)) not in blocked_failures for solver in pending):
                    try:
                        data_path,info = prepare_dataset(case,trial)
                    except Exception as exc:
                        generation_error = dict(status='error',failure_category='generation_error',
                            error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(limit=8))
                try:
                    for solver in pending:
                        key = failure_key(dict(info,solver=solver))
                        if key in blocked_failures:
                            source_trial,status = blocked_failures[key]
                            result = inherited_failure_result(info,solver,source_trial,status)
                        elif generation_error is not None:
                            result = blank_solver_result(info,solver)
                            result.update(generation_error)
                        else:
                            result = run_one_solver(data_path,info,solver)
                            status = blocking_failure(result)
                            if status is not None:
                                if result['status']=='error' and status=='memory_error':
                                    result['status']='memory_error'
                                    result['failure_category']='memory_allocation'
                                blocked_failures[key]=(trial,status)
                                result['timeout_source_trial' if status=='timeout' else 'memory_source_trial']=trial
                        save_result(result)
                        if result['status']=='ok':
                            completed.add((case_id,solver))
                        print(f"[{case_no}/{len(CASES)} t={trial:02d}] {solver:35} {result['status']:10} "
                              f"{info['configuration']}/{info['size']} q={info['q']} R={info['R']} NNZ={info['generated_nnz']} "
                              f"t={result['elapsed_s']:.3g}s err={result['rel_error']:.3g} "
                              f"RSS={result['peak_rss_mib']:.1f} MiB CPU={result['cpu_solver_avg_cores']:.2f} cores"
                              + (' [reused timeout]' if result.get('timeout_inherited') else
                                 ' [reused memory failure]' if result.get('memory_inherited') else ''),flush=True)
                finally:
                    if data_path is not None:
                        shutil.rmtree(data_path,ignore_errors=True)
    finally:
        close_solver_session()
        shutil.rmtree(WORK_DIR / 'dataset_ooc', ignore_errors=True)
        shutil.rmtree(WORK_DIR / 'native_scratch', ignore_errors=True)
    results = current_results()
    print(f'\nResults saved: {RESULTS_CSV} ({len(results)} rows).')
    return results


if RUN_BENCHMARK:
    results = run_experiments()

# %% [markdown]
# ## 8. Optional individual tests
# Set RUN_BENCHMARK=False and RUN_SINGLE_TESTS=True to run these cells without
# launching the full campaign. Individual tests do not modify results.csv.
# The defaults are small; change the parameters to test a larger tensor.

# %%
# Initial variables for the individual tests.
m = 4               # Multilinear rank per block in each mode.
rank_per_block = 16 # CPD rank of each block (m <= rank_per_block <= m**2).
blocks = 2          # Number of independent blocks with disjoint supports.
q = (1,1,1,16)      # Expansion factor per mode, controlling dimensions and NNZ.
seed = 42           # Tensor seed for the individual tests.

# %%
if RUN_SINGLE_TESTS:
    single_case = (m, rank_per_block, blocks, tuple(q) if not np.isscalar(q) else (int(q),)*4)
    single_path, single_info = prepare_dataset(single_case, 0, seed=seed)
    print(single_info)

# %%
if RUN_SINGLE_TESTS:
    close_solver_session()
    result_tfx = run_one_solver(single_path, single_info, 'tensorfox_dgn_out_of_core')
    print(pd.Series(result_tfx).to_string())

# %%
if RUN_SINGLE_TESTS:
    result_tfx_smart = run_one_solver(single_path, single_info, 'tensorfox_dgn_out_of_core_smart')
    print(pd.Series(result_tfx_smart).to_string())

# %%
if RUN_SINGLE_TESTS:
    result_genten = run_one_solver(single_path, single_info, 'genten_cpals')
    print(pd.Series(result_genten).to_string())

# %%
if RUN_SINGLE_TESTS:
    result_splatt = run_one_solver(single_path, single_info, 'splatt_cpals')
    print(pd.Series(result_splatt).to_string())

# %%
if RUN_SINGLE_TESTS:
    close_solver_session()
    shutil.rmtree(single_path, ignore_errors=True)
