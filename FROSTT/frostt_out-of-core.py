#!/usr/bin/env python
# coding: utf-8

# # 1. Introduction
# 
# This notebook works with sparse tensors from [FROSTT](http://frostt.io/), using out-of-core methods. The objective is to obtain the CPD of the tensor, save intermediate results, and monitor computation time.

import os
import re
import gc
import sys
import gzip
import json
import time
import ctypes
import psutil
import shutil
import subprocess
import numpy as np
import pandas as pd
from math import sqrt
from pathlib import Path
import matplotlib.pyplot as plt
from unittest.mock import patch
from contextlib import ExitStack
from collections import defaultdict
from urllib.request import urlretrieve


import pygenten as gt
import TensorFox as tfx


dct = {}

dct["amazon-reviews"] = [1741809018, 3, (4821207, 1774269, 1805187)]
dct["1998darpa"] =      [28436033, 3, (22476, 22476, 23776223)]
dct["matmul_2-2-2"] =   [8, 3, (4, 4, 4)]
dct["matmul_3-3-3"] =   [27, 3, (9, 9, 9)]
dct["matmul_4-3-2"] =   [24, 3, (8, 6, 12)]
dct["matmul_4-4-3"] =   [48, 3, (12, 12, 16)]
dct["matmul_4-4-4"] =   [64, 3, (16, 16, 16)]
dct["matmul_5-5-5"] =   [125, 3, (25, 25, 25)]
dct["matmul_6-3-3"] =   [54, 3, (18, 9, 18)]
dct["nell-1"] =         [143599552, 3, (2902330, 2143368, 25495389)]
dct["nell-2"] =         [76879419, 3, (12092, 9184, 28818)]
dct["patents"] =        [3596640708, 3, (46, 239172, 239172)]
dct["reddit-2015"] =    [4687474081, 3, (8211298, 176962, 8116559)]

dct["delicious-4d"] = [140126181, 4, (532924, 17262471, 2480308, 1443)]
dct["enron"] =        [54202099, 4, (6066, 5699, 244268, 1176)]
dct["flickr-4d"] =    [112890310, 4, (319686, 28153045, 1607191, 731)]
dct["nips"] =         [3101609, 4, (2482, 2862, 14036, 17)]
dct["uber"] =         [3309490, 4, (183, 24, 1140, 1717)]

dct["lbnl-network"] =     [1698825, 5, (1605, 4198, 1631, 4209, 868131)]
dct["vast-2015-mc1-5d"] = [26021945, 5, (165427, 11374, 2, 100, 89)]


def download_tensor(name):
    base = "https://s3.us-east-2.amazonaws.com/frostt/frostt_data"
    folders = {
        "amazon-reviews": "amazon",
        "chicago-crime-comm": "chicago-crime/comm",
        "chicago-crime-geo": "chicago-crime/geo",
        "lbnl-network": "lbnl-network",
        "reddit-2015": "reddit-2015",
        "uber": "uber-pickups",
        "vast-2015-mc1-3d": "vast-2015-mc1",
        "vast-2015-mc1-5d": "vast-2015-mc1",
    }
    alternative_folders = {
        "1998darpa": "1998DARPA",
        "fb-m": "FB-M",
        "lanl2": "LANL2",
    }
    if name in alternative_folders:
        base = "https://frostt-tensors.s3.us-east-2.amazonaws.com"
        folder = alternative_folders[name]
    elif name.startswith("matmul_"):
        folder = "matrix-multiplication"
    else:
        folder = folders.get(name, name.split("-")[0])

    filename = name + ".tns.gz"
    url = f"{base}/{folder}/{filename}"
    urlretrieve(url, filename)

    return


class Tee:
    def __init__(self, stdout, file):
        self.stdout = stdout
        self.file = file

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()
        return len(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stdout, name)


# Initial variables.
name = sys.argv[1] # 'nell-2' 
suffix = sys.argv[2] # 'linux'
R = int(sys.argv[3]) # 50
svd_n_components = int(sys.argv[4]) # 100
download = int(sys.argv[5]) # 0 (no) 1 (yes)
execute_tensorfox = int(sys.argv[6]) # 0 (no) 1 (yes)
execute_genten = int(sys.argv[7]) # 0 (no) 1 (yes)
execute_splatt = int(sys.argv[8]) # 0 (no) 1 (yes)
ranks = [25, 50, 75, 100, 125, 250]
trials = 3
fit_tol = 4e-4
tfx_small_cpd_threshold = 0
threads = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()


# # 2. Choose tensor

# Set tensor variables.
folder = f'{name}_npy'
nnz = dct[name][0]
L = dct[name][1]
dims = dct[name][2]


# # 3. Creating files
if download == 1:
    # Direct download.
    download_tensor(name)

    # Convert the full sparse tensor from a compressed text file to NumPy arrays.
    tfx.sample_sparse_tensor(
        source_file=f"{name}.tns.gz", 
        output_file=f"{folder}/{name}.tns", 
        n_lines=nnz, 
        total_lines=nnz, 
        filter_comments=False, 
        threads=threads, 
        numpy_chunk_size=1_000_000, 
        one_based=True,
        int_type=np.int32,
        save_text=False)
        
# Redirect all prints to this file.
    log_file = open(f'summary/output_{name}_{svd_n_components}_{suffix}.txt', 'w', encoding='utf-8', buffering=1)
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)
    print(f'name = {name}\nNNZ = {nnz}\nOrder = {L}\nDimensions = {dims}\nThreads = {threads}\n\n')

# Tensor Fox.
if execute_tensorfox == 1:
    # # 4. MLSVD
    data = np.load(f'{folder}/{name}_data.npy', mmap_mode='r')
    idxs = np.load(f'{folder}/{name}_idxs.npy', mmap_mode='r')
    T = [data, idxs, dims]


    norm_start = time.time()
    Tsize = tfx.sparse_norm_out_of_core(data, idxs, dims)
    norm_time = time.time() - norm_start
    print('\n\n=================================\nComputing CPD with TENSOR FOX\n')
    print(f'norm(T) = {Tsize}\n\n')


    # Comnpute MLSVD.
    class options:    
        display = 3
        profile = True
        svd_n_components = svd_n_components

    start = time.time()
    S, U, sigmas, error = tfx.mlsvd(T, Tsize, 0, options)
    end = time.time()
    print(f'Total time to compute MLSVD: {end - start:.3f} seconds\n\n')

    # Save the core arrays and reset the kernel to free memmory (optional).
    # np.save(f'{folder}/{name}_S_{svd_n_components}.npy', S)

    # for l, sigma in enumerate(sigmas):
    #     np.save(f'{folder}/{name}_sigmas_{l}_{svd_n_components}.npy', sigma)

    # for l, u in enumerate(U):
    #    np.save(f'{folder}/{name}_U{l}_{svd_n_components}.npy', u)


    print('Core tensor shape =', S.shape)
    print('Compressior error =', error)
    print('Unfoldings singular values =', sigmas, '\n\n')
    preparation = pd.DataFrame([{
        'tensor': name,
        'order': L,
        'nnz': nnz,
        'dimensions': json.dumps(list(dims)),
        'threads': threads,
        'svd_n_components': svd_n_components,
        'tensor_norm': Tsize,
        'norm_time': norm_time,
        'mlsvd_time': end - start,
        'time': norm_time + (end - start),
        'core_shape': json.dumps(list(S.shape)),
        'core_size_gib': S.nbytes / 2**30,
        'compression_error': error,
        # Preserve all returned singular values by mode; NaN denotes an unavailable value.
        'singular_values': json.dumps([
            [None if np.isnan(v) else float(v) for v in sigma] for sigma in sigmas
        ]),
    }])
    preparation.to_csv(f'summary/preparation_tfx_{name}_{svd_n_components}_{suffix}.csv', index=False)

    # # 5. CPD
    results = pd.DataFrame(columns=['rank', 'trial', 'relative_error', 'time'])

    class options:
        tol_mlsvd = -1
        tol_improv = fit_tol
        small_cpd_threshold = tfx_small_cpd_threshold
        display = 0

    for r in ranks:
        for t in range(trials):
            start = time.time()

            factors_tmp, output_tmp = tfx.cpd(S, r, options)
            final_error_tmp = np.sqrt(error**2 + (1 - error**2) * output_tmp.rel_error**2)

            end = time.time()

            results.loc[len(results)] = [r, t+1, final_error_tmp, end - start]
            results.to_csv(f'summary/output_tfx_{name}_{svd_n_components}_{suffix}.csv', index=False)
            print(f'Rank-{r} | Trial {t+1}/{trials} | Relative error = {final_error_tmp} | Time = {end - start:.3f} seconds')


    # Release Tensor Fox intermediate variables.
    for var in ['S', 'U', 'factors', 'factors_tmp', 'output', 'output_tmp']:
        globals().pop(var, None)

    gc.collect()

    # Return unused heap memory to the operating system (Linux/WSL).
    if sys.platform.startswith('linux'):
        ctypes.CDLL('libc.so.6').malloc_trim(0)

    print(f'Available RAM = {psutil.virtual_memory().available / 2**30:.3f} GiB')
    time.sleep(120)


# # 6. GenTen
if execute_genten == 1:
    process = psutil.Process(os.getpid())

    def ram():
        return process.memory_info().rss / 2**30


    # Convert int32 to int64 (necessary for GenTen).
    idxs = np.load(f'{folder}/{name}_idxs.npy', mmap_mode="r")
    idxs_uint64 = np.lib.format.open_memmap(f'{folder}/{name}_idxs_uint64.npy', mode="w+", dtype=np.uint64, shape=idxs.shape)
    chunk_size = 10000000

    for start in range(0, len(idxs), chunk_size):
        stop = min(start + chunk_size, len(idxs))
        idxs_uint64[start:stop] = idxs[start:stop]

    idxs_uint64.flush()
    del idxs, idxs_uint64


    # Load sparse tensor.
    data = np.load(f'{folder}/{name}_data.npy', mmap_mode="r")
    idxs = np.load(f'{folder}/{name}_idxs_uint64.npy', mmap_mode="r")
    T = gt.Sptensor(dims, idxs, data, copy=False)

    print('\n\n\n\n=================================\nComputing CPD with ALS-GENTEN\n')
    print(f"Dimensions = {T.shape}")
    print(f"nnz = {T.nnz}")
    print(f"Rank = {R}")
    print(f"Sparse arrays size = {(data.nbytes + idxs.nbytes) / 2**30:.3f} GiB")
    print(f"Values view = {T.is_values_view}")
    print(f"Subscripts view = {T.is_subs_view}")
    print("=" * 95)


    # ## 6.2 Compute many CPDs

    results = pd.DataFrame(columns=['rank', 'trial', 'relative_error', 'time'])

    for r in ranks:
        for t in range(trials):
            start = time.time()

            perm_memory = len(data) * len(dims) * 8
            available_memory = psutil.virtual_memory().available
            method = "perm" if perm_memory < 0.5 * available_memory else "atomic"

            try:
                M, M0, perf = gt.cp_als(T, rank=r, **{"--tol": fit_tol, "--mttkrp-method": method, "--seed": int(np.random.default_rng().integers(1, 2**31)), "--printitn": 0})
            except:
                if method == "perm":
                    M, M0, perf = gt.cp_als(T, rank=r, **{"--tol": fit_tol, "--mttkrp-method": "atomic", "--seed": int(np.random.default_rng().integers(1, 2**31)), "--printitn": 0})
                else:
                    print("SKIPPED")

            entry = perf.lastEntry()
            relative_error_tmp = 1 - entry.fit

            end = time.time()

            results.loc[len(results)] = [r, t+1, relative_error_tmp, end - start]
            results.to_csv(f'summary/output_genten_{name}_{suffix}.csv', index=False)
            print(f'Rank-{r} | Trial {t+1}/{trials} | Relative error = {relative_error_tmp} | Time = {end - start:.3f} seconds | Method = {method}')

    # Release GenTen intermediate variables.
    for var in ['M', 'M0', 'perf', 'T', 'data', 'idxs']:
        globals().pop(var, None)

    gc.collect()

    # Return unused heap memory to the operating system (Linux/WSL).
    if sys.platform.startswith('linux'):
        ctypes.CDLL('libc.so.6').malloc_trim(0)

    print(f'Available RAM = {psutil.virtual_memory().available / 2**30:.3f} GiB')
    time.sleep(120)


# # 7. SPLATT
if execute_splatt == 1:
    # ## 7.1. Prepare the sparse tensor
    # 
    # Prepare the text file only if needed, using bounded memory and removing empty slices as before. A persistent worker linked against SPLATT's native C API loads the tensor and builds its CSF representation once. All independent CPDs reuse this read-only representation. Input preparation and native loading/CSF construction are timed separately from the CPD trials.

    print('\n\n=================================\nComputing CPD with SPLATT\n')
    print(f'Dimensions = {dims}')
    print(f'nnz = {nnz}')
    print(f'Rank = {R}\n\n')

     # Minimum COO memory requirement; CSF and sorting require additional RAM.
    required = nnz * (L + 1) * 8
    available = psutil.virtual_memory().available
    if required > available:
        raise MemoryError(f'SPLATT requires at least {required / 2**30:.3f} GiB '
                          f'for COO alone; available: {available / 2**30:.3f} GiB.')

    splatt_exe = shutil.which('splatt')
    splatt_input = Path(f'{folder}/{name}_splatt.tns').resolve()

    if splatt_exe is None:
        raise FileNotFoundError('SPLATT not found in PATH.')


    def prepare_splatt():
        if splatt_input.exists():
            return

        data = np.load(f'{folder}/{name}_data.npy', mmap_mode='r').reshape(-1)
        idxs = np.load(f'{folder}/{name}_idxs.npy', mmap_mode='r')
        chunk_size = 1_000_000
        active = [np.zeros(n, dtype=bool) for n in dims]

        # Identify empty slices without loading all indices into RAM.
        for i in range(0, len(data), chunk_size):
            j = min(i + chunk_size, len(data))
            for l in range(L):
                active[l][idxs[i:j, l]] = True

        print('Active dimensions =', tuple(np.count_nonzero(a) for a in active))

        tmp = splatt_input.with_suffix('.tns.part')

        try:
            if all(a.all() for a in active):
                # Direct decompression of the original FROSTT file.
                with gzip.open(f'{name}.tns.gz', 'rb') as src, tmp.open('wb') as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024**2)
            else:
                # Compact empty slices using bounded memory.
                maps = [np.cumsum(a, dtype=np.int64) for a in active]

                with tmp.open('w') as f:
                    for i in range(0, len(data), chunk_size):
                        j = min(i + chunk_size, len(data))
                        block = np.empty((j-i, L+1), dtype=np.float64)

                        for l in range(L):
                            block[:, l] = maps[l][idxs[i:j, l]]

                        block[:, L] = data[i:j]
                        np.savetxt(f, block, fmt=['%d']*L + ['%.17g'])

            tmp.replace(splatt_input)

        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


    splatt_input_reused = splatt_input.exists()
    start = time.time()
    prepare_splatt()
    splatt_file_preparation_time = time.time() - start

    print(f'SPLATT input = {splatt_input}')
    print(f'File size = {splatt_input.stat().st_size / 2**30:.3f} GiB')
    print(f'Text file preparation time = {splatt_file_preparation_time:.3f} seconds')


    # Use SPLATT's native API in one persistent process (Linux/WSL).
    import atexit
    import shlex
    import tempfile
    from collections import deque

    # Optional overrides for a nonstandard SPLATT installation:
    # os.environ['SPLATT_INCLUDE_DIR'] = '/path/to/include'
    # os.environ['SPLATT_LIBRARY'] = '/path/to/libsplatt.so'

    splatt_worker_source = r"""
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


    def close_splatt():
        worker = globals().pop('splatt_worker', None)
        if worker is not None:
            if worker.poll() is None:
                try:
                    worker.stdin.write('Q\n')
                    worker.stdin.flush()
                    worker.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    worker.kill()
                    worker.wait()
            worker.stdin.close()
            worker.stdout.close()
        tmp = globals().pop('splatt_worker_dir', None)
        if tmp is not None:
            tmp.cleanup()


    def build_splatt_worker(directory):
        prefix = Path(splatt_exe).resolve().parent.parent
        include_dirs = [prefix / 'include', Path('/usr/local/include'), Path('/usr/include')]
        library_dirs = [prefix / 'lib', prefix / 'lib64', prefix / 'lib' / 'x86_64-linux-gnu',
                        Path(splatt_exe).resolve().parent, Path('/usr/local/lib'), Path('/usr/local/lib64')]
        if os.environ.get('SPLATT_INCLUDE_DIR'):
            include_dirs.insert(0, Path(os.environ['SPLATT_INCLUDE_DIR']))
        source = Path(directory) / 'splatt_worker.c'
        executable = Path(directory) / 'splatt_worker'
        source.write_text(splatt_worker_source, encoding='utf-8')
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


    def read_splatt_marker(marker, verbose=False):
        tail = deque(maxlen=30)
        lines = []
        while True:
            line = splatt_worker.stdout.readline()
            if not line:
                raise RuntimeError(f'SPLATT worker exited (code {splatt_worker.poll()}).\n' + ''.join(tail))
            tail.append(line)
            if line.startswith('SPLATT_ERROR '):
                raise RuntimeError(line.strip())
            if line.startswith(marker + ' '):
                return line.split()[1:], lines
            if verbose:
                print(line, end='', flush=True)
            elif marker == 'SPLATT_READY':
                lines.append(line)


    def load_splatt():
        global splatt_worker, splatt_worker_dir, splatt_load_time, splatt_load_details
        close_splatt()
        splatt_worker_dir = tempfile.TemporaryDirectory(prefix='splatt_worker_')

        try:
            executable = build_splatt_worker(splatt_worker_dir.name)
            env = dict(os.environ, OMP_NUM_THREADS=f'{threads}', OMP_DYNAMIC='FALSE')
            start = time.time()
            splatt_worker = subprocess.Popen([str(executable), str(splatt_input)],
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True,
                                             errors='replace', bufsize=1, env=env)
            fields, splatt_load_details = read_splatt_marker('SPLATT_READY')
            splatt_load_time = time.time() - start
            loaded_L, loaded_nnz, *loaded_dims = map(int, fields)
            if (loaded_L != L or loaded_nnz != nnz or len(loaded_dims) != L or
                    any(a <= 0 or a > b for a, b in zip(loaded_dims, dims))):
                raise ValueError(f'Unexpected SPLATT tensor: {loaded_dims}, nnz={loaded_nnz}')
        except BaseException:
            close_splatt()
            raise

        print(f'SPLATT CSF dimensions = {tuple(loaded_dims)}')
        print(f'SPLATT load and CSF construction time = {splatt_load_time:.3f} seconds')
        print(f'SPLATT total one-time preparation = {splatt_file_preparation_time + splatt_load_time:.3f} seconds')
        return tuple(loaded_dims)


    def splatt_cpd(R, verbose=False):
        if globals().get('splatt_worker') is None or splatt_worker.poll() is not None:
            raise RuntimeError('SPLATT worker is not running. Execute the preparation cell again.')
        seed = int(np.random.default_rng().integers(1, 2**31))
        try:
            splatt_worker.stdin.write(f'{int(R)} {seed} {float(fit_tol):.17g} {int(verbose)}\n')
            splatt_worker.stdin.flush()
            fields, _ = read_splatt_marker('SPLATT_RESULT', verbose=verbose)
            fit = float(fields[0])
            if not np.isfinite(fit):
                raise FloatingPointError('Nonfinite SPLATT fit.')
        except BaseException:
            close_splatt()
            raise
        if verbose:
            print(f'Final fit: {fit:.12g}')
        return 1 - fit


    atexit.register(close_splatt)
    splatt_active_dims = load_splatt()

    preparation = pd.DataFrame([{
        'tensor': name,
        'order': L,
        'nnz': nnz,
        'dimensions': json.dumps(list(dims)),
        'threads': threads,
        'active_dimensions': json.dumps(list(splatt_active_dims)),
        'empty_slices_removed': json.dumps([n - m for n, m in zip(dims, splatt_active_dims)]),
        'input_reused': splatt_input_reused,
        'input_file_size_gib': splatt_input.stat().st_size / 2**30,
        'file_preparation_time': splatt_file_preparation_time,
        'load_csf_time': splatt_load_time,
        'time': splatt_file_preparation_time + splatt_load_time,
    }])
    preparation.to_csv(f'summary/preparation_splatt_{name}_{suffix}.csv', index=False)

    # Compute independent CPDs with fresh random seeds, using the same native CSF tensor, eight threads, a maximum of 50 iterations and the common fit tolerance. Trial times include factor initialization, CP-ALS, final fit and cleanup of the factors; they exclude the separately measured one-time loading/CSF construction and input preparation. The CSV schema is unchanged. Verbose output is disabled here.

    results = pd.DataFrame(columns=['rank', 'trial', 'relative_error', 'time'])

    for r in ranks:
        for t in range(trials):
            start = time.time()

            relative_error_tmp = splatt_cpd(r)

            end = time.time()

            results.loc[len(results)] = [r, t+1, relative_error_tmp, end - start]
            results.to_csv(f'summary/output_splatt_{name}_{suffix}.csv', index=False)
            print(f'Rank-{r} | Trial {t+1}/{trials} | Relative error = {relative_error_tmp:.5f} | Time = {end - start:.3f} seconds')


# # 8 Finishing

# After executing this notebook you must execute this cell to close the text file.
if 'close_splatt' in globals():
    close_splatt()

print('\n\nFinished!')
sys.stdout = original_stdout
log_file.close()
