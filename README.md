# Sparse Tensor CPD Benchmarks

This repository contains reproducible benchmarks for the canonical polyadic decomposition (CPD) of sparse tensors. It compares [Tensor Fox](https://pypi.org/project/TensorFox/), [pyTensorlab](https://pypi.org/project/pytensorlab/), [GenTen](https://github.com/sandialabs/GenTen), and [SPLATT](https://github.com/ShadenSmith/splatt) in terms of approximation accuracy, execution time, memory consumption, and CPU utilization.

The experiments cover synthetic sparse tensors with prescribed generating ranks, high-order tensors, collinear factor matrices, and real-world tensors from the [FROSTT](http://frostt.io/) collection. The synthetic benchmarks regenerate their inputs deterministically and use a common relative Frobenius error that accounts for all tensor entries, including implicit zeros.

The recommended environment is Ubuntu 24.04 (native Linux or WSL 2), Python 3.12, and Miniforge with Intel MKL as the NumPy/SciPy BLAS and LAPACK backend.

## Contents

- [Benchmarks](#benchmarks)
- [Installation](#installation)
- [Environment verification](#environment-verification)
- [Numerical validation](#numerical-validation)
- [Running the benchmarks](#running-the-benchmarks)
- [Benchmark methodology](#benchmark-methodology)
- [Storage and memory](#storage-and-memory)
- [Reproducibility checklist](#reproducibility-checklist)
- [References](#references)

## Benchmarks

| Script | Experiment | Configurations | Trials per configuration | Solver series | Planned tasks |
| --- | --- | ---: | ---: | ---: | ---: |
| `benchmark_sparse_CPD_overrank.py` | Exact-rank and overrank sparse CPD | 36 | 15 | 9 | 4,860 |
| `benchmark_sparse_CPD_overrank_fast.py` | Balanced sparse tensors of orders 3–10 | 80 | 15 | 3 | 3,600 |
| `benchmark_sparse_CPD_swamps.py` | Collinear factors and swamps | 36 | 15 | 8 | 4,320 |
| `frostt_out-of-core.py` | Real-world sparse tensors and out-of-core compression | User-defined | Configurable | Up to 3 | User-defined |

The task counts refer to the full synthetic campaigns, not to the individual solver calls made during adaptive searches, warm-up, or retries.

### Solver configurations

| Solver series | Overrank | Overrank Fast | Swamps |
| --- | :---: | :---: | :---: |
| `tensorfox_dgn` | ✓ | — | ✓ |
| `tensorfox_dgn_min` | ✓ | ✓ | ✓ |
| `tensorfox_dgn_smart` | ✓ | — | ✓ |
| `tensorfox_dgn_ttcpd` | ✓ | — | ✓ |
| `tensorfox_dgn_out_of_core` | ✓ | — | — |
| `pytensorlab_cpd` | ✓ | — | ✓ |
| `pytensorlab_cpd_mlsvds` | ✓ | — | ✓ |
| `genten_cpals` | ✓ | ✓ | ✓ |
| `splatt_cpals` | ✓ | ✓ | ✓ |

## Installation

### 1. Operating system

The current scripts use Linux process-management and CPU-affinity interfaces. They can be executed on native Linux, including cloud instances, or on Windows through WSL 2. Native Windows execution is not supported by these revisions.

If you already have a native Ubuntu installation, skip the WSL-specific instructions below.

#### Optional: Ubuntu on WSL 2

Open PowerShell as Administrator:

```powershell
wsl --list --online
wsl --install -d Ubuntu-24.04
wsl --list --verbose
wsl --status
```

Restart Windows if requested, open Ubuntu, and create a Linux user account. The distribution should be listed as WSL version 2. If an existing installation uses WSL 1, back up your data before converting it:

```powershell
wsl --set-version Ubuntu-24.04 2
```

To control the resources available to WSL, edit the existing configuration file:

```powershell
notepad "$env:USERPROFILE\.wslconfig"
```

The following is an example for the original reference machine (Intel Core i7-9700, eight cores, 64 GiB RAM):

```ini
[wsl2]
memory=56GB
processors=8
swap=0
```

Adjust these settings to your machine and experimental protocol. The memory setting is a WSL limit, not an exclusive reservation for Windows. Disabling swap increases the risk of out-of-memory failures.

Stop running workloads before restarting WSL:

```powershell
wsl --shutdown
wsl -d Ubuntu-24.04
```

The benchmark scripts detect the available logical CPUs automatically; eight threads are not a requirement.

### 2. Install system dependencies and Miniforge

In the Ubuntu terminal:

```bash
sudo apt update
sudo apt install -y wget build-essential cmake git gfortran \
    libopenblas-dev liblapack-dev time sysstat fio

cd ~
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
```

The installer above targets x86-64 Linux. Accept the default installation directory (`~/miniforge3`) and Conda shell initialization, then reopen the terminal. If necessary, initialize the current session manually:

```bash
source ~/miniforge3/etc/profile.d/conda.sh
```

If Miniforge is already installed, reuse it. There is no need to reinstall WSL or remove an existing Python environment.

### 3. Create the Python environment with MKL

```bash
conda create -n tfx_env_linux -c conda-forge python=3.12 \
    numpy scipy numba scikit-learn psutil threadpoolctl pandas matplotlib \
    notebook ipython ipykernel pip \
    "libblas=*=*_mkl" "liblapack=*=*_mkl"

conda activate tfx_env_linux
```

The BLAS and LAPACK specifications select MKL-compatible Conda binaries. Do not reinstall NumPy or SciPy through `pip`, since their wheels may replace the selected backend with OpenBLAS.

Python 3.12 is used for compatibility with the GenTen wheel specified below.

#### Why MKL?

The original environment guide reported similar single-threaded Gram matrix multiplication times across its tested systems, but OpenBLAS was up to 5.67 times slower than MKL in its eight-thread tests. This is a configuration-specific observation, not a general performance guarantee. Selecting MKL for NumPy/SciPy does not automatically change the BLAS backend of independently compiled solvers.

### 4. Install the Python solvers

With the Conda environment active:

```bash
python -m pip install TensorFox==2.5.0 pytensorlab==2025.12.0
python -m pip install --only-binary=pygenten pygenten==0.1.5
python -m pip check
```

The Tensor Fox version must support the options used by the current scripts, including `small_cpd_threshold` and out-of-core sparse compression. The original environment guide used TensorFox 2.1.0; the installation command above targets the newer 2.5.0 release. Validate the exact combination of package versions before running a full campaign.

For experiments with a local development version of Tensor Fox, install the intended source revision and record it separately. Package version metadata alone may not identify locally modified code. Do not copy compiled binaries or Numba caches from a different environment.

### 5. Build and install SPLATT

Skip the build step if SPLATT is already installed at `~/.local/bin/splatt`.

```bash
mkdir -p ~/src ~/.local
cd ~/src
git clone https://github.com/ShadenSmith/splatt.git
cd splatt
git rev-parse HEAD
./configure --prefix="$HOME/.local"
make -j"$(nproc)"
make install
```

Record the Git commit used for the build. For reproducibility, check out that same commit before rebuilding SPLATT on another machine.

With `tfx_env_linux` active, make the executable available in the Conda environment:

```bash
ln -sf ~/.local/bin/splatt "$CONDA_PREFIX/bin/splatt"
command -v splatt
splatt cpd --help
ldd "$(command -v splatt)"
```

The synthetic benchmarks use the SPLATT command-line interface. The FROSTT script also requires the matching SPLATT C headers and library to compile its native worker when SPLATT is enabled. For a nonstandard installation, the script supports the `SPLATT_INCLUDE_DIR` and `SPLATT_LIBRARY` environment variables.

SPLATT and GenTen may still use OpenBLAS even when NumPy/SciPy use MKL. Record the backend of each solver rather than assuming that all packages use the same numerical library.

### 6. Optional: Jupyter Notebook

The benchmark scripts run directly from the terminal and do not require Jupyter. Jupyter can still be used for interactive validation:

```bash
conda activate tfx_env_linux
python -m ipykernel install --user --name tfx_env_linux --display-name "CPD Benchmarks (MKL)"
cd /path/to/benchmark/repository
jupyter notebook
```

Select the `CPD Benchmarks (MKL)` kernel. If the browser does not open automatically, use `jupyter notebook --no-browser` and open the URL printed in the terminal.

Under WSL, a Windows directory such as `D:\benchmarks` is accessible as `/mnt/d/benchmarks`.

## Environment verification

Verify the installed BLAS and LAPACK builds:

```bash
conda list | grep -E '^(numpy|scipy|libblas|liblapack|mkl) '
python -m pip check
```

The `libblas` and `liblapack` build strings should end in `_mkl`. Resolve any backend inconsistencies before starting a benchmark campaign.

In IPython or a Python session, inspect CPU affinity, Numba, and loaded numerical libraries:

```python
import os
import numpy as np
import scipy.linalg
import numba
import TensorFox
from threadpoolctl import threadpool_info

print("Logical CPUs:", os.cpu_count())
print("CPU affinity:", sorted(os.sched_getaffinity(0)))
print("Available logical CPUs:", len(os.sched_getaffinity(0)))
print("Numba threads:", numba.get_num_threads())
print("Numba threading layer:", numba.threading_layer())
for lib in threadpool_info():
    print(lib)
```

The current synthetic scripts configure OpenMP, Kokkos, Numba, OpenBLAS, MKL, and BLIS using the number of logical CPUs available to the process, before importing the numerical libraries. Workers inherit that configuration and SPLATT receives the corresponding thread count explicitly. The interactive session above reports its own settings, which may differ from those configured by the scripts.

Check the GenTen installation and, if supported by the installed build, its Kokkos configuration:

```bash
python -c "import pygenten as gt; print(gt.__file__)"
KOKKOS_PRINT_CONFIGURATION=1 python -c "import pygenten"
```

Look for OpenMP support. Do not force a particular Numba threading layer unless the experimental protocol calls for it. If OpenBLAS appears in the loaded libraries, examine the binary paths to identify which package uses it.

## Numerical validation

Before running the full campaigns, verify the interfaces of the four solvers on a small tensor of rank 2. The following examples can be run sequentially in one Python session or Jupyter notebook. They are functional checks, not performance benchmarks.

<details>
<summary>Common test tensor and error calculation</summary>

```python
import os
import sys
import platform
import numpy as np
from importlib.metadata import version
from threadpoolctl import threadpool_info
from numba import get_num_threads

print(sys.executable, platform.system())
for pkg in ('TensorFox', 'pytensorlab', 'pygenten'):
    print(pkg, version(pkg))
print('Available CPUs:', len(os.sched_getaffinity(0)))
print('Numba threads:', get_num_threads())
print(threadpool_info())

rng = np.random.default_rng(42)
dims = (12, 14, 16)
R = 2
W = [rng.uniform(0.2, 1.0, (n, R)) for n in dims]
for A in W:
    A[::3, 0] = 0
    A[1::3, 1] = 0
D = np.einsum('ir,jr,kr->ijk', *W)
idxs = np.argwhere(D != 0).astype(np.int64)
data = D[tuple(idxs.T)].astype(np.float64)

def report(name, factors, weights=None):
    ff = [np.asarray(A, dtype=np.float64).copy() for A in factors]
    assert len(ff) == len(dims)
    assert all(A.shape == (n, R) for A, n in zip(ff, dims))
    if weights is not None:
        ff[0] *= np.asarray(weights).reshape(1, R)
    assert all(np.isfinite(A).all() for A in ff)
    M = np.einsum('ir,jr,kr->ijk', *ff)
    err = np.linalg.norm(D - M) / np.linalg.norm(D)
    assert np.isfinite(err)
    print(f'{name}: relative error = {err:.8e}')
    return err
```

The error is evaluated over the entire tensor, including zeros. Dense reconstruction is used only for this small validation problem. Finite factors of the expected dimensions verify the interface, but a high approximation error can still arise from the nonconvexity of CPD.

</details>

<details>
<summary>Tensor Fox</summary>

```python
import TensorFox as tfx
X = [data.copy(), idxs.copy(), np.array(dims, dtype=np.int64)]

for name, params in [
    ('tensorfox_dgn', dict(method='dGN')),
    ('tensorfox_dgn_smart', dict(method='dGN', initialization='smart')),
    ('tensorfox_dgn_ttcpd', dict(method='ttcpd')),
    ('dGN - fixed MLSVD test', dict(method='dGN', svd_n_components=4)),
]:
    np.random.seed(42)
    Options = type('Options', (), params)
    factors, info = tfx.cpd(X, R, Options)
    report(name, factors)
```

The last call checks MLSVD with a prescribed compression dimension. The adaptive MLSVD search is exercised separately by the benchmark smoke tests.

</details>

<details>
<summary>pyTensorlab</summary>

```python
import pytensorlab as tl
T = tl.SparseTensor(data, tuple(idxs[:, j] for j in range(len(dims))), dims)

np.random.seed(42)
M, info = tl.cpd(T, nterm=R, refinement=False, print_steps=False)
report('pytensorlab_cpd', M.factors)

np.random.seed(42)
M, info = tl.cpd(T, nterm=R, compression=tl.mlsvds,
                 refinement=False, print_steps=False)
report('pytensorlab_cpd_mlsvds', M.factors)
```

Both calls disable refinement; the second explicitly uses MLSVDS compression. The standalone NLS interface is not part of the current campaigns.

</details>

<details>
<summary>GenTen</summary>

```python
import pygenten as gt
T = gt.Sptensor(dims, np.ascontiguousarray(idxs, dtype=np.uint64),
                np.ascontiguousarray(data, dtype=np.float64))
M, M0, hist = gt.cp_als(T, rank=R, seed=42, tol=4e-4)
report('genten_cpals', M.factor_matrices, M.weights)
```

</details>

<details>
<summary>SPLATT</summary>

```python
from pathlib import Path
import subprocess
import tempfile

threads = len(os.sched_getaffinity(0))
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    np.savetxt(d / 'test.tns', np.column_stack((idxs + 1, data)),
               fmt=['%d'] * len(dims) + ['%.17g'])
    subprocess.run(['splatt', 'check', 'test.tns'], cwd=d, check=True)
    out = subprocess.run(['splatt', 'cpd', 'test.tns', '-r', str(R),
                          '-t', str(threads), '--seed=42', '--tol=4e-4'],
                         cwd=d, check=True, capture_output=True, text=True)
    print(out.stdout)
    ff = [np.loadtxt(d / f'mode{j+1}.mat', ndmin=2)
          for j in range(len(dims))]
    weights = np.loadtxt(d / 'lambda.mat', ndmin=1)
    report('splatt_cpals', ff, weights)
```

SPLATT's `.tns` format uses one-based indices. The `mode*.mat` and `lambda.mat` outputs are text files. The temporary directory prevents accidental overwriting of benchmark results.

</details>

## Running the benchmarks

Activate the environment and navigate to the repository directory:

```bash
conda activate tfx_env_linux
cd /path/to/benchmark/repository
```

### Synthetic tensors

The three synthetic benchmark scripts require no command-line arguments:

```bash
python benchmark_sparse_CPD_overrank.py
python benchmark_sparse_CPD_overrank_fast.py
python benchmark_sparse_CPD_swamps.py
```

For integration testing, first set `PROFILE = 'smoke'` in the desired script. Restore the original profile (`'overrank'` or `'swamps'`) for the full experiment. Each script has its own configuration block, including the solver list, trial count, resource limits, and stopping tolerance.

The full campaigns write to the following directories:

| Experiment | Output directory |
| --- | --- |
| Overrank | `cpd_sparse_results_overrank/` |
| Overrank Fast | `cpd_sparse_results_overrank_fast/` |
| Swamps | `cpd_sparse_results_swamps/` |

The main persistent outputs are `results.csv` and `manifest.json`, with adaptive search checkpoints retained when needed. Successful results are preserved on resume. Timeout and memory-failure handling follows the policy of each script.

Use separate working directories for different hardware configurations or BLAS backends, or archive the previous result directory before starting a new campaign. The script and output directory names do not change with the number of threads. The manifest checks for incompatible configurations and prevents accidental mixing of benchmark results.

### Real-world tensors (FROSTT)

The FROSTT script downloads sparse tensors, stores values and indices in NumPy arrays, and uses memory-mapped files for out-of-core processing. Unlike the synthetic scripts, it takes positional command-line arguments:

```text
python frostt_out-of-core.py NAME SUFFIX R SVD_N_COMPONENTS DOWNLOAD EXECUTE_TENSORFOX EXECUTE_GENTEN EXECUTE_SPLATT
```

`NAME` selects the tensor, `SUFFIX` labels the output, `R` is the nominal rank printed in the log, and `SVD_N_COMPONENTS` sets the MLSVD compression dimension. The last four arguments are binary flags (`0` or `1`). The actual CPD ranks and trial count are defined by `ranks` and `trials` inside the script.

For example, to download NELL-2 and run Tensor Fox with 100 MLSVD components:

```bash
mkdir -p summary
python frostt_out-of-core.py nell-2 linux 50 100 1 1 0 0
```

Each invocation processes one tensor. Retain the output summaries and remove unnecessary intermediate files between invocations. Ensure that sufficient disk space is available for the compressed download, the memory-mapped arrays, and temporary files. The GenTen adapter creates an additional unsigned 64-bit index array, and SPLATT may require substantially more RAM than the raw sparse representation.

## Benchmark methodology

### Error and stopping criteria

For a sparse input tensor $T$ and its CP approximation $M$, the common relative reconstruction error in the synthetic experiments is

$$
\frac{\lVert T-M\rVert_F}{\lVert T\rVert_F}.
$$

All implicit zeros are included. The Swamps experiment additionally reports factor recovery error, accounting for the permutation, scaling, and sign ambiguities of CPD. It uses a QR-based residual calculation to avoid cancellation near exact reconstruction.

The synthetic campaigns use a fit-improvement tolerance of `4e-4`, where fit is defined as one minus the relative Frobenius error. The tolerance is passed through solver-specific interfaces; native numerical safeguards and other stopping rules are retained. For compressed methods, the stopping criterion applies to the tensor being optimized, whereas the synthetic benchmarks report the reconstruction error on the original tensor.

The adaptive Tensor Fox method uses the GenTen CP-ALS reconstruction error for the same tensor and trial as its target. Overrank and Swamps search even MLSVD dimensions starting at 4. Overrank Fast searches dimensions from 1 to the requested CPD rank and requires a strictly lower error than the reference.

### Timing and resource usage

The synthetic experiments group solver workers by solver and tensor order to reuse compiled Numba code. The first Tensor Fox solve in a worker session is an untimed warm-up. Reported solver times exclude input generation, warm-up, and the common error calculation, but include solver-specific conversions and compression.

By default, the synthetic campaigns enforce a sampled process-tree RSS limit of 48 GiB and a timeout of 10,000 seconds per attempt. These are benchmark settings, not operating system memory limits. The monitoring code samples memory and CPU usage, so brief peaks may be missed.

The manifest records the configured thread count, CPU affinity, numerical library environment, package versions, and SPLATT executable hash. The CSV also records average CPU utilization, sampled peak CPU utilization, and sampled thread counts. CPU time divided by wall-clock time measures average CPU utilization in logical-core equivalents; it is not parallel speedup.

### SPLATT comparability

The synthetic SPLATT adapter compacts active indices before CPD and restores zero rows to the factor matrices afterward. This preserves the best achievable rank-constrained approximation error, but can reduce the amount of work performed on tensors with many empty slices. Its common solver timer includes the conversion and CLI input/output costs. Native SPLATT timings and active mode dimensions are recorded separately.

Text-based factor export can limit the accuracy of near-exact reconstruction errors. In the FROSTT script, the native C worker instead returns the fit directly and times the one-time preparation separately. These timings should be interpreted according to their respective measurement protocols.

## Storage and memory

On WSL, repositories and datasets may reside on mounted Windows drives, but native Linux storage can offer better performance for memory-mapped arrays and out-of-core scratch files. Measure the actual access pattern before relocating large datasets.

```bash
df -h . ~
free -h
# Optional monitoring, in separate terminals:
vmstat 2
iostat -xz 2
```

WSL's `ext4.vhdx` virtual disk can grow while temporary files are created; deleting files may not immediately shrink the virtual disk. Avoid concurrent benchmark campaigns on the same machine, keep the power policy consistent, and minimize unrelated CPU and I/O activity.

## Reproducibility checklist

Before starting a full campaign:

- [ ] Confirm Linux or WSL 2 and activate `tfx_env_linux`.
- [ ] Verify that NumPy/SciPy use the intended MKL backend.
- [ ] Verify the available CPUs and the configured thread count.
- [ ] Check that all required solvers are installed and functional.
- [ ] Complete the numerical validation and a smoke campaign.
- [ ] Use a fresh output directory for a different hardware or software configuration.
- [ ] Record the resource limits and preserve the manifest and results CSV.
- [ ] Confirm that warm-up is excluded from measured synthetic solver times and that the common error covers the whole tensor.

The following commands provide additional environment records:

```bash
conda list > packages.txt
python -m pip freeze > pip-packages.txt
python -m pip check
lscpu > cpu.txt
free -h > ram.txt
uname -a > kernel.txt
git -C ~/src/splatt rev-parse HEAD
```

Retain these records with the corresponding benchmark results. The original installation guide was prepared before the MKL setup was validated on the reference machine; the installation and solver compatibility checks must therefore be repeated in the actual target environment.

## References

- [Tensor Fox](https://pypi.org/project/TensorFox/)
- [pyTensorlab](https://pypi.org/project/pytensorlab/)
- [GenTen](https://github.com/sandialabs/GenTen)
- [SPLATT](https://github.com/ShadenSmith/splatt)
- [FROSTT — Formidable Repository of Open Sparse Tensors and Tools](http://frostt.io/)
- [Miniforge](https://github.com/conda-forge/miniforge)
- [Conda-forge: switching BLAS implementation](https://conda-forge.org/docs/maintainer/knowledge_base/#switching-blas-implementation)
- [Microsoft WSL documentation](https://learn.microsoft.com/windows/wsl/)
