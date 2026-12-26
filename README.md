# Sparse Tensor CPD Benchmarks

This repository provides scripts for reproducible benchmarks of the Canonical Polyadic Decomposition (CPD) of sparse tensors. This guide describes how to configure and validate the computational environment before running the benchmarks.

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

Configure `memory`, `processors`, and `swap` in the `[wsl2]` section according to the available hardware and the resource limits intended for the experiment. Disabling swap increases the risk of out-of-memory failures. Record these settings for reproducibility.

Stop running workloads before restarting WSL:

```powershell
wsl --shutdown
wsl -d Ubuntu-24.04
```

The benchmark scripts detect the available logical CPUs automatically.

### 2. Install system dependencies and Miniforge

In the Ubuntu terminal:

```bash
sudo apt update
sudo apt install -y wget build-essential git gfortran \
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
    "libblas=*=*_mkl" "liblapack=*=*_mkl" "cmake=3.31" patchelf

conda activate tfx_env_linux
```

The BLAS and LAPACK specifications select MKL-compatible Conda binaries. Do not reinstall NumPy or SciPy through `pip`, since their wheels may replace the selected backend with OpenBLAS.

Python 3.12 is used for compatibility with the GenTen wheel specified below. CMake 3.31 is selected to maintain compatibility with SPLATT's legacy build system: CMake 4.x removes compatibility with policy versions older than 3.5. The `patchelf` utility is used to configure the SPLATT executable's runtime library search path.

Selecting MKL fixes the BLAS/LAPACK backend for NumPy and SciPy. Independently compiled solvers may use a different backend.

### 4. Install the Python solvers

With the Conda environment active:

```bash
python -m pip install TensorFox==2.6.0 pytensorlab==2025.12.0
python -m pip install --only-binary=pygenten pygenten==0.1.5
python -m pip check
```

Validate the installed package versions before running the benchmarks. Tensor Fox must support the options used by the scripts, including `small_cpd_threshold` and out-of-core sparse compression.

For experiments with a local development version of Tensor Fox, install the intended source revision and record it separately. Package version metadata alone may not identify locally modified code. Do not copy compiled binaries or Numba caches from a different environment.

### 5. Build and install SPLATT

With `tfx_env_linux` active, verify that CMake is provided by the Conda environment:

```bash
command -v cmake
cmake --version
```

Skip the build step if a compatible SPLATT installation already exists at `~/.local/bin/splatt`.

```bash
mkdir -p ~/src ~/.local
cd ~/src
git clone https://github.com/ShadenSmith/splatt.git
cd splatt
git rev-parse HEAD
./configure --prefix="$HOME/.local" && make -j"$(nproc)" && make install
```

Record the Git commit used for the build. For reproducibility, check out that same commit before rebuilding SPLATT on another machine.

If a previous configuration attempt failed with CMake 4.x, remove the generated `build` directory from the SPLATT source directory and repeat the configuration and build commands using CMake 3.31.

With `tfx_env_linux` active, configure the executable's runtime library search path and make it available in the Conda environment:

```bash
patchelf --set-rpath "$CONDA_PREFIX/lib" "$HOME/.local/bin/splatt"
ln -sf ~/.local/bin/splatt "$CONDA_PREFIX/bin/splatt"
command -v splatt
env -u LD_LIBRARY_PATH ldd "$(command -v splatt)"
env -u LD_LIBRARY_PATH splatt cpd --help
```

SPLATT may be linked against MKL during configuration. Setting the runtime search path allows the executable to locate the shared libraries in the Conda environment without globally modifying `LD_LIBRARY_PATH`. Check that `ldd` reports no missing libraries. If the environment is moved, update the embedded path accordingly. For an existing SPLATT installation linked against a different backend, inspect its dependencies before changing its search path.

The synthetic benchmarks use the SPLATT command-line interface. The FROSTT script also requires the matching SPLATT C headers and library to compile its native worker when SPLATT is enabled. For a nonstandard installation, the script supports the `SPLATT_INCLUDE_DIR` and `SPLATT_LIBRARY` environment variables.

SPLATT and GenTen may still use OpenBLAS even when NumPy/SciPy use MKL. Record the backend of each solver rather than assuming that all packages use the same numerical library.

### 6. Clone the benchmark repository

Git is included in the system dependencies in step 2. If it is not installed, install it on Ubuntu or WSL and verify the installation:

```bash
sudo apt update
sudo apt install -y git
git --version
```

Clone the public benchmark repository and enter its directory:

```bash
cd ~
git clone https://github.com/felipebottega/Sparse-Tensors-Benchmarks.git
cd Sparse-Tensors-Benchmarks
git rev-parse HEAD
```

No GitHub account or SSH key is required to clone the public repository over HTTPS. Record the commit hash used for the benchmarks and use the same revision when reproducing them on another machine. If the repository has already been cloned, reuse the existing directory.

### 7. Optional: Jupyter Notebook

The benchmark scripts run directly from the terminal and do not require Jupyter. Jupyter can still be used for interactive validation:

```bash
conda activate tfx_env_linux
python -m ipykernel install --user --name tfx_env_linux --display-name "CPD Benchmarks (MKL)"
cd ~/Sparse-Tensors-Benchmarks
jupyter notebook
```

Select the `CPD Benchmarks (MKL)` kernel. If the browser does not open automatically, use `jupyter notebook --no-browser` and open the URL printed in the terminal.

Under WSL, Windows drives are accessible under `/mnt/`.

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

Both calls disable refinement; the second explicitly uses MLSVDS compression.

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
cd ~/Sparse-Tensors-Benchmarks
```

For the synthetic benchmarks, set `PROFILE = 'smoke'` in the desired script to validate the complete workflow before restoring its default profile. Run the scripts directly:

```bash
(cd Overrank && python benchmark_sparse_CPD_overrank.py)
(cd OverrankFast && python benchmark_sparse_CPD_overrank_fast.py)
(cd Swamps && python benchmark_sparse_CPD_swamps.py)
```

For the FROSTT benchmarks, enter the `FROSTT` directory and use the positional arguments defined in `frostt_out-of-core.py`:

```bash
cd FROSTT
mkdir -p summary
```

```text
python frostt_out-of-core.py NAME SUFFIX R SVD_N_COMPONENTS DOWNLOAD EXECUTE_TENSORFOX EXECUTE_GENTEN EXECUTE_SPLATT
```

The last four arguments are binary flags (`0` or `1`). The CPD ranks and trial count are configured inside the script. Create the output directory before running it (`mkdir -p summary`).

Use separate result directories or archive existing results before changing hardware, numerical backends or experimental settings. Do not combine incompatible campaigns. Preserve the generated manifests and CSV files where available.

## Storage and memory

Use a native Linux filesystem for memory-mapped arrays and temporary out-of-core files where practical. Under WSL, access to mounted Windows drives may have different I/O performance. Ensure that sufficient disk space is available for input data and temporary files.

```bash
df -h . /tmp
free -h
# Optional monitoring in separate terminals:
vmstat 2
iostat -xz 2
```

Under WSL, deleting temporary files does not necessarily shrink the virtual disk immediately. Avoid concurrent benchmark campaigns and other computationally intensive workloads during timing measurements. Keep the power policy and resource limits consistent.

## Reproducibility checklist

- [ ] Linux or WSL 2 and the intended Conda environment are active.
- [ ] NumPy and SciPy use the intended MKL backend.
- [ ] CPU affinity and thread settings are verified.
- [ ] GenTen and SPLATT are installed and their parallelism and backends are verified.
- [ ] Numerical validation and smoke tests have completed successfully.
- [ ] Results from incompatible environments are kept separate.
- [ ] JIT warm-up is excluded from measured solver time where applicable.
- [ ] Package versions, hardware, resource limits and solver settings are recorded.

From the benchmark repository directory, record the environment alongside the benchmark outputs:

```bash
conda list > packages.txt
conda list --explicit > conda-explicit.txt
python -m pip freeze > pip-packages.txt
python -m pip check
lscpu > cpu.txt
free -h > ram.txt
uname -a > kernel.txt
git -C ~/src/splatt rev-parse HEAD > splatt-commit.txt
git rev-parse HEAD > benchmark-commit.txt
```

The installation commands specify the intended environment; the exported package lists and Git commits identify the actual installation more precisely. Verify the environment locally before starting a full campaign.

## Benchmark design

The repository contains three synthetic benchmark families and a benchmark based on real-world sparse tensors from FROSTT. The synthetic experiments provide controlled variations of tensor order, mode dimension, rank and factor collinearity, whereas the FROSTT experiments address large-scale sparse data and out-of-core compression.

### Synthetic tensor construction

Let $L$ denote the tensor order, $n$ the dimension of each mode, $K$ the generating rank and $R$ the requested approximation rank. The input tensor is constructed from sparse factor matrices $W^{(\ell)}\in\mathbb{R}^{n\times K}$ as

$$
\mathcal{T}=\sum_{k=1}^{K}w_k^{(1)}\circ\cdots\circ w_k^{(L)}.
$$

The tensors are assembled directly in sparse coordinate (COO) format, without constructing a dense tensor of size $n^L$. Random seeds are deterministic, and the same tensor instance is used by all solver configurations within a trial.

| Benchmark | Order $L$ | Mode dimension $n$ | Rank configuration | Trials per configuration | Tensor instances |
| --- | --- | --- | --- | ---: | ---: |
| [Overrank](Overrank/) | 3, 4, 5 | 500, 2,000, 8,000, 32,000 | $R=10$; $K=10,20,40$ | 15 | 540 |
| [OverrankFast](OverrankFast/) | 3–10 | 2,000, 32,000 | $(R,K)=(10,10),(10,20),(10,40),(20,20),(40,40)$ | 15 | 1,200 |
| [Swamps](Swamps/) | 3, 4, 5 | 500, 2,000, 8,000, 32,000 | $R=K=10$; $c=0.1,0.5,0.9$ | 15 | 540 |

These are the default full experimental grids, not the reduced smoke-test profiles.

### Overrank

This benchmark investigates approximation when the generating rank is equal to or greater than the requested rank. Each generating factor matrix has exactly 80 nonzero entries, with Gaussian values and an exclusive pivot row for each column. This construction guarantees full column rank in exact arithmetic and hence a tensor of rank $K$ and multilinear rank $(K,\ldots,K)$.

The cases $K=R$ admit exact rank-$R$ representations, whereas $K>R$ requires approximation. The number of nonzero tensor entries depends on the sampled factor supports. The benchmark compares nine solver configurations, including Tensor Fox variants based on dGN, adaptive MLSVD, smart initialization, Tensor Train and out-of-core input, as well as pyTensorlab, GenTen and SPLATT. The default grid comprises 4,860 planned solver tasks.

### OverrankFast

This benchmark extends the study to higher-order tensors while controlling the number of nonzero entries. Every generating factor column contains exactly three nonzero entries, including an exclusive pivot row. Draws with intersecting rank-one tensor supports are rejected, so that

$$
\operatorname{nnz}(\mathcal{T})=K\,3^L.
$$

This separates the prescribed support size from random overlap between rank-one terms and allows systematic variation of tensor order up to ten. The three solver configurations are GenTen ALS, SPLATT ALS and Tensor Fox dGN with adaptive MLSVD. The adaptive search tests compression dimensions from 1 to $R$, seeking a reconstruction error strictly smaller than the GenTen error for the same tensor. Its total search cost is recorded separately from the selected solve. The default grid comprises 3,600 planned solver tasks.

### Swamps

This benchmark investigates the effect of collinearity on convergence and factor recovery. In each mode, the generating columns are constructed as

$$
w_r=q^{(0)}+c\,q^{(r)},\qquad r=1,\ldots,R,
$$

where the $q^{(r)}$ are unit vectors with mutually disjoint supports. The generating factor matrices contain exactly 80 nonzero entries each and satisfy

$$
W^T W=\mathbf{1}\mathbf{1}^T+c^2 I,\qquad
\frac{w_i^T w_j}{\|w_i\|_2\|w_j\|_2}=\frac{1}{1+c^2}\quad(i\ne j).
$$

Smaller values of $c$ produce stronger collinearity. The three values of $c$ are evaluated using paired random seeds, keeping the support locations and underlying directions fixed. The tensor rank remains $R=10$ in exact arithmetic.

In addition to reconstruction error, this benchmark measures relative factor recovery error after balancing component scales and accounting for common permutations and compatible sign changes. This distinction matters because a small reconstruction error need not imply accurate recovery of strongly collinear factors. A rank-one reference approximation is also recorded. Eight solver configurations are evaluated, yielding 4,320 planned solver tasks.

### FROSTT

The [FROSTT benchmark](FROSTT/) uses sparse tensors from the [FROSTT collection](https://frostt.io/), including datasets such as Amazon Reviews, Patents, NELL-2, NIPS, Uber, LBNL Network and Reddit. The script contains a dataset catalog with tensor dimensions and nonzero counts. The dataset, compression dimension and enabled solvers are selected through command-line arguments.

The complete selected tensor is converted from compressed coordinate text into NumPy arrays; the conversion is not a random subsampling experiment. Tensor Fox uses read-only memory-mapped input and computes an out-of-core MLSVD once per selected compression setting. Independent CPDs of the resulting core are then computed at the requested ranks, with the compression time reported separately. The full-tensor relative error is obtained from the compression error $e_c$ and the relative approximation error of the core $e_s$ using the orthogonal compression identity

$$
e=\sqrt{e_c^2+(1-e_c^2)e_s^2}.
$$

GenTen and SPLATT operate on the original sparse data rather than the Tensor Fox core. GenTen selects a memory-dependent MTTKRP method and can fall back to atomic accumulation. SPLATT uses a persistent native C-API worker that loads and constructs the sparse representation once, reusing it for independent CPDs. Empty slices are compacted for SPLATT. Data preparation and native loading costs should be considered separately when interpreting the reported CPD times.

The default rank list is 25, 50, 75, 100, 125 and 250, with three trials per rank. Both can be changed in the script. The enabled methods and compression dimensions should be selected according to the dataset and available resources. The known generating factors are not available for these real-world tensors, so evaluation focuses on reconstruction error and computational cost rather than factor recovery.

### Measurement and comparison protocol

The synthetic benchmarks evaluate the relative Frobenius reconstruction error over the entire tensor, including implicit zeros:

$$
e=\frac{\|\mathcal{T}-\widehat{\mathcal{T}}\|_F}{\|\mathcal{T}\|_F}.
$$

The overrank experiments use factor Gram matrices and evaluations at stored nonzero coordinates to avoid dense reconstruction. The Swamps benchmark uses a QR-based residual calculation involving the known generating factors to reduce cancellation near exact solutions.

The scripts use a fit-improvement tolerance of `4e-4`, where fit is defined as $1-e$. The tolerance is applied through solver-specific interfaces; native stopping rules and iteration limits remain in effect. In compressed methods, the optimization criterion applies to the tensor being optimized, while the reported reconstruction error refers to the original tensor. Identical tolerance values therefore do not imply identical stopping behavior across methods.

Synthetic solver times exclude input generation, imports, the designated Tensor Fox warm-up and the final common error evaluation. Solver-specific conversions, compression and native interface overhead are included. The scripts also record wall time, sampled peak process-tree RSS and average CPU usage derived from accumulated CPU time, including reaped native children. Adaptive searches report their accumulated cost separately. The default resource limits are 48 GiB of sampled process-tree RSS and 10,000 seconds per attempt.

For the synthetic SPLATT adapter, empty slices are removed before computation and zero rows are restored before evaluation. This preserves the optimal rank-constrained approximation error but changes the effective dimensions seen by SPLATT. Its timing must therefore be interpreted in light of the recorded active dimensions. Text factor export and floating-point cancellation can also affect near-exact error measurements.

Synthetic results are stored incrementally in `results.csv`, together with `manifest.json` and incomplete adaptive-search checkpoints where applicable. Successful tasks are retained on restart. The FROSTT script writes solver-specific CSV files and execution reports in `FROSTT/summary/`. The [results compilation notebook](ResultsCompilation/results_compilation.ipynb) provides a separate entry point for post-processing benchmark outputs.

## References

- [Microsoft WSL](https://learn.microsoft.com/windows/wsl/)
- [Miniforge](https://github.com/conda-forge/miniforge)
- [Conda-forge: switching BLAS implementations](https://conda-forge.org/docs/maintainer/knowledge_base/#switching-blas-implementation)
- [SPLATT](https://github.com/ShadenSmith/splatt)
- [FROSTT](https://frostt.io/)
