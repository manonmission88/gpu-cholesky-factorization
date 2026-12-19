# GPU Cholesky Factorization with CUDA

![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B-green)
![Platform](https://img.shields.io/badge/Platform-NVIDIA%20A100-blue)
![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-red)

A CUDA implementation of Cholesky factorization for symmetric positive-definite matrices, developed to study GPU parallelism, memory access patterns, synchronization, and grid configuration.

## Table of Contents

- [GPU Cholesky Factorization with CUDA](#gpu-cholesky-factorization-with-cuda)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Implementation](#implementation)
    - [CUDA grid mapping](#cuda-grid-mapping)
    - [Matrix work distribution](#matrix-work-distribution)
    - [CUDA execution strategy](#cuda-execution-strategy)
  - [Performance Results](#performance-results)
    - [Thread count](#thread-count)
    - [Block count](#block-count)
    - [Matrix size and grid choice](#matrix-size-and-grid-choice)
  - [Build and Run](#build-and-run)
  - [Benchmarking with Slurm](#benchmarking-with-slurm)
  - [Academic Attribution](#academic-attribution)
  - [License](#license)

## Overview

Cholesky factorization decomposes a symmetric positive-definite (SPD) matrix $A$ into an upper triangular matrix $R$ such that

$$A = R^T R.$$

At each pivot $k$, the algorithm computes the square root of the diagonal element, normalizes the pivot row, zeros the entries below the pivot, and updates the remaining matrix:

$$A_{ij} \leftarrow A_{ij} - R_{ki}R_{kj}, \qquad i,j>k.$$

This update is a rank-one outer-product subtraction. The outer pivot loop remains sequential because each pivot depends on earlier updates. Within a pivot, however, many trailing matrix entries can be processed independently.

```mermaid
flowchart LR
    subgraph HOST["Host"]
        A["Input SPD matrix A"]
    end

    subgraph GPU["GPU — Pivot k"]
        B["Copy A to device"]
        P["Sequential pivot loop"]
        S["Compute sqrt(A[k][k])"]
        N["Normalize pivot row"]
        Y1["Synchronize normalized row"]
        U["Update trailing matrix"]
        Y2["Synchronize before next pivot"]
        F{"More pivots?"}
        R["Upper triangular matrix R"]
    end

    subgraph RETURN["Host"]
        C["Copy R to host"]
        V["Verify RᵀR = A"]
    end

    A --> B
    B --> P
    P --> S
    S --> N
    N --> Y1
    Y1 --> U
    U --> Y2
    Y2 --> F
    F -->|"Yes"| P
    F -->|"No"| R
    R --> C
    C --> V

    classDef host fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef sequential fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef parallel fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef sync fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef result fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    class A,C,V host
    class P,S,B,F sequential
    class N,U parallel
    class Y1,Y2 sync
    class R result
```

The pivot loop is sequential because each pivot depends on the result of the previous one. However, the pivot row and trailing matrix contain independent work that is parallelized on the GPU. Synchronization is either a block-level barrier or a separate kernel boundary, depending on the execution path.

## Implementation

### CUDA grid mapping

A CUDA grid contains blocks, and each block contains threads. Blocks are scheduled onto the GPU's streaming multiprocessors (SMs), and work may be distributed across multiple SMs; there is no one-to-one guarantee between each block and a dedicated SM.

### Matrix work distribution

![Matrix work distribution across CUDA blocks and threads](images/matrix-work-distribution.svg)

At pivot `k = 1`, the first row and column are already complete, the pivot and remaining pivot row are processed next, and the trailing submatrix is distributed across CUDA blocks and threads. Blocks advance across rows with `gridDim.x`, while threads advance across columns with `blockDim.x`. This grid-stride pattern supports matrices larger than the launched grid.

The core update in [`cholesky_gpu.cu`](cholesky_gpu.cu) is:

```cpp
for (unsigned int i = k+1+blockIdx.x;
     i < (unsigned int)A.n; i += gridDim.x) {
    double rki = A.elements[k][i];
    for (int j = k+1+threadIdx.x; j < A.n; j += blockDim.x) {
        A.elements[i][j] -= A.elements[k][j] * rki;
    }
}
```

Consecutive threads access consecutive columns in row-major storage, which is intended to improve memory coalescing. During normalization, thread 0 computes the square root of the pivot once in shared memory; a block barrier makes it available to the other threads.

### CUDA execution strategy

```mermaid
flowchart TD
    START["Choose launch configuration"]

    subgraph BASE["Sequential baseline"]
        T1["1 block × 1 thread"]
        K1["device_cholesky_factorization"]
    end

    subgraph BLOCK["One-block parallelism"]
        TB["1 block × T threads"]
        KB["device_cholesky_single_block"]
        SH["Shared square-root value"]
        SY["__syncthreads() between phases"]
        UP["Update trailing matrix"]
    end

    subgraph GRID["Multi-block parallelism"]
        TG["B blocks × T threads"]
        KN["Normalization kernel"]
        KU["Update kernel"]
        LK["Separate launches per pivot"]
    end

    subgraph SM["GPU streaming multiprocessor pool"]
        SM1["SMs schedule blocks"]
        SM2["Blocks are distributed dynamically"]
    end

    START --> T1
    START --> TB
    START --> TG
    T1 --> K1
    TB --> KB
    KB --> SH
    SH --> SY
    SY --> UP
    TG --> KN
    KN --> LK
    LK --> KU
    SM1 --> SM2
    KU --> SM1
    TB --> SM1
    T1 --> SM1

    classDef config fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef baseline fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef parallel fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef sync fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef hardware fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    class START,SM1,SM2 hardware
    class T1,K1 baseline
    class TB,KB,SH,UP,TG,KN,KU parallel
    class SY,LK sync
```

The single-thread path is the baseline. The single-block path uses shared memory and `__syncthreads()` between the normalization and update phases. The multi-block path launches separate normalization and update kernels for each pivot, since `__syncthreads()` cannot synchronize blocks. Blocks are scheduled across the GPU's streaming multiprocessor pool; a block may share an SM or be scheduled on another available SM.

## Performance Results

The experiments were conducted on Texas A&M's Grace HPC cluster using one NVIDIA A100-PCIE-40GB GPU per job (108 SMs, warp size 32, maximum 1024 threads per block). Matrix sizes range from 128 to 4096.

GPU factorization time is measured using CUDA events, excluding matrix initialization, host-device transfers and CPU verification. Speedup is relative to the original single-thread GPU kernel, not a CPU implementation or cuSOLVER.

$$S = T_1/T_p, \qquad E = 100S/(B\times T)\%.$$

Here $B$ is the number of blocks and $T$ is the number of threads per block. Efficiency is normalized by the launched update-grid thread count; it is not GPU occupancy.

### Thread count

I fixed the number of blocks to the matrix dimension and varied the threads per block for matrices of size 1024 and 2048.

![Execution time versus threads per block](images/threads-time.png)

| Speedup | Efficiency |
|---|---|
| ![Thread sweep speedup](images/threads-speedup.png) | ![Thread sweep efficiency](images/threads-efficiency.png) |

Both sizes achieved their lowest measured time at 256 threads per block. Increasing the thread count beyond that did not improve performance. As the trailing matrix shrinks, some threads have no remaining work.

### Block count

With 256 threads per block, I varied the number of blocks, including 108 and its multiples to explore the effect of the A100's SM count.

![Execution time versus number of blocks](images/blocks-time.png)

| Speedup | Efficiency |
|---|---|
| ![Block sweep speedup](images/blocks-speedup.png) | ![Block sweep efficiency](images/blocks-efficiency.png) |

For a 2048 × 2048 matrix, execution time decreased from 4074.8533 ms with one block to 109.4287 ms with 108 blocks and 41.7741 ms with 2048 blocks. The one-block case uses a different kernel path and is plotted separately. Multiple blocks can utilize more SMs, although actual occupancy was not measured.

### Matrix size and grid choice

I compared a size-dependent grid (`B = n`) with fixed grids of 1024 and 2048 blocks, all using 256 threads per block. The fixed 1024-block grid was tested only up to matrix size 1024.

![GPU execution time versus matrix size](images/matrix-time.png)

| Speedup | Efficiency |
|---|---|
| ![Matrix size speedup](images/matrix-speedup.png) | ![Matrix size efficiency](images/matrix-efficiency.png) |

Selected results for the size-dependent grid:

| Matrix size | Single thread (ms) | Parallel (ms) | Speedup |
|---:|---:|---:|---:|
| 128 | 68.8200 | 0.9779 | 70.38× |
| 256 | 615.2397 | 2.0265 | 303.60× |
| 512 | 5034.0190 | 3.8185 | 1318.32× |
| 1024 | 39514.6602 | 12.4129 | 3183.35× |
| 2048 | 341641.5625 | 41.7741 | 8178.31× |
| 4096 | 3163611.7500 | 414.2049 | 7637.79× |

The highest measured speedup was **8178.31×** at matrix size 2048. For size 4096, the fixed 2048-block grid reduced factorization time from approximately 52.73 minutes (single GPU thread) to 0.405 seconds. Its measured time was about 2.26% lower than the size-dependent grid at that size.

These are single-run measurements, not averages. Identical configurations within a job reused their measured time. The sweeps varied one grid parameter at a time, so the best observed configuration is not necessarily globally optimal. The effect of shared memory and memory access choices was not isolated experimentally.

## Build and Run

Requirements: a CUDA-capable NVIDIA GPU, CUDA Toolkit and a compatible driver. On Grace, load the environment first:

```bash
module load intel CUDA
```

Compile for the A100 (compute capability 8.0):

```bash
nvcc -arch=sm_80 -o cholesky_gpu_a100.exe cholesky_gpu.cu
```

For other GPUs, select the appropriate architecture flag.

```bash
# Arguments: matrix size, blocks, threads per block
./cholesky_gpu_a100.exe 128 1 1
./cholesky_gpu_a100.exe 128 1 256
./cholesky_gpu_a100.exe 128 128 256
```

The program generates its own SPD matrix (sizes 1–4096), computes R, and verifies the result on the CPU by reconstructing RᵀR and comparing it with A using an absolute tolerance of 10⁻⁸. A successful run prints `Matrix successfully factored` and the GPU execution time. All 56 actual executions in the reported experiments passed this check.

## Benchmarking with Slurm

From the repository root, compile the executable as above and submit:

```bash
sbatch --time=02:00:00 cholesky_a100.slurm small
sbatch --time=12:00:00 cholesky_a100.slurm large
```

The script requests one A100, runs the matrix-size, thread and block sweeps, selects the best measured grid, and writes timing results to CSV. Adjust the partition, GPU resource request and modules for your cluster. The large single-thread baseline can take nearly an hour for factorization alone; CPU verification adds further runtime.

The repository version of the script uses the built-in single-thread kernel in `cholesky_gpu.cu` instead of requiring a separate original executable. The figures retain the original measurements; the revised script has not been benchmarked again.

This project is an educational implementation of CUDA parallelism, not a replacement for optimized Cholesky libraries or a direct comparison with cuSOLVER.

## Academic Attribution

This project was developed as part of graduate parallel computing coursework at [Texas A&M University](https://www.tamu.edu/) using the Texas A&M Grace HPC cluster. The timing experiments use NVIDIA A100 hardware made available through that environment.

This repository is independently maintained by its author and is not an official Texas A&M University publication or product.

## License

Copyright (c) 2026 Manish Niure. All rights reserved.

This source code and documentation are provided for viewing and reference only. Unauthorized copying, redistribution, modification, or commercial use is prohibited. See [LICENSE](LICENSE) for the complete terms.
