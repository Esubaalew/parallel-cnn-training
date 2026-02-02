# Parallelization of Deep Learning Models

A hybrid MPI+OpenMP implementation of Convolutional Neural Network (CNN) training for MNIST digit classification, demonstrating data-parallel distributed deep learning.

## Project Overview

This project implements and compares serial and parallel versions of CNN training:

- **Serial Implementation**: Baseline single-threaded CNN training
- **Parallel Implementation**: Hybrid MPI+OpenMP data-parallel distributed training

### CNN Architecture

```
Input (28x28x1)
    │
    ▼
Conv2D (32 filters, 3x3) + ReLU
    │
    ▼
MaxPool2D (2x2) → Output: 13x13x32
    │
    ▼
Conv2D (64 filters, 3x3) + ReLU
    │
    ▼
MaxPool2D (2x2) → Output: 5x5x64
    │
    ▼
Flatten (1600)
    │
    ▼
Dense (128) + ReLU
    │
    ▼
Dense (10) + Softmax → Output: class probabilities
```

**Total Parameters**: ~225,034

### Parallelization Strategy

1. **Data Parallelism (MPI)**: Training data is partitioned across MPI processes, each maintaining a full model replica
2. **Gradient Synchronization**: `MPI_Allreduce` for synchronous SGD
3. **Compute Parallelism (OpenMP)**: Intra-process parallelization of:
   - Convolution operations
   - Matrix multiplications
   - Gradient accumulation
   - Parameter updates

## Requirements

### Software Dependencies

- **C Compiler**: GCC 7+ with C11 support
- **MPI Implementation**: OpenMPI 3.0+ or MPICH 3.0+
- **OpenMP**: OpenMP 4.0+ (typically included with GCC)
- **Build Tools**: GNU Make

### Installation on Ubuntu/Debian

```bash
sudo apt update
sudo apt install build-essential gcc libopenmpi-dev openmpi-bin
```

### Installation on macOS

```bash
brew install open-mpi gcc
```

### Installation on HPC Systems

Typically available via module system:
```bash
module load gcc openmpi
```

## Building

### Build All Targets

```bash
make all
```

### Build Individual Targets

```bash
make serial      # Build serial implementation only
make parallel    # Build parallel implementation only
```

### Clean Build Artifacts

```bash
make clean
```

## Running

### Serial Implementation

```bash
./build/cnn_serial --samples 10000 --epochs 10 --batch-size 32 --lr 0.01
```

### Parallel Implementation

```bash
# Set OpenMP threads per process
export OMP_NUM_THREADS=4

# Run with MPI
mpirun -np 4 ./build/cnn_parallel --samples 10000 --epochs 10 --batch-size 32 --lr 0.01
```

### Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--samples` | Total number of training samples | 10000 |
| `--epochs` | Number of training epochs | 10 |
| `--batch-size` | Mini-batch size | 32 |
| `--lr` | Learning rate | 0.01 |
| `--seed` | Random seed for reproducibility | 42 |

## Reproducing Experiments

### Quick Test

```bash
make test
```

This runs a quick validation with a small dataset.

### Full Scaling Experiments

```bash
make run-experiments
```

Or manually:

```bash
chmod +x scripts/run_experiments.sh
./scripts/run_experiments.sh
```

This runs comprehensive scaling experiments:
1. Serial baseline
2. MPI strong scaling (1, 2, 4, 8 processes)
3. OpenMP strong scaling (1, 2, 4, 8 threads)
4. Hybrid scaling (various MPI × OpenMP configurations)

Results are saved to `results/scaling_results_<timestamp>.txt`.

### Manual Experiments

#### MPI Scaling Test

```bash
export OMP_NUM_THREADS=1
for np in 1 2 4 8; do
    echo "=== $np MPI processes ==="
    mpirun -np $np ./build/cnn_parallel --samples 10000 --epochs 5
done
```

#### OpenMP Scaling Test

```bash
for nt in 1 2 4 8; do
    echo "=== $nt OpenMP threads ==="
    export OMP_NUM_THREADS=$nt
    mpirun -np 1 ./build/cnn_parallel --samples 10000 --epochs 5
done
```

#### Hybrid Scaling Test

```bash
export OMP_NUM_THREADS=2
mpirun -np 4 ./build/cnn_parallel --samples 10000 --epochs 5
```

## Project Structure

```
home-take/
├── Makefile                    # Build configuration
├── README.md                   # This file
├── include/
│   ├── common.h               # Shared data structures and utilities
│   ├── cnn.h                  # CNN function declarations
│   └── mnist.h                # MNIST data handling declarations
├── data/
│   └── mnist_loader.c         # MNIST loading and synthetic data generation
├── src/
│   ├── serial/
│   │   └── cnn_serial.c       # Serial CNN implementation
│   └── parallel/
│       └── cnn_parallel.c     # Hybrid MPI+OpenMP implementation
├── scripts/
│   └── run_experiments.sh     # Automated experiment runner
├── report/
│   ├── report.tex             # LaTeX technical report
│   └── report.pdf             # Compiled report (after building)
└── results/                   # Experiment results (created at runtime)
```

## Technical Report

The LaTeX report is in `report/report.tex`. To compile:

```bash
cd report
pdflatex report.tex
pdflatex report.tex  # Run twice for references
```

Or use your preferred LaTeX editor/toolchain.

## Expected Results

### Performance Characteristics

- **Serial Baseline**: ~3-5 seconds per epoch (10K samples)
- **MPI Speedup**: Near-linear up to process count matching data partitions
- **OpenMP Speedup**: Diminishing returns due to memory bandwidth
- **Hybrid**: Best performance with balanced MPI/OpenMP configuration

### Correctness Verification

Both implementations should produce:
- Similar loss convergence curves
- Comparable final accuracy (within ~1% due to different data partitioning)
- Numerically consistent gradients

## Implementation Notes

### Gradient Synchronization

The parallel implementation uses synchronous SGD with `MPI_Allreduce`:
- After each mini-batch, local gradients are summed across all processes
- Parameters are updated identically on all processes
- Ensures model consistency without explicit parameter broadcasting

### Memory Considerations

- Each MPI process maintains a full model replica
- Activations and gradients are per-sample within each process
- OpenMP parallelization shares memory within each process

### Numerical Stability

- Softmax uses max-subtraction for numerical stability
- Cross-entropy clips probabilities to avoid log(0)
- Xavier initialization for weight initialization

## Troubleshooting

### MPI Errors

```bash
# Check MPI installation
mpirun --version

# Run with verbose output
mpirun -np 2 --verbose ./build/cnn_parallel
```

### OpenMP Issues

```bash
# Verify OpenMP is working
echo '#include <omp.h>
#include <stdio.h>
int main() { printf("%d\n", omp_get_max_threads()); return 0; }' | gcc -xc -fopenmp - -o /tmp/omp_test && /tmp/omp_test
```

### Compilation Errors

Ensure you have the correct compilers:
```bash
gcc --version
mpicc --version
```

## License

This project is submitted as part of a parallel computing course assignment.

## References

1. LeCun, Y., et al. "Gradient-based learning applied to document recognition." Proceedings of the IEEE, 1998.
2. Goyal, P., et al. "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour." arXiv:1706.02677, 2017.
3. MPI Forum. "MPI: A Message-Passing Interface Standard." https://www.mpi-forum.org/
4. OpenMP Architecture Review Board. "OpenMP Application Programming Interface." https://www.openmp.org/
