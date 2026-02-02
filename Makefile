# Makefile for CNN Parallelization Project
# Supports both serial and hybrid MPI+OpenMP implementations

# Detect OS
UNAME_S := $(shell uname -s)

# Compilers
CC = gcc
MPICC = mpicc

# Platform-specific settings
ifeq ($(UNAME_S),Darwin)
    # macOS: Check if Homebrew GCC is available for OpenMP support
    BREW_GCC := $(shell which gcc-15 2>/dev/null || which gcc-14 2>/dev/null || which gcc-13 2>/dev/null || which gcc-12 2>/dev/null || which gcc-11 2>/dev/null)
    ifdef BREW_GCC
        CC = $(BREW_GCC)
        # Force mpicc to use Homebrew GCC for OpenMP
        MPICC = OMPI_CC=$(CC) mpicc
        OMPFLAGS = -fopenmp
    else
        # Fallback: disable OpenMP on macOS if no GNU gcc available
        # Apple Clang doesn't support OpenMP natively
        OMPFLAGS = -DNOPENMP
    endif
else
    # Linux: Standard OpenMP support
    OMPFLAGS = -fopenmp
endif

# Allow overriding OpenMP flag from command line
ifdef NO_OPENMP
    OMPFLAGS = -DNOPENMP
endif

# Compiler flags
CFLAGS = -Wall -Wextra -O3 -std=c11
LDFLAGS = -lm

# Directories
SRC_DIR = src
INC_DIR = include
DATA_DIR = data
SERIAL_DIR = $(SRC_DIR)/serial
PARALLEL_DIR = $(SRC_DIR)/parallel
BUILD_DIR = build

# Source files
MNIST_SRC = $(DATA_DIR)/mnist_loader.c
SERIAL_SRC = $(SERIAL_DIR)/cnn_serial.c
PARALLEL_SRC = $(PARALLEL_DIR)/cnn_parallel.c

# Targets
SERIAL_BIN = $(BUILD_DIR)/cnn_serial
PARALLEL_BIN = $(BUILD_DIR)/cnn_parallel

# Include paths
INCLUDES = -I$(INC_DIR)

# Default target
all: dirs serial parallel

# Create build directory
dirs:
	@mkdir -p $(BUILD_DIR)

# Serial implementation
serial: dirs $(SERIAL_BIN)

$(SERIAL_BIN): $(SERIAL_SRC) $(MNIST_SRC)
	$(CC) $(CFLAGS) $(INCLUDES) -o $@ $(SERIAL_SRC) $(MNIST_SRC) $(LDFLAGS)
	@echo "Built serial implementation: $(SERIAL_BIN)"

# Parallel implementation (MPI + OpenMP)
parallel: dirs $(PARALLEL_BIN)

$(PARALLEL_BIN): $(PARALLEL_SRC) $(MNIST_SRC)
	$(MPICC) $(CFLAGS) $(OMPFLAGS) $(INCLUDES) -o $@ $(PARALLEL_SRC) $(MNIST_SRC) $(LDFLAGS)
	@echo "Built parallel implementation: $(PARALLEL_BIN)"

# Run serial version
run-serial: serial
	@echo "\n========== Running Serial Implementation =========="
	./$(SERIAL_BIN) --samples 5000 --epochs 5 --batch-size 32 --lr 0.01

# Run parallel version with default settings (4 processes, 2 threads)
run-parallel: parallel
	@echo "\n========== Running Parallel Implementation =========="
	OMP_NUM_THREADS=2 mpirun -np 4 ./$(PARALLEL_BIN) --samples 5000 --epochs 5 --batch-size 32 --lr 0.01

# Run scaling experiments
run-experiments: serial parallel
	@echo "\n========== Running Scaling Experiments =========="
	@./scripts/run_experiments.sh

# Quick test (smaller dataset)
test: serial parallel
	@echo "\n========== Quick Test (Serial) =========="
	./$(SERIAL_BIN) --samples 1000 --epochs 2 --batch-size 32 --lr 0.01
	@echo "\n========== Quick Test (Parallel, 2 processes, 2 threads) =========="
	OMP_NUM_THREADS=2 mpirun -np 2 ./$(PARALLEL_BIN) --samples 1000 --epochs 2 --batch-size 32 --lr 0.01

# Clean build artifacts
clean:
	rm -rf $(BUILD_DIR)
	@echo "Cleaned build directory"

# Help
help:
	@echo "CNN Parallelization Project Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all            - Build both serial and parallel implementations (default)"
	@echo "  serial         - Build serial implementation only"
	@echo "  parallel       - Build parallel implementation only"
	@echo "  run-serial     - Build and run serial version"
	@echo "  run-parallel   - Build and run parallel version (4 MPI procs, 2 OMP threads)"
	@echo "  run-experiments- Run full scaling experiments"
	@echo "  test           - Quick test with small dataset"
	@echo "  clean          - Remove build artifacts"
	@echo "  help           - Show this help message"
	@echo ""
	@echo "Usage examples:"
	@echo "  make"
	@echo "  make run-serial"
	@echo "  make run-parallel"
	@echo "  OMP_NUM_THREADS=4 mpirun -np 8 ./build/cnn_parallel --samples 10000 --epochs 10"

.PHONY: all dirs serial parallel run-serial run-parallel run-experiments test clean help
