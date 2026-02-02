#!/bin/bash

set -e

SAMPLES=10000
EPOCHS=5
BATCH_SIZE=32
LR=0.01
SEED=42

RESULTS_DIR="results"
mkdir -p $RESULTS_DIR

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_FILE="${RESULTS_DIR}/scaling_results_${TIMESTAMP}.txt"

echo "============================================================"
echo "CNN Parallelization Scaling Experiments"
echo "============================================================"
echo "Configuration: samples=$SAMPLES, epochs=$EPOCHS, batch=$BATCH_SIZE, lr=$LR"
echo "============================================================"
echo ""

cat > $RESULTS_FILE << EOF
# CNN Parallelization Scaling Experiments - $(date)
# Configuration: samples=$SAMPLES, epochs=$EPOCHS, batch_size=$BATCH_SIZE, lr=$LR, seed=$SEED
# Format: experiment_type, mpi_procs, omp_threads, total_workers, training_time_seconds
EOF

echo ">>> Experiment 1: Serial Baseline"
SERIAL_OUTPUT=$(./build/cnn_serial --samples $SAMPLES --epochs $EPOCHS --batch-size $BATCH_SIZE --lr $LR --seed $SEED 2>&1)
SERIAL_TIME=$(echo "$SERIAL_OUTPUT" | grep "Total training time" | awk '{print $4}')
echo "Serial training time: ${SERIAL_TIME}s"
echo "serial, 1, 1, 1, $SERIAL_TIME" >> $RESULTS_FILE
echo ""

echo ">>> Experiment 2: MPI Strong Scaling (OpenMP threads = 1)"
for np in 1 2 4 8; do
    echo "  Running with $np MPI processes..."
    export OMP_NUM_THREADS=1
    OUTPUT=$(mpirun -np $np ./build/cnn_parallel --samples $SAMPLES --epochs $EPOCHS --batch-size $BATCH_SIZE --lr $LR --seed $SEED 2>&1)
    TIME=$(echo "$OUTPUT" | grep "Total training time" | awk '{print $4}')
    [ -z "$TIME" ] && TIME="N/A"
    echo "    Time: ${TIME}s"
    echo "mpi_scaling, $np, 1, $np, $TIME" >> $RESULTS_FILE
done
echo ""

echo ">>> Experiment 3: OpenMP Strong Scaling (MPI processes = 1)"
for nt in 1 2 4 8; do
    echo "  Running with $nt OpenMP threads..."
    export OMP_NUM_THREADS=$nt
    OUTPUT=$(mpirun -np 1 ./build/cnn_parallel --samples $SAMPLES --epochs $EPOCHS --batch-size $BATCH_SIZE --lr $LR --seed $SEED 2>&1)
    TIME=$(echo "$OUTPUT" | grep "Total training time" | awk '{print $4}')
    [ -z "$TIME" ] && TIME="N/A"
    echo "    Time: ${TIME}s"
    echo "omp_scaling, 1, $nt, $nt, $TIME" >> $RESULTS_FILE
done
echo ""

echo ">>> Experiment 4: Hybrid MPI+OpenMP Scaling"
configs=("1 1" "1 2" "1 4" "2 1" "2 2" "2 4" "4 1" "4 2" "4 4")

for config in "${configs[@]}"; do
    np=$(echo $config | awk '{print $1}')
    nt=$(echo $config | awk '{print $2}')
    total=$((np * nt))
    echo "  Running with $np MPI x $nt OpenMP ($total total)..."
    export OMP_NUM_THREADS=$nt
    OUTPUT=$(mpirun -np $np ./build/cnn_parallel --samples $SAMPLES --epochs $EPOCHS --batch-size $BATCH_SIZE --lr $LR --seed $SEED 2>&1)
    TIME=$(echo "$OUTPUT" | grep "Total training time" | awk '{print $4}')
    [ -z "$TIME" ] && TIME="N/A"
    echo "    Time: ${TIME}s"
    echo "hybrid, $np, $nt, $total, $TIME" >> $RESULTS_FILE
done
echo ""

echo "============================================================"
echo "Experiments Complete"
echo "============================================================"
echo "Results saved to: $RESULTS_FILE"
echo ""

if [ -n "$SERIAL_TIME" ] && [ "$SERIAL_TIME" != "N/A" ]; then
    echo "Speedups (relative to serial baseline):"
    echo "----------------------------------------"
    while IFS=, read -r exp_type mpi omp total time; do
        if [ "$time" != "N/A" ] && [ -n "$time" ]; then
            speedup=$(echo "scale=2; $SERIAL_TIME / $time" | bc 2>/dev/null || echo "N/A")
            efficiency=$(echo "scale=2; $speedup * 100 / $total" | bc 2>/dev/null || echo "N/A")
            printf "  %-15s (MPI=%s, OMP=%s, Total=%s): Speedup=%.2fx, Efficiency=%.1f%%\n" \
                   "$exp_type" "$mpi" "$omp" "$total" "$speedup" "$efficiency"
        fi
    done < <(grep -v "^#" $RESULTS_FILE)
fi

echo ""
