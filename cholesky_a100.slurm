#!/bin/bash

#SBATCH --job-name=cholesky_a100
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=cholesky_a100_%j.out

set -eo pipefail

module load intel CUDA
cd "$SLURM_SUBMIT_DIR"

hostname
date
nvidia-smi

case "$1" in
    small)
        sizes="128 256 512 1024"
        study_size=1024
        ;;
    large)
        sizes="2048 4096"
        study_size=2048
        ;;
    *)
        echo "Usage: $0 small|large"
        exit 1
        ;;
esac

results="results_a100_${1}_${SLURM_JOB_ID}.csv"

echo "Experiment,Matrix,Blocks,Threads,Time_ms" > "$results"

output=$(mktemp)
trap 'rm -f "$output"' EXIT

# Run a configuration once
run_config() {

    local experiment=$1
    local n=$2
    local b=$3
    local t=$4
    local elapsed

    echo "----------------------------------------"
    echo "Experiment=$experiment"
    echo "Matrix=$n Blocks=$b Threads=$t"
    echo "----------------------------------------"

    # Reuse an already measured parallel configuration
    if [ "$experiment" != "baseline" ]; then

        elapsed=$(awk -F, -v n="$n" -v b="$b" -v t="$t" '
            $1!="baseline" && $2==n && $3==b && $4==t {
                print $5
                exit
            }
        ' "$results")

        if [ -n "$elapsed" ]; then
            echo "Using existing time: $elapsed ms"
            echo "$experiment,$n,$b,$t,$elapsed" >> "$results"
            return
        fi
    fi

    # The CUDA source includes the original single-thread kernel (1, 1).
    ./cholesky_gpu_a100.exe "$n" "$b" "$t" | tee "$output"

    # Check correctness
    if ! grep -Fq "Matrix successfully factored" "$output"
    then
        echo "ERROR: Factorization failed"
        exit 1
    fi

    # Get GPU execution time
    elapsed=$(awk '/GPU execution time:/ {
        print $(NF-1)
    }' "$output")

    if ! [[ "$elapsed" =~ ^[0-9]+([.][0-9]+)?$ ]]
    then
        echo "ERROR: Could not extract execution time"
        exit 1
    fi

    echo "$experiment,$n,$b,$t,$elapsed" >> "$results"
}


# Experiment 1: Matrix size
# Default grid and built-in single-thread baseline

for n in $sizes
do
    run_config default "$n" "$n" 256
    run_config baseline "$n" 1 1
done


# Experiment 2: Vary threads per block

for t in 1 16 32 64 128 256 512 1024
do
    run_config threads "$study_size" "$study_size" "$t"
done


# Find best thread count

best_threads=$(awk -F, '
    $1=="threads" {
        if (!found || $5<min) {
            min=$5
            best=$4
            found=1
        }
    }
    END {print best}
' "$results")

echo "Best threads: $best_threads"


# Experiment 3: Vary number of blocks

for b in 1 2 4 8 16 32 64 108 216 432 864 "$study_size"
do
    run_config blocks "$study_size" "$b" "$best_threads"
done


# Find best block count

best_blocks=$(awk -F, '
    $1=="blocks" {
        if (!found || $5<min) {
            min=$5
            best=$3
            found=1
        }
    }
    END {print best}
' "$results")

echo "Best blocks: $best_blocks"
echo "Best threads: $best_threads"

echo "$best_blocks $best_threads" \
    > "best_grid_a100_${1}_${SLURM_JOB_ID}.txt"


# Experiment 4: Tuned grid

if [ "$1" = "small" ]; then
    tuned_sizes="128 256 512 1024"
else
    tuned_sizes="128 256 512 1024 2048 4096"
fi

for n in $tuned_sizes
do
    run_config tuned "$n" "$best_blocks" "$best_threads"
done

echo "All experiments completed"

date
cat "$results"
