#!/bin/bash
# Accuracy of a roundtrip run against its original at one bulk file, on one compute node.
#   sbatch publication/run_accuracy.sh RECONNECTION/reconnection_original RECONNECTION/reconnection_roundtrip [--file N --x-stride 20 ...]
#SBATCH --time=01:00:00
#SBATCH --job-name=herm_acc
#SBATCH --partition=turso
#SBATCH --constraint=c
#SBATCH -M turso
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 32
#SBATCH --mem-per-cpu=4000M
#SBATCH --output=plots/metrics/slurm-%j.out

source /etc/profile.d/modules.sh
module load Python/3.12.16
cd $SLURM_SUBMIT_DIR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 publication/accuracy.py --orig $1 --rt $2 --nproc $SLURM_CPUS_PER_TASK "${@:3}"
