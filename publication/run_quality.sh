#!/bin/bash
# Reconstruction quality of a spectra-only run against its original, on one compute node.
#   sbatch publication/run_quality.sh TSI/two_stream_original TSI/two_stream_hermite_spectra [extra args]
#SBATCH --time=02:00:00
#SBATCH --job-name=herm_qual
#SBATCH --partition=turso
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
python3 publication/reconstruction_quality.py --orig $1 --spectra $2 --nproc $SLURM_CPUS_PER_TASK "${@:3}"
