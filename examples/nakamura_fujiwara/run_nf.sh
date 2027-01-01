#!/bin/bash

#SBATCH --job-name=nakamura_fujiwara
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/nf_%j.out
#SBATCH --error=logs/nf_%j.out

# Usage (unset variables use the defaults of the script):
#   DX=0.8e-3 DAMAGE=BA94 WEIBULL_M=8.5 sbatch run_nf.sbatch
#   WEIBULL_M=16 PHI=8.35 sbatch run_nf.sbatch           (k follows from phi and m)
#   SPLIT=false DUST=true OUTPUT_DIR=output/nf_nosplit sbatch run_nf.sbatch
#   EVAL_TIME=30e-6 EVAL_ALL=true sbatch run_nf.sbatch   (analysis at 30 µs, slice plots of all outputs)
#
# A complete simulation leaves the file DONE in the output directory (read by plot_sweep.jl).

set -euo pipefail

module purge
module load devel/cuda

SCRIPT=nakamura_fujiwara.jl
ANALYSIS=analyze_fragments.jl
PROJECT=/home/tu/tu_tu/tu_zxoxz35/smashmpm-workspace/working_dir/SmashMPM.jl/examples
THREADS=${SLURM_CPUS_PER_TASK:-1}
RUN_DIR=${OUTPUT_DIR:-output/nakamura_fujiwara}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs "$RUN_DIR"
rm -f "$RUN_DIR/DONE"

[[ -f "$SCRIPT" ]]   || { echo "Simulation script not found: $SCRIPT" >&2; exit 1; }
[[ -f "$ANALYSIS" ]] || { echo "Analysis script not found: $ANALYSIS" >&2; exit 1; }

[[ -z "${LAG:-}${LAG_TAU:-}" ]] || { echo "LAG and LAG_TAU no longer exist, use TAU_C, DELAY_A and MIN_CELLS" >&2; exit 1; }

# Builds the argument list: only variables that are set (and not empty) are passed on
ARGS=()
add_arg() {               # add_arg <variable name> <argument name>
    local value=${!1:-}
    [[ -n "$value" ]] && ARGS+=("--$2" "$value")
    return 0
}
add_arg BACKEND          backend
add_arg DX               dx
add_arg PPC_1D           ppc_1d
add_arg CFL              cfl
add_arg T_AFTER          t_after
add_arg DT_EXPORT        dt_export
add_arg TRANSFER         transfer
add_arg DAMAGE           damage
add_arg WEIBULL_K        weibull_k
add_arg WEIBULL_M        weibull_m
add_arg PHI              phi
add_arg STRETCH          stretch
add_arg TAU_C            tau_c
add_arg DELAY_A          delay_a
add_arg MIN_CELLS        min_cells
add_arg CG_FACTOR        cg_factor
add_arg RS_FACTOR        rs_factor
add_arg N_TOT            n_tot
add_arg NYLON_K          nylon_k
add_arg NYLON_M          nylon_m
add_arg YIELD            yield
add_arg VISC_LIN         visc_lin
add_arg VISC_QUAD        visc_quad
add_arg IMPACT_ANGLE     impact_angle
add_arg VELOCITY         velocity
add_arg FRACTURE_CONTACT fracture_contact
add_arg SPLIT            split
add_arg DUST             dust
add_arg D_SPLIT          D_split
add_arg MU_BODY          mu_body
add_arg MU_CRACK         mu_crack
add_arg MU_DUST          mu_dust
add_arg SEED             seed
add_arg OUTPUT_DIR       output_dir

[[ "${HEATING:-false}" == "true" ]] && ARGS+=(--heating)     # flag without value

# Arguments of the analysis: same output directory, optional time and slice plots of every output
EVAL_ARGS=(--dir "$RUN_DIR")
[[ -n "${EVAL_TIME:-}" ]] && EVAL_ARGS+=(--time "$EVAL_TIME")
[[ "${EVAL_ALL:-false}" == "true" ]] && EVAL_ARGS+=(--all)

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
echo "Julia: $(julia --version), threads: $THREADS, project: ${PROJECT:-<default>}"
echo "Command: julia -t $THREADS --project=$PROJECT $SCRIPT ${ARGS[*]}"
echo

srun julia -t "$THREADS" --project="$PROJECT" "$SCRIPT" "${ARGS[@]}"
touch "$RUN_DIR/DONE"     # only reached if the simulation did not fail (set -e)

echo
echo "Analysis: julia --project=$PROJECT $ANALYSIS ${EVAL_ARGS[*]}  ($(date))"
echo
srun julia -t "$THREADS" --project="$PROJECT" "$ANALYSIS" "${EVAL_ARGS[@]}"