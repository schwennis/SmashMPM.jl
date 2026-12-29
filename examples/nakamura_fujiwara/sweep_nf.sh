#!/bin/bash

#SBATCH --job-name=nf_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a30:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# Parameter sweep of nakamura_fujiwara.jl as a Slurm job array, one GPU job per combination.
# Start with bash on the login node, NOT with sbatch: the script submits itself.
#
# A variable with several values is swept, one with a single value is fixed,
# unset variables use the defaults of the Julia script:
#   WEIBULL_M="8.0 8.5 9.0" WEIBULL_K="1e30 1e35"        bash sweep_nf.sh
#   WEIBULL_K=6e34 DX="1.2e-3 1.0e-3 0.8e-3"             bash sweep_nf.sh --time=06:00:00
#   WEIBULL_M="8.5 16" PHI="8.1 8.2 8.35 8.5 8.6" SEED="0 1 2" bash sweep_nf.sh   (k from phi and m)
#   WEIBULL_M=8.5 WEIBULL_K=6e34 DELAY_A="5 10 20" TAU_C="1e-6 1.45e-6 2e-6" bash sweep_nf.sh
#
#   WEIBULL_M=8.5 PHI=8.3 VISC_LIN="0.06 0.3 0.5"        bash sweep_nf.sh   (artificial viscosity)
#   WEIBULL_M=8.5 PHI=8.3 SPLIT="true false" DUST="true false" bash sweep_nf.sh
# All variables are listed in PARAMS below.
#
# Arguments of the script (--time, --mem, ...) are passed on to sbatch.
#
# Further options:
#   DRY_RUN=true      only list the runs, submit nothing
#   FORCE=true        also repeat runs that are already finished
#   MAX_PARALLEL=4    number of jobs running at the same time
#   OUTPUT_ROOT=...   parent directory of the sweeps (default: output)
#   EVAL_TIME=30e-6   time of the analysis, EVAL_ALL=true: slice plots of all outputs
#
#   PLOT_ARGS="..."   other sbatch options for the plot job, e.g. "--partition=cpu --gres=none"
#
# After the last run, plot_sweep.jl draws the cross-sections and the grid plots.
# If PHI is swept, calibrate_phi.jl then finds the phi (and k) with the measured core mass.
# If all runs are finished already, the same command only repeats these plots.
#
# Output: $OUTPUT_ROOT/nf_sweep_<swept>_<fixed>/<values of the run>/
#   e.g.  output/nf_sweep_m-k_BA95/m8.5_k1e35/
#         output/nf_sweep_m-k_BA95/grid_damage.png, grid_core.png, core_summary.csv

set -euo pipefail

SCRIPT=nakamura_fujiwara.jl
ANALYSIS=analyze_fragments.jl
PLOT=plot_sweep.jl
CALIBRATION=calibrate_phi.jl
PROJECT=/home/tu/tu_tu/tu_zxoxz35/smashmpm-workspace/working_dir/SmashMPM.jl/examples

# <variable>:<argument of the Julia script>:<label in directory names, may be empty>
PARAMS=(
    DAMAGE:damage:
    WEIBULL_M:weibull_m:m
    WEIBULL_K:weibull_k:k
    PHI:phi:phi
    DELAY_A:delay_a:a
    TAU_C:tau_c:tauc
    LAG:lag:lag
    LAG_TAU:lag_tau:lagtau
    STRETCH:stretch:stretch
    MIN_CELLS:min_cells:mincells
    CG_FACTOR:cg_factor:cg
    RS_FACTOR:rs_factor:rs
    N_TOT:n_tot:ntot
    YIELD:yield:Y
    VISC_LIN:visc_lin:vlin
    VISC_QUAD:visc_quad:vquad
    DX:dx:dx
    PPC_1D:ppc_1d:ppc
    CFL:cfl:cfl
    TRANSFER:transfer:
    HEATING:heating:heating
    VELOCITY:velocity:v
    IMPACT_ANGLE:impact_angle:angle
    NYLON_M:nylon_m:nylonm
    NYLON_K:nylon_k:nylonk
    FRACTURE_CONTACT:fracture_contact:contact
    SPLIT:split:split
    DUST:dust:dust
    D_SPLIT:D_split:Dsplit
    MU_BODY:mu_body:mubody
    MU_CRACK:mu_crack:mucrack
    MU_DUST:mu_dust:mudust
    SEED:seed:seed
    T_AFTER:t_after:t
    DT_EXPORT:dt_export:dtexp
    BACKEND:backend:
)

die() { echo "Error: $*" >&2; exit 1; }


# ---------------------------------------------------------------------------- #
#               Worker: one array task = one simulation + analysis             #
# ---------------------------------------------------------------------------- #
if [[ "${1:-}" == "--worker" ]]; then
    SWEEP_DIR=$2
    RUN_LIST=$3
    THREADS=${SLURM_CPUS_PER_TASK:-1}

    module purge
    module load devel/cuda
    cd "$SLURM_SUBMIT_DIR"

    # Line <task id> of the run list: <run name> TAB <arguments>
    IFS=$'\t' read -r NAME ARG_LINE < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUN_LIST")
    [[ -n "$NAME" ]] || die "no run $SLURM_ARRAY_TASK_ID in $RUN_LIST"
    RUN_DIR=$SWEEP_DIR/$NAME
    read -ra ARGS <<< "$ARG_LINE"
    ARGS+=(--output_dir "$RUN_DIR")

    EVAL_ARGS=(--dir "$RUN_DIR")
    [[ -n "${EVAL_TIME:-}" ]] && EVAL_ARGS+=(--time "$EVAL_TIME")
    [[ "${EVAL_ALL:-false}" == "true" ]] && EVAL_ARGS+=(--all)

    # Remains of an aborted run must not end up in the analysis
    rm -f "$RUN_DIR/DONE" "$RUN_DIR"/nf_*.h5

    echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), $(date)"
    echo "Run: $NAME"
    echo "Command: julia -t $THREADS --project=$PROJECT $SCRIPT ${ARGS[*]}"
    echo
    srun julia -t "$THREADS" --project="$PROJECT" "$SCRIPT" "${ARGS[@]}"

    echo
    echo "Analysis: $ANALYSIS ${EVAL_ARGS[*]}  ($(date))"
    echo
    srun julia -t "$THREADS" --project="$PROJECT" "$ANALYSIS" "${EVAL_ARGS[@]}" | tee "$RUN_DIR/analysis.txt"

    touch "$RUN_DIR/DONE"
    exit 0
fi


# ---------------------------------------------------------------------------- #
#                   Plot job: runs once after all array tasks                  #
# ---------------------------------------------------------------------------- #
if [[ "${1:-}" == "--plot" ]]; then
    module purge
    module load devel/cuda
    cd "$SLURM_SUBMIT_DIR"

    PLOT_CMD=(julia --project="$PROJECT" "$PLOT" --dir "$2")
    [[ -n "${EVAL_TIME:-}" ]] && PLOT_CMD+=(--time "$EVAL_TIME")
    echo "Command: ${PLOT_CMD[*]}"
    srun "${PLOT_CMD[@]}"
    if grep -qx phi "$2/sweep_vars.txt"; then
        srun julia --project="$PROJECT" "$CALIBRATION" --dir "$2" | tee "$2/calibration.txt"
    fi
    exit 0
fi


# ---------------------------------------------------------------------------- #
#                  Login node: build the combinations and submit               #
# ---------------------------------------------------------------------------- #
# Slurm runs a copy called slurm_script
[[ "$(basename "$0")" != slurm_script ]] || die "start with 'bash sweep_nf.sh', not with sbatch"

cd "$(dirname "${BASH_SOURCE[0]}")"
SELF=$(basename "${BASH_SOURCE[0]}")
[[ -f "$SCRIPT" ]]   || die "simulation script not found: $PWD/$SCRIPT"
[[ -f "$ANALYSIS" ]] || die "analysis script not found: $PWD/$ANALYSIS"
[[ -f "$PLOT" ]]     || die "plot script not found: $PWD/$PLOT"

is_swept() { [[ "${!1:-}" =~ [^[:space:]][[:space:]]+[^[:space:]] ]]; }

if [[ -n "${PHI:-}" ]]; then
    [[ -z "${WEIBULL_K:-}" ]] || die "set either PHI or WEIBULL_K, k follows from PHI and WEIBULL_M"
    [[ -f "$CALIBRATION" ]]   || die "calibration script not found: $PWD/$CALIBRATION"
fi

# These would give identical runs. BA95 is the default of the Julia script.
if [[ "${DAMAGE:-BA95}" != *BA95* ]] && { is_swept TAU_C || is_swept DELAY_A || is_swept MIN_CELLS; }; then
    die "TAU_C, DELAY_A and MIN_CELLS only act with DAMAGE=BA95"
fi
if [[ "${DAMAGE:-BA95}" != *BA94* && "${DAMAGE:-BA95}" != *YAN* ]] && { is_swept LAG || is_swept LAG_TAU; }; then
    die "LAG and LAG_TAU only act with DAMAGE=BA94 or YAN"
fi
if [[ "${DAMAGE:-BA95}" != *BA94* ]] && is_swept STRETCH; then
    die "STRETCH only acts with DAMAGE=BA94"
fi
if [[ "${DAMAGE:-BA95}" != *YAN* ]] && is_swept N_TOT; then
    die "N_TOT only acts with DAMAGE=YAN"
fi
[[ -z "${LAG:-}" || -z "${LAG_TAU:-}" ]] || die "set either LAG or LAG_TAU"

# m + 8.5 -> m8.5, split + false -> split-false, "" + BA95 -> BA95
tag() {
    if [[ -n "$1" && "$2" =~ ^[A-Za-z] ]]; then echo "$1-$2"; else echo "$1$2"; fi
}

# Cartesian product: every parameter extends all combinations found so far
NAMES=("")
ARG_LINES=("")
SWEPT=""
SWEPT_ARGS=()
FIXED=""
for entry in "${PARAMS[@]}"; do
    IFS=: read -r var arg label <<< "$entry"
    read -ra values <<< "${!var:-}"
    (( ${#values[@]} > 0 )) || continue
    grep -q "\"--$arg\"" "$SCRIPT" || die "$var is set, but $SCRIPT has no argument --$arg"

    new_names=()
    new_lines=()
    for i in "${!NAMES[@]}"; do
        for value in "${values[@]}"; do
            [[ "$value" =~ ^[A-Za-z0-9.+-]+$ ]] || die "invalid value '$value' in $var (separate values by spaces)"
            if (( ${#values[@]} > 1 )); then
                new_names+=("${NAMES[i]:+${NAMES[i]}_}$(tag "$label" "$value")")
            else
                new_names+=("${NAMES[i]}")
            fi
            case "$arg:$value" in
                heating:true)  new_lines+=("${ARG_LINES[i]} --heating") ;;   # flag without value
                heating:false) new_lines+=("${ARG_LINES[i]}") ;;
                heating:*)     die "HEATING must be true or false" ;;
                *)             new_lines+=("${ARG_LINES[i]} --$arg $value") ;;
            esac
        done
    done
    NAMES=("${new_names[@]}")
    ARG_LINES=("${new_lines[@]}")

    if (( ${#values[@]} > 1 )); then
        SWEPT+="${SWEPT:+-}${label:-$arg}"
        SWEPT_ARGS+=("$arg")
    else
        FIXED+="_$(tag "$label" "${values[0]}")"
    fi
done
[[ -n "$SWEPT" ]] || die "no variable with several values, e.g. WEIBULL_M=\"8.0 8.5 9.0\""
DUPLICATES=$(printf '%s\n' "${NAMES[@]}" | sort | uniq -d)
[[ -z "$DUPLICATES" ]] || die "a value is given twice"

SWEEP_DIR=${OUTPUT_ROOT:-output}/nf_sweep_$SWEPT$FIXED

# Finished runs and runs that are still in the queue are left out, so the same
# command repeats failed runs, and longer value lists extend a sweep.
QUEUE=$(squeue -h -r -u "$(id -un)" -o %i 2>/dev/null || true)
TODO=()
WAIT_FOR=()   # jobs the plot has to wait for
echo "Sweep: $SWEEP_DIR"
for i in "${!NAMES[@]}"; do
    run_dir=$SWEEP_DIR/${NAMES[i]}
    state=submit
    if [[ -f "$run_dir/job_id" ]] && grep -qxF "$(< "$run_dir/job_id")" <<< "$QUEUE"; then
        state=queued
        job=$(< "$run_dir/job_id")
        WAIT_FOR+=("${job%_*}")
    elif [[ -f "$run_dir/DONE" && "${FORCE:-false}" != "true" ]]; then
        state=finished
    else
        TODO+=("$i")
    fi
    printf '  %-9s %-28s%s\n' "$state" "${NAMES[i]}" "${ARG_LINES[i]}"
done
echo "${#TODO[@]} of ${#NAMES[@]} runs to submit"

[[ "${DRY_RUN:-false}" != "true" ]] || exit 0
mkdir -p "$SWEEP_DIR/logs"
printf '%s\n' "${SWEPT_ARGS[@]}" > "$SWEEP_DIR/sweep_vars.txt"   # axes of the grid plot

if (( ${#TODO[@]} > 0 )); then
    RUN_LIST=$(mktemp "$SWEEP_DIR/logs/runs_$(date +%Y%m%d-%H%M%S)_XXXX")
    for i in "${TODO[@]}"; do
        mkdir -p "$SWEEP_DIR/${NAMES[i]}"
        printf '%s\t%s\n' "${NAMES[i]}" "${ARG_LINES[i]# }" >> "$RUN_LIST"
    done

    JOB=$(sbatch --parsable --array="1-${#TODO[@]}%${MAX_PARALLEL:-4}" \
                 --output="$SWEEP_DIR/logs/%A_%a.out" --error="$SWEEP_DIR/logs/%A_%a.out" \
                 "$@" "$SELF" --worker "$SWEEP_DIR" "$RUN_LIST")
    JOB=${JOB%%;*}
    WAIT_FOR+=("$JOB")

    task=0
    for i in "${TODO[@]}"; do
        task=$((task + 1))
        echo "${JOB}_$task" > "$SWEEP_DIR/${NAMES[i]}/job_id"
    done
    echo "Submitted as job array $JOB, logs in $SWEEP_DIR/logs"
fi

# afterany: also plot if some of the runs failed. Later options win, so the
# time limit of the runs in "$@" does not apply to the plot.
DEPENDENCY=()
if (( ${#WAIT_FOR[@]} > 0 )); then
    ids=$(printf '%s\n' "${WAIT_FOR[@]}" | sort -u | paste -sd:)
    DEPENDENCY=(--dependency="afterany:$ids")
fi
read -ra EXTRA <<< "${PLOT_ARGS:-}"
PLOT_JOB=$(sbatch --parsable "$@" --job-name=nf_sweep_plot --time=00:30:00 "${EXTRA[@]}" "${DEPENDENCY[@]}" \
                  --output="$SWEEP_DIR/logs/plot_%j.out" --error="$SWEEP_DIR/logs/plot_%j.out" \
                  "$SELF" --plot "$SWEEP_DIR")
echo "Submitted plot job ${PLOT_JOB%%;*}, plots in $SWEEP_DIR"