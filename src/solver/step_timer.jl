# ---------------------------------------------------------------------------- #
#                                  Step timer                                  #
# ---------------------------------------------------------------------------- #
# step! is written once and takes a timer. It works like a stopwatch with laps:
#
#   start_step!(timer)            start of the step
#   lap!(timer, :g2p2g)           everything since the last lap belongs to :g2p2g
#   ...
#   finish_step!(timer, model, dt)
#
# The laps have no gaps, so the phases of a step always add up to its duration.
#
#   NoTimer    (default) all calls are empty and compile away
#   StepTimer  stores one StepRecord per step (used by benchmark_solve!)
# ---------------------------------------------------------------------------- #
abstract type AbstractStepTimer end

"""
    NoTimer()

No measurement (default of `step!` and `solve!`), no run time cost.
"""
struct NoTimer <: AbstractStepTimer end

@inline start_step!(::NoTimer) = nothing
@inline lap!(::NoTimer, phase::Symbol) = nothing
@inline finish_step!(::NoTimer, model, dt) = nothing
@inline record_export!(::NoTimer, seconds) = nothing


"""Phases of a time step in the order of `step!` (`:contact` is the sum of both stages)."""
const STEP_PHASES = (:g2p2g, :mixing_loss, :external_forces, :courant, :contact,
                     :grid_kick, :boundary_conditions, :particle_sort, :grid_reset)
const N_PHASES = length(STEP_PHASES)

"""Measurements of one time step. Times in ns; GC time is part of the phase it occurred in."""
struct StepRecord
    t::Float64                          # simulation time after the step
    dt::Float64
    phase_ns::NTuple{N_PHASES, Int64}   # order of STEP_PHASES
    gc_ns::Int64
    alloc_bytes::Int64                  # host allocations
    active_nodes::Int                   # grid nodes of all fields (SparseGrid: active tiles only)
end

step_ns(r::StepRecord) = sum(r.phase_ns)

"""
    StepTimer(backend)

Records every step. Each lap synchronizes `backend` first: GPU work is launched
asynchronously and would otherwise be booked in a later phase.
"""
mutable struct StepTimer{B} <: AbstractStepTimer
    const backend::B
    const phase_ns::Vector{Int64}       # laps of the running step
    const records::Vector{StepRecord}
    last_ns::UInt64                     # time of the last lap
    gc_start::Base.GC_Num
    export_s::Float64
    n_exports::Int
end
StepTimer(backend) = StepTimer(backend, zeros(Int64, N_PHASES), StepRecord[], UInt64(0), Base.gc_num(), 0.0, 0)

function start_step!(timer::StepTimer)
    KernelAbstractions.synchronize(timer.backend)
    fill!(timer.phase_ns, 0)
    timer.gc_start = Base.gc_num()
    timer.last_ns  = time_ns()
    return nothing
end

function lap!(timer::StepTimer, phase::Symbol)
    KernelAbstractions.synchronize(timer.backend)
    now = time_ns()
    timer.phase_ns[findfirst(==(phase), STEP_PHASES)::Int] += now - timer.last_ns
    timer.last_ns = now
    return nothing
end

function finish_step!(timer::StepTimer, model::MPMModel, dt)
    gc = Base.GC_Diff(Base.gc_num(), timer.gc_start)
    push!(timer.records, StepRecord(model.t, dt, ntuple(i -> timer.phase_ns[i], Val(N_PHASES)),
                                    gc.total_time, gc.allocd, active_nodes(model.grid)))
    return nothing
end

function record_export!(timer::StepTimer, seconds)
    timer.export_s  += seconds
    timer.n_exports += 1
    return nothing
end

"""Number of grid nodes the node kernels run over (MultiFieldGrid: sum of all fields)."""
active_nodes(grid::SingleFieldGrid) = prod(node_range(grid))
active_nodes(grid::MultiFieldGrid)  = sum(active_nodes, grid.fields)