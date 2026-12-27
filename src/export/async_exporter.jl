# ---------------------------------------------------------------------------- #
#                                Async Exporter                                #
# ---------------------------------------------------------------------------- #
# Wraps any exporter and runs its write_output in a background task:
#
#   solver   step step | snapshot | step step step step | (wait) snapshot | ...
#   task                          | write_output(...)          |          | write_output(...)
#
# The task only sees its own copy of the model (model_snapshot), so the solver may
# go on at once. At most ONE output is in the background: the memory is bounded by
# one extra model, the outputs are written in order and never at the same time, so
# the wrapped exporter does not have to be thread-safe.

"""
    AsyncExporter(exporter)

Runs `write_output` of any other exporter in the background, while the solver
continues. Needs one more copy of the model in host memory and more than one
thread (`julia -t auto`).

    solve!(model, AsyncExporter(HDF5Exporter(interval = 1e-7)))

`write_output` returns the `Task` of the output, `fetch(task)` its result (e.g. the
file name). If the previous output is not finished yet, it waits for it first. An
error of the background task is thrown by the next `write_output` or by
`finish_output`. `solve!` calls `finish_output` at the end; in a loop of your own
call it after the last output, otherwise the last file can be incomplete.
"""
mutable struct AsyncExporter{E <: AbstractExporter} <: AbstractExporter
    const exporter::E
    task::Union{Task, Nothing}          # output in the background, nothing: none
end
AsyncExporter(exporter::AbstractExporter) = AsyncExporter(exporter, nothing)
AsyncExporter(exporter::NoExporter) = exporter      # no output: nothing to copy

export_interval(async::AsyncExporter) = export_interval(async.exporter)

function write_output(async::AsyncExporter, model::MPMModel, step::Int, time::Real = model.t)
    _wait_output!(async)                # before the copy: never more than one snapshot
    async.task = _spawn_output(async.exporter, model_snapshot(model), step, time)
    return async.task
end

function finish_output(async::AsyncExporter)
    try
        _wait_output!(async)
    finally
        finish_output(async.exporter)   # also after a failed output
    end
    return nothing
end

# Own function: the task captures only these arguments, not the model of the solver
_spawn_output(exporter, snapshot, step, time) =
    Threads.@spawn write_output(exporter, snapshot, step, time)

"Waits for the output in the background and throws its error, if there was one."
function _wait_output!(async::AsyncExporter)
    task = async.task
    isnothing(task) && return nothing
    wait(task; throw = false)
    async.task = nothing                # frees the snapshot, an error is thrown only once
    fetch(task)
    return nothing
end