# ---------------------------------------------------------------------------- #
#                                   Exporters                                  #
# ---------------------------------------------------------------------------- #
# An exporter writes the model every `interval` of simulation time (its field
# `interval`); `solve!(model, exporter)` makes the export times stops of the time
# stepping. Interface:
#   write_output(exporter, model, step, time = model.t)
#   export_interval(exporter)       (default: exporter.interval)
#   finish_output(exporter)         (default: nothing)
# write_output may only read its arguments: with AsyncExporter it runs in a
# background task on a copy of the model.
abstract type AbstractExporter end

"""Time between two outputs (0: no output)."""
export_interval(exporter::AbstractExporter) = exporter.interval

"""Called once at the end of `solve!` (also after an error), e.g. to wait for or close files."""
finish_output(::AbstractExporter) = nothing

"""
    NoExporter()

No output (the default of `solve!`).
"""
struct NoExporter <: AbstractExporter end
export_interval(::NoExporter) = false        # type neutral 0
write_output(::NoExporter, model::MPMModel, step::Int, time::Real = model.t) = nothing

# ---------------------------------------------------------------------------- #
#                        Device-to-Host Transfer Helpers                       #
# ---------------------------------------------------------------------------- #

function _to_cpu_particles(particles)
    return StructArray{eltype(particles)}((
        id             = Array(particles.id),
        pos            = StructArray{eltype(particles.pos)}((
            x = Array(particles.pos.x),
            y = Array(particles.pos.y),
            z = Array(particles.pos.z),
        )),
        mass            = Array(particles.mass),
        V0              = Array(particles.V0),
        F               = Array(particles.F),
        mat_state       = Array(particles.mat_state),
        wave_speed      = Array(particles.wave_speed),
    ))
end

function _to_cpu_grid_state(state)
    return StructArray{eltype(state)}((
        mass       = Array(state.mass),
        momentum   = StructArray{eltype(state.momentum)}((
            x = Array(state.momentum.x),
            y = Array(state.momentum.y),
            z = Array(state.momentum.z),
        )),
        force      = StructArray{eltype(state.force)}((
            x = Array(state.force.x),
            y = Array(state.force.y),
            z = Array(state.force.z),
        )),
        e_mix      = Array(state.e_mix),
    ))
end




# ---------------------------------------------------------------------------- #
#                            JLD2 Snapshot Exporter                            #
# ---------------------------------------------------------------------------- #

"""
    JLD2Exporter(; interval, output_dir = "output", filename_prefix = "sim_")

Snapshots of the whole model (on the CPU) as JLD2 files every `interval`.
"""
@kwdef struct JLD2Exporter{T} <: AbstractExporter
    interval::T
    output_dir::String = "output"
    filename_prefix::String = "sim_"
end

function write_output(exporter::JLD2Exporter, model::MPMModel, step::Int, time::Real = model.t)
    mkpath(exporter.output_dir)
    padded_idx = Printf.@sprintf("%06d", step)
    output_file = joinpath(exporter.output_dir, "$(exporter.filename_prefix)$(padded_idx).jld2")

    cpu_model = model_to_cpu(model)
    jldsave(output_file; model = cpu_model)
    return output_file
end