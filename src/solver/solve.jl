using Printf

"""
    format_eta(seconds) -> String

Formats duration into a string containing dd:hh:mm or hh:mm depending on the duration.
"""
function format_eta(seconds::Real)
    (isfinite(seconds) && seconds >= 0) || return "--:--"
    total_minutes = round(Int, seconds / 60)
    days, rem_minutes = divrem(total_minutes, 24 * 60)
    hours, minutes = divrem(rem_minutes, 60)
    return days > 0 ? @sprintf("%d:%02d:%02d", days, hours, minutes) :
                      @sprintf("%02d:%02d", hours, minutes)
end


# (unit, seconds per unit, upper limit in this unit before switching to the next one)
const _SIM_TIME_UNITS = (("ps", 1e-12, 1000.0), ("ns", 1e-9, 1000.0), ("µs", 1e-6, 1000.0),
                         ("ms", 1e-3, 1000.0), ("s", 1.0, 60.0), ("min", 60.0, 60.0),
                         ("h", 3600.0, 24.0), ("d", 86400.0, Inf))

"""
    format_sim_time(t; digits=4) -> String

Simulation time in seconds as a readable string with an adaptive unit and `digits`
significant digits, e.g. `"12.35 µs"`, `"3.5 ms"`, `"42.17 s"`, `"7.5 min"`, `"2.25 h"`, `"3.1 d"`.
"""
function format_sim_time(t::Real; digits::Int=4)
    isfinite(t) || return string(t)
    iszero(t) && return "0 s"
    a = abs(float(t))
    for (i, (unit, scale, limit)) in enumerate(_SIM_TIME_UNITS)
        v = round(a / scale; sigdigits=digits)
        # first unit in which the (rounded) value stays below its limit; tiny values stay in ps
        if v < limit || i == length(_SIM_TIME_UNITS)
            num = v >= 10.0^digits ? @sprintf("%.0f", v) : string(Float64(v))
            num = endswith(num, ".0") ? num[1:end-2] : num
            return (t < 0 ? "-" : "") * num * " " * unit
        end
    end
end


"""
    next_stop(t, Δ, t_max) -> t_stop

Smallest stop time `k * Δ > t` (k integer), at most `t_max`. `Δ <= 0`: only `t_max`.
Every stop is ONE product k * Δ, never a sum of intervals, so it carries no accumulated
rounding error. floor(t/Δ) can be off by one through rounding: corrected in both directions.
A stop within a few ulp of `t_max` IS `t_max`: otherwise k * Δ = t_max - 1 ulp would cause an
extra step with dt ≈ 1 ulp and a second export of the same state.
"""
function next_stop(t::T, Δ::T, t_max::T) where {T}
    Δ > zero(T) || return t_max
    k = floor(t / Δ)
    while k * Δ <= t
        k += one(T)
    end
    while k > one(T) && (k - one(T)) * Δ > t
        k -= one(T)
    end
    t_stop = k * Δ
    return t_max - t_stop <= 4 * eps(t_max) ? t_max : t_stop
end


"""
    step!(model, Δ = 0, timer = NoTimer()) -> dt

One time step with the already known `dt = model.dt_previous`. The step size of the
*following* step is limited such that it does not cross the next stop time (multiples of
`Δ`, e.g. the export interval, and `t_max`). Returns the `dt` that was used.
`timer` measures the phases of the step (src/solver/step_timer.jl).
"""
function step!(model::MPMModel, Δ = zero(typeof(model.t)), timer::AbstractStepTimer = NoTimer())
    T = typeof(model.t)
    Δ = T(Δ)
    start_step!(timer)

    # dt was chosen at the end of the previous step with the same Δ: it ends at the
    # latest on this stop
    dt = model.dt_previous
    t_stop = next_stop(model.t, Δ, model.t_max)

    # G2P2G step, reads from state read and writes to state_write
    g2p2g!(model, dt)
    lap!(timer, :g2p2g)

    # Heat bookkeeping: P2G mixing loss per node, before forces enter the momentum
    mixing_loss!(model.transfer, model.grid)
    lap!(timer, :mixing_loss)

    # Apply external forces to the grid
    apply_external_forces!(model.external_force, model.grid, dt)
    lap!(timer, :external_forces)

    # Update simulation time. t + (t_stop - t) can miss t_stop by an ulp: snap onto it,
    # so the stop is hit exactly and the rounding error of the summed dt is reset there.
    t_new = model.t + dt
    model.t = abs(t_new - t_stop) <= 4 * eps(t_stop) ? t_stop : t_new

    # Next dt: Courant step, limited to the next stop. Less than two steps to go: two
    # equal steps instead of a full step plus a tiny remainder. At t_max: rest = 0.
    rest = next_stop(model.t, Δ, model.t_max) - model.t
    dt_c = courant_timestep(model)
    dt_new = rest <= dt_c ? rest : rest < 2 * dt_c ? rest / 2 : dt_c
    lap!(timer, :courant)

    # Contact between the fields of a MultiFieldGrid (src/contact.jl): find the contact nodes
    # (once, the masses do not change until the next P2G), then the impact on the
    # momentum of the P2G, then the contact force on the kicked momentum (before the walls)
    dt_kick = T(0.5)*(dt + dt_new)
    prepare_contact!(model.contact, model.grid, model.particle_sets, model.shapefunction)
    apply_contact!(model.contact, model.grid, model.transfer, BeforeKick())
    lap!(timer, :contact)
    grid_kick!(model.grid, dt_kick)
    lap!(timer, :grid_kick)
    apply_contact!(model.contact, model.grid, model.transfer, AfterKick(dt_kick))
    lap!(timer, :contact)

    # Apply boundary conditions to the new grid (model.t is already its time)
    apply_boundary_condition!(model.boundary_conditions, model.grid, model.t)
    lap!(timer, :boundary_conditions)

    # Morton sort every sort_interval steps. Nothing on the grid refers to a particle index
    # here, and grid_reset! then numbers the new tiles in the order of the sorted particles.
    sort_if_due!(model)
    lap!(timer, :particle_sort)

    # Reset grid for next step, swaps read <-> write and rebuilds tile maps
    grid_reset!(model.grid, model.particle_sets, model.shapefunction)
    lap!(timer, :grid_reset)

    model.dt_previous = dt_new
    finish_step!(timer, model, dt)

    return dt
end



"""
    solve!(model, exporter = NoExporter(); timer = NoTimer(), max_steps = typemax(Int))

Runs the model up to `model.t_max`. The exporter writes the start, every
`exporter.interval` and t_max; the export times are stops of the time stepping
(hit exactly). `AsyncExporter(exporter)` writes in the background.
Stops early after `max_steps` steps. `timer` measures the steps and
exports, see `benchmark_solve!`.
"""
function solve!(model::MPMModel, exporter::AbstractExporter = NoExporter();
                timer::AbstractStepTimer = NoTimer(), max_steps::Integer = typemax(Int))
    T = typeof(model.t)
    exporting = !(exporter isa NoExporter)

    # export times k * Δ are stops of the time stepping (Δ = 0: only t_max)
    Δ = T(export_interval(exporter))

    # The first dt comes from build_mpm_model and is already in the half kick, so it must
    # not be shortened here. It only crosses the first export if dt > Δ (dt_max <= Δ avoids that).
    exporting && model.t + model.dt_previous > next_stop(model.t, Δ, model.t_max) &&
        @warn "First time step is longer than the export interval, the first export is missed. Set dt_max <= interval."

    t_start = model.t
    step = 0

    try
        if exporting
            record_export!(timer, @elapsed write_output(exporter, model, step, model.t))
            println("Exported initial state at time $(format_sim_time(model.t)) (step $step).")
        end

        real_time_start = time()
        while model.t < model.t_max && step < max_steps
            dt = step!(model, Δ, timer)
            step += 1

            # step! snaps the time exactly onto the stops, so no tolerance is needed. >= is the
            # exact complement of the loop condition: the last state is always exported, once.
            on_export = model.t >= model.t_max || (Δ > zero(T) && model.t == round(model.t / Δ) * Δ)

            if exporting && on_export
                elapsed_real_time = time() - real_time_start
                eta_seconds = elapsed_real_time / (model.t - t_start) * (model.t_max - model.t)

                record_export!(timer, @elapsed write_output(exporter, model, step, model.t))
                println("Exported output at time $(format_sim_time(model.t)) (step $step, current dt: $(format_sim_time(dt))). eta: $(format_eta(eta_seconds))")
                flush(stdout)
            end
        end
    finally
        finish_output(exporter)         # AsyncExporter: the last file is complete, also after an error
    end

    return model
end