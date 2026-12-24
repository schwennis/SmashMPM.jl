# ---------------------------------------------------------------------------- #
#                               Benchmark solve                                #
# ---------------------------------------------------------------------------- #
# benchmark_solve! runs the normal solve! with a StepTimer and evaluates the
# records. It measures a real run (moving particles, changing tiles, contact),
# in contrast to benchmarks/, which times single functions on a fixed state.

"""
    SolveStatistics

Result of `benchmark_solve!`. `show` prints the summary, `write_statistics`
writes the raw data of every step.

- `records`      one `StepRecord` per step, including the warmup steps
- `warmup`       number of first steps that the summary leaves out (compilation)
- `wall_s`       wall time of the whole `solve!`
- `export_s`, `n_exports`  time and number of the outputs
- `n_particles`, `dt_max`, `label`  description of the run
"""
struct SolveStatistics
    records::Vector{StepRecord}
    warmup::Int
    wall_s::Float64
    export_s::Float64
    n_exports::Int
    n_particles::Int
    dt_max::Float64
    label::String
end

"""Records without the warmup steps."""
measured_steps(stats::SolveStatistics) = @view stats.records[stats.warmup+1:end]

"""
    benchmark_solve!(model, exporter = NoExporter(); max_steps = typemax(Int), warmup = 5) -> SolveStatistics

Runs `solve!` and measures every step: duration of each phase (G2P2G, contact,
boundary conditions, ...), throughput, allocations, GC and grid size. The physics
is identical to `solve!`; the model is advanced to `t_max` or by `max_steps` steps.

The first `warmup` steps contain the compilation and are left out of the summary.

    stats = benchmark_solve!(model; max_steps = 500)
    write_statistics("steps.csv", stats)
"""
function benchmark_solve!(model::MPMModel, exporter::AbstractExporter = NoExporter();
                          max_steps::Integer = typemax(Int), warmup::Integer = 5)
    warmup >= 0 || throw(ArgumentError("warmup must be >= 0, got $warmup"))
    timer  = StepTimer(model.backend)
    wall_s = @elapsed solve!(model, exporter; timer, max_steps)

    n = length(timer.records)
    n > 0 || error("benchmark_solve!: no step was made (t = $(model.t), t_max = $(model.t_max), max_steps = $max_steps)")
    if n <= warmup
        @warn "Only $n steps, but warmup = $warmup: the summary includes the compilation."
        warmup = 0
    end

    label = string(nameof(typeof(model.backend)), ", ", Threads.nthreads(), " threads, ", grid_label(model.grid), ", ",
                   nameof(typeof(model.transfer)), ", ", typeof(model.t))
    return SolveStatistics(timer.records, warmup, wall_s, timer.export_s, timer.n_exports,
                           sum(ps -> length(ps.particles), model.particle_sets), model.dt_max, label)
end

grid_label(grid::SingleFieldGrid) = string(nameof(typeof(grid)))
grid_label(grid::MultiFieldGrid)  = "$(n_fields(grid)) x $(grid_label(first(grid.fields)))"


# ---------------------------------------------------------------------------- #
#                                    Output                                    #
# ---------------------------------------------------------------------------- #
# nearest-rank quantile of sorted data
_quantile(sorted, q) = sorted[clamp(ceil(Int, q * length(sorted)), 1, length(sorted))]
_median(x) = _quantile(sort(x), 0.5)

_format_ns(ns) = format_sim_time(ns * 1e-9)

function Base.show(io::IO, ::MIME"text/plain", stats::SolveStatistics)
    records  = measured_steps(stats)
    n        = length(records)
    step_t   = step_ns.(records)
    total    = sum(step_t)                      # ns in all measured steps
    line     = "-"^76

    println(io, "SolveStatistics: ", stats.label)
    println(io, "  ", stats.n_particles, " particles, ", n, " steps measured (+ ", stats.warmup, " warmup)")

    println(io, line)
    @printf(io, "%-20s %8s %11s %11s %11s %11s\n", "phase", "share", "mean", "median", "p95", "max")
    println(io, line)
    function row(name, x)
        s = sort(x)
        @printf(io, "%-20s %6.2f %% %11s %11s %11s %11s\n", name, 100 * sum(x) / total, _format_ns(sum(x) / n),
                _format_ns(_quantile(s, 0.5)), _format_ns(_quantile(s, 0.95)), _format_ns(last(s)))
    end
    foreach(((i, name),) -> row(name, [r.phase_ns[i] for r in records]), enumerate(STEP_PHASES))
    println(io, line)
    row("step", step_t)
    println(io, line)

    # typical step: medians, so single slow steps do not distort it
    med = _median(step_t)
    @printf(io, "%-20s %.4g M particle updates/s (step), %.4g ns per particle (g2p2g), medians\n", "throughput",
            1e3 * stats.n_particles / med, _median([r.phase_ns[1] for r in records]) / stats.n_particles)

    # Slow single steps, e.g. kernel compilation for a new number of tiles or a growing
    # tile pool. They are real run time, but dominate shares and means of a short run.
    outliers = filter(>(3 * med), step_t)
    @printf(io, "%-20s %d steps > 3 x median, %.1f %% of the step time; slowest: step %d\n", "outliers",
            length(outliers), 100 * sum(outliers; init = 0) / total, stats.warmup + argmax(step_t))

    # drift: particles lose their memory order, tiles and contacts change
    q = cld(n, 4)
    first_q, last_q = _median(step_t[1:q]), _median(step_t[end-q+1:end])
    @printf(io, "%-20s %s -> %s (median step, first -> last quarter, %+.1f %%)\n", "trend",
            _format_ns(first_q), _format_ns(last_q), 100 * (last_q / first_q - 1))

    dts = [r.dt for r in records]
    @printf(io, "%-20s %s / %s / %s (min / median / max), %.0f %% at dt_max\n", "dt",
            format_sim_time(minimum(dts)), format_sim_time(_median(dts)), format_sim_time(maximum(dts)),
            100 * count(==(stats.dt_max), dts) / n)

    nodes = [r.active_nodes for r in records]
    @printf(io, "%-20s %d -> %d (max %d), %.2f particles per node\n", "active grid nodes",
            first(nodes), last(nodes), maximum(nodes), stats.n_particles * n / sum(nodes))
    @printf(io, "%-20s %s per step, GC %.2f %% of the step time\n", "host allocations",
            Base.format_bytes(round(Int, sum(r -> r.alloc_bytes, records) / n)), 100 * sum(r -> r.gc_ns, records) / total)

    warmup_s = sum(step_ns, @view(stats.records[1:stats.warmup]); init = 0) * 1e-9
    steps_s  = total * 1e-9
    @printf(io, "%-20s %s = steps %s + warmup %s + %d exports %s + rest %s", "wall time",
            format_sim_time(stats.wall_s), format_sim_time(steps_s), format_sim_time(warmup_s), stats.n_exports,
            format_sim_time(stats.export_s), format_sim_time(max(stats.wall_s - steps_s - warmup_s - stats.export_s, 0.0)))
end

"""
    write_statistics(filename, stats::SolveStatistics) -> filename

Writes one CSV line per step (all steps, `warmup` marks the ones that are not in the summary).
"""
function write_statistics(filename::AbstractString, stats::SolveStatistics)
    open(filename, "w") do io
        println(io, join(("step", "warmup", "t_s", "dt_s", "step_ns", string.(STEP_PHASES, "_ns")...,
                          "gc_ns", "alloc_bytes", "active_nodes"), ","))
        for (step, r) in enumerate(stats.records)
            println(io, join((step, step <= stats.warmup, r.t, r.dt, step_ns(r), r.phase_ns...,
                              r.gc_ns, r.alloc_bytes, r.active_nodes), ","))
        end
    end
    return filename
end