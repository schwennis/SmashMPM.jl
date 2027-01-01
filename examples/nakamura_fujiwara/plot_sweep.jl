# Comparison of the runs of sweep_nf.sh: cross-section of every run and grid plots
# over the swept parameters, with mass and velocity of the core (largest fragment).
#
#   julia --project=examples plot_sweep.jl --dir output/nf_sweep_m-phi-seed --time 50e-6
#
# Output:
#   <run>/plots/cross_section.png    damage and fragments of one run
#   grid_damage.png, grid_core.png   all runs, one panel per combination
#   core_summary.csv                 the numbers of the panels
 
include(joinpath(@__DIR__, "analyze_fragments.jl"))   # read_set, friends_of_friends, ...
 
function read_sweep_args()
    s = ArgParseSettings(description = "Grid plots of a parameter sweep")
    @add_arg_table! s begin
        "--dir";         arg_type = String;  required = true; help = "directory of the sweep"
        "--time";        arg_type = Float64; default = Inf;   help = "time after impact (s), default: last output"
        "--D_full";      arg_type = Float64; default = 0.99;  help = "particles with D >= D_full belong to no fragment"
        "--link_factor"; arg_type = Float64; default = 0.5;   help = "linking length / (1.5 dx)"
        "--half_width";  arg_type = Float64; default = 4.0;   help = "half width of the shown section (cm)"
    end
    return (; parse_args(ARGS, s; as_symbols = true)...)
end
 
 
# ---------------------------------------------------------------------------- #
#                                  Parameters                                  #
# ---------------------------------------------------------------------------- #
# argument => (symbol, factor to the shown unit, unit)
const LABELS = Dict(
    "weibull_m" => ("m", 1, ""),       "weibull_k"    => ("k", 1, " m⁻³"),
    "phi"       => ("Φ", 1, ""),
    "tau_c"     => ("τ_c", 1e6, " µs"), "delay_a"     => ("a", 1, ""),
    "lag_tau"   => ("τ_lag", 1e6, " µs"), "stretch" => ("stretch", 1, ""),
    "visc_lin"  => ("visc_lin", 1, ""), "visc_quad" => ("visc_quad", 1, ""),
    "cg_factor" => ("c_g/c", 1, ""),   "rs_factor"  => ("R_s/dx", 1, ""),
    "yield"     => ("Y", 1e-9, " GPa"), "fracture_contact" => ("contact", 1, ""),
    "dx"        => ("dx", 1e3, " mm"), "t_after"      => ("t_after", 1e6, " µs"),
    "velocity"  => ("v₀", 1, " m/s"),  "impact_angle" => ("angle", 1, "°"),
)
 
# "8.5" -> 8.5, "BA95" -> "BA95" (Bool is no number here)
parse_value(s) = something(tryparse(Float64, s), s)
 
function label(key, value)
    symbol, factor, unit = get(LABELS, key, (key, 1, ""))
    value isa Number || return "$symbol = $value"
    number = replace(@sprintf("%.4g", factor * value), "e+" => "e")
    return "$symbol = $number$unit"
end
 
labels(keys, values) = join(label.(keys, values), ", ")

# Line breaks at the commas, so that long titles stay inside of the figure
function wrap(text, width)
    lines = [""]
    for part in split(text, ", ")
        if !isempty(lines[end]) && length(lines[end]) + length(part) > width
            push!(lines, "")
        end
        lines[end] *= part * ", "
    end
    return join(chop.(lines, tail = 2), ",\n")
end

# Parameters shown in the title only if they differ from the default of nakamura_fujiwara.jl
const DEFAULTS = Dict("cfl" => 0.4, "heating" => "false", "fracture_contact" => "true", "split" => "true", "dust" => "true",
                      "D_split" => 0.3, "mu_crack" => 0.6, "mu_dust" => 0.6, "min_cells" => -1.0,
                      "cg_factor" => 0.4, "rs_factor" => 0.0, "yield" => 3.5e9, "visc_lin" => 0.06, "visc_quad" => 1.5)
 
 
# ---------------------------------------------------------------------------- #
#                                 Data of a run                                #
# ---------------------------------------------------------------------------- #
# Core = largest fragment, same definition as in analyze_fragments.jl.
# Its velocity is the velocity of its center of mass, the target starts at rest.
function find_core(set, D_full, L)
    kept = findall(<(D_full), set.D)
    isempty(kept) && return (members = Int[], mass = 0.0, v = zero(SVector{3, Float64}))
    roots = friends_of_friends(set.x[kept], L)
    M = zeros(length(kept))
    for (root, i) in zip(roots, kept)
        M[root] += set.mass[i]
    end
    members = kept[roots .== argmax(M)]
    mass = sum(set.mass[members])
    return (; members, mass, v = sum(set.mass[members] .* set.v[members]) / mass)
end
 
# Change of the total energy during the run relative to its start (NaN: runs without energy.csv)
function energy_change(dir)
    file = joinpath(dir, "energy.csv")
    isfile(file) || return NaN
    rows  = split.(readlines(file), ",")
    total = findfirst(==("total"), rows[1])
    first_value, last_value = parse(Float64, rows[2][total]), parse(Float64, rows[3][total])
    return (last_value - first_value) / first_value
end

# Only the particles of the section are kept, not the whole output file
function load_run(dir, args)
    params = read_params(dir)
    dx = parse(Float64, params["dx"])
    spacing = dx / parse(Int, params["ppc_1d"])
 
    files = filter(f -> startswith(basename(f), "nf_") && endswith(f, ".h5"), readdir(dir, join = true))
    times = read_time.(files)
    i = args.time == Inf ? argmax(times) : argmin(abs.(times .- args.time))
 
    target, projectile = read_set(files[i], 1), read_set(files[i], 2)
    core = find_core(target, args.D_full, args.link_factor * 1.5 * dx)
 
    # 0: fully damaged, 1: other fragments, 2: core
    class = Int.(target.D .< args.D_full)
    class[core.members] .= 2
 
    section(set) = findall(x -> abs(x[3]) < spacing, set.x)
    points(set, sel) = [Point2f(100x[1], 100x[2]) for x in set.x[sel]]
    s_t, s_p = section(target), section(projectile)
    return (; dir, params, spacing, t = times[i],
            x = points(target, s_t), D = target.D[s_t], class = class[s_t],
            x_proj = points(projectile, s_p), D_proj = projectile.D[s_p],
            core_mass = core.mass, core_fraction = core.mass / sum(target.mass), core_v = core.v,
            dE = energy_change(dir))
end
 
function core_text(run)
    text = @sprintf("t = %.1f µs\nM_core = %.1f %% (%.1f g)\n|v_core| = %.2f m/s",
                    1e6 * run.t, 100 * run.core_fraction, 1e3 * run.core_mass, sqrt(sum(abs2, run.core_v)))
    return isnan(run.dE) ? text : text * @sprintf("\nΔE/E = %.1f %%", 100 * run.dE)
end
 
 
# ---------------------------------------------------------------------------- #
#                                     Plots                                    #
# ---------------------------------------------------------------------------- #
const CLASS_COLORS = [:gray82, :darkorange, :royalblue4]
const CLASS_NAMES  = ["fully damaged", "other fragments", "core (largest fragment)"]
 
# mode: :damage or :core
function draw_section!(ax, run, mode)
    # particle size in data units; Rect fills it completely, :rect would leave gaps
    style = (marker = Rect, markersize = 100 * run.spacing, markerspace = :data)
    if mode == :damage
        for (x, D) in ((run.x, run.D), (run.x_proj, run.D_proj))
            scatter!(ax, x; color = D, colorrange = (0, 1), colormap = :coolwarm, style...)
        end
    else
        scatter!(ax, run.x; color = CLASS_COLORS[run.class .+ 1], style...)
    end
end
 
function section_axis(position, half_width; kwargs...)
    ax = Axis(position; aspect = DataAspect(), xlabel = "x (cm)", ylabel = "y (cm)", kwargs...)
    limits!(ax, -half_width, half_width, -half_width, half_width)
    return ax
end
 
function add_legend!(position, mode; vertical)
    if mode == :damage
        Colorbar(position; colorrange = (0, 1), colormap = :coolwarm, label = "damage D", vertical)
    else
        Legend(position, [MarkerElement(color = c, marker = :rect, markersize = 16) for c in CLASS_COLORS],
               CLASS_NAMES; orientation = vertical ? :vertical : :horizontal, framevisible = false)
    end
end
 
function plot_run(run, vars, args)
    fig = Figure(size = (1100, 680))
    title = labels(vars, [parse_value(run.params[k]) for k in vars])
    Label(fig[0, 1:2], title * "\n" * replace(core_text(run), "\n" => ",  "), fontsize = 18)
    for (j, mode) in enumerate((:damage, :core))
        draw_section!(section_axis(fig[1, j], args.half_width), run, mode)
        add_legend!(fig[2, j], mode, vertical = false)
    end
    save(joinpath(mkpath(joinpath(run.dir, "plots")), "cross_section.png"), fig)
end
 
# cells: matrix of (title, run or nothing)
function plot_grid(cells, mode, header, args, file)
    n_rows, n_cols = size(cells)
    fig = Figure(size = (330 * n_cols + 60, 420 * n_rows + 170))
    Label(fig[0, 1:n_cols], join(wrap.(split(header, "\n"), 38 * n_cols), "\n"), fontsize = 16)
    for I in CartesianIndices(cells)
        isnothing(cells[I]) && continue
        title, run = cells[I]
        row, col = Tuple(I)
        ax = section_axis(fig[row, col], args.half_width; title, titlesize = 16,
                          subtitle = isnothing(run) ? "" : core_text(run), subtitlesize = 14)
        # inner axis labels only where there is no neighbor
        col > 1 && hideydecorations!(ax, grid = false)
        row < n_rows && !isnothing(cells[row + 1, col]) && hidexdecorations!(ax, grid = false)
        if isnothing(run)
            text!(ax, 0, 0, text = "no finished run", align = (:center, :center), color = :gray40)
        else
            draw_section!(ax, run, mode)
        end
    end
    add_legend!(fig[n_rows + 1, 1:n_cols], mode, vertical = false)
    save(file, fig, px_per_unit = 2)
    println("  ", file)
end
 
# Panels for up to two parameters. The one with more values goes along the columns.
function arrange(runs, vars, values)
    if length(vars) == 1
        n_cols = min(length(values[1]), 4)
        cells = Matrix{Any}(nothing, cld(length(values[1]), n_cols), n_cols)
        for (n, value) in enumerate(values[1])
            row, col = fldmod1(n, n_cols)
            cells[row, col] = (labels(vars, [value]), get(runs, [value], nothing))
        end
        return cells
    end
    swap = length(values[1]) > length(values[2])
    rows, cols = swap ? (values[2], values[1]) : (values[1], values[2])
    return [(labels(vars, key), get(runs, key, nothing))
            for key in ((swap ? [c, r] : [r, c]) for r in rows, c in cols)]
end
 
 
# ---------------------------------------------------------------------------- #
#                                     Main                                     #
# ---------------------------------------------------------------------------- #
# Swept parameters as noted by sweep_nf.sh
function sweep_vars(dir)
    file = joinpath(dir, "sweep_vars.txt")
    isfile(file) || error("$file not found, start sweep_nf.sh again with the same values")
    return String.(filter(!isempty, readlines(file)))
end
 
function sweep_main()
    args = read_sweep_args()
    vars = sweep_vars(args.dir)
 
    runs = Dict{Vector{Any}, Any}()
    for dir in filter(d -> isfile(joinpath(d, "job_id")), readdir(args.dir, join = true))
        if !isfile(joinpath(dir, "DONE"))
            println("not finished, left out: $dir")
            continue
        end
        run = load_run(dir, args)
        plot_run(run, vars, args)
        runs[[parse_value(run.params[k]) for k in vars]] = run
        println(basename(dir), ": ", replace(core_text(run), "\n" => ", "))
    end
    isempty(runs) && error("no finished runs in $(args.dir)")
 
    # sorted values of every parameter
    values = [sort!(unique(key[i] for key in keys(runs)); by = v -> v isa Number ? (0, v, "") : (1, 0.0, v))
              for i in eachindex(vars)]
 
    params = first(Base.values(runs)).params
    fixed = [k for k in ("damage", "weibull_m", "weibull_k", "delay_a", "tau_c", "lag", "lag_tau", "stretch", "dx", "transfer", "seed")
             if haskey(params, k) && !(k in vars)
             && !(k == "weibull_k" && "damage" in vars)                             # default depends on the model
             && !(k == "weibull_k" && "phi" in vars)                                # k follows from phi and m
             && !(k == "lag" && parse(Float64, get(params, "lag_tau", "0")) > 0)        # lag follows from lag_tau and dx
             && !(k == "lag_tau" && parse(Float64, params[k]) == 0)                 # not used
             && !(k in ("lag", "lag_tau", "stretch") && params["damage"] == "BA95" && !("damage" in vars))  # not used by the model
             && !(k == "stretch" && params["damage"] == "YAN" && !("damage" in vars))
             # older runs of BA94 and YAN used lag instead
             && !(k in ("tau_c", "delay_a") && haskey(params, "lag") && params["damage"] != "BA95" && !("damage" in vars))]
    changed = [k for k in sort!(collect(keys(DEFAULTS))) if haskey(params, k) && !(k in vars) &&
               parse_value(params[k]) != DEFAULTS[k]]
    append!(fixed, changed)
    header = "fixed: " * labels(fixed, [parse_value(params[k]) for k in fixed])
 
    # More than two parameters: one figure for every combination of the others
    n = min(length(vars), 2)
    println("Grid plots:")
    for rest in Iterators.product(values[n+1:end]...)
        rest = collect(Any, rest)
        subset = Dict(key[1:n] => run for (key, run) in runs if key[n+1:end] == rest)
        isempty(subset) && continue
        suffix = join("_" .* vars[n+1:end] .* "-" .* string.(rest))
        head = isempty(rest) ? header : labels(vars[n+1:end], rest) * "\n" * header
        cells = arrange(subset, vars[1:n], values[1:n])
        for mode in (:damage, :core)
            plot_grid(cells, mode, head, args, joinpath(args.dir, "grid_$mode$suffix.png"))
        end
    end
 
    open(joinpath(args.dir, "core_summary.csv"), "w") do io
        println(io, join([vars; "t_s"; "core_mass_kg"; "core_mass_fraction"; "vx_m_s"; "vy_m_s"; "vz_m_s"; "v_m_s"; "energy_change"], ","))
        for key in sort!(collect(keys(runs)); by = k -> [findfirst(==(k[i]), values[i]) for i in eachindex(k)])
            run = runs[key]
            println(io, join([key; run.t; run.core_mass; run.core_fraction; run.core_v; sqrt(sum(abs2, run.core_v)); run.dE], ","))
        end
    end
end
 
abspath(PROGRAM_FILE) == @__FILE__() && sweep_main()