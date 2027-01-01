# Evaluation of tensile_rod.jl: stress-strain curve and damage of every run, dynamic
# strength and fragment size against strain rate, compared with Grady & Kipp (1980)
# and measured strengths of basalt.
#
#   julia --project=examples examples/tensile_rod/analyze_tensile_rod.jl --dir output/tensile_rod
#   julia --project=examples examples/tensile_rod/analyze_tensile_rod.jl --dir output/rod_main output/rod_lag0 --out output/rod_lag
#
# Plots of every run (<run>/plots):    stress_strain, checks (energy, equilibrium), slice
# Plots of all runs (--out):           strength_vs_rate, fragment_size_vs_rate, convergence,
#                                      curves_<setup> and fragments_<setup> for every setup
# A setup is everything except strain rate and seed.

using HDF5
using CairoMakie
using ArgParse
using Printf
using StaticArrays

function read_args()
    s = ArgParseSettings(description = "Evaluation of the tensile rod simulations")
    @add_arg_table! s begin
        "--dir";           arg_type = String;  default = ["output/tensile_rod"]; nargs = '+'; help = "directories of all runs or of single runs"
        "--out";           arg_type = String;  default = "";   help = "directory of the common plots, default: plots/ in the first --dir"
        "--all";           action = :store_true;               help = "slice plot of every output"
        "--D_full";        arg_type = Float64; default = 0.99; help = "particles with D >= D_full are removed"
        "--link_factor";   arg_type = Float64; default = 0.5;  help = "linking length / (1.5 dx)"
        "--min_particles"; arg_type = Int;     default = 8;    range_tester = >=(1); help = "smallest fragment (8: one cell at ppc_1d = 2)"
    end
    return (; parse_args(ARGS, s; as_symbols = true)...)
end

mean(x) = sum(x) / length(x)
std(x)  = length(x) > 1 ? sqrt(sum(abs2, x .- mean(x)) / (length(x) - 1)) : 0.0


# ---------------------------------------------------------------------------- #
#                                Reference data                                #
# ---------------------------------------------------------------------------- #
# Padmanabha et al. (2022), Table 2: flattened Brazilian disc in a split Hopkinson bar,
# Hegau basalt, D = 41 mm. (strain rate 1/s, strength MPa, error MPa)
const PADMANABHA = [(20.1, 79.8, 4.8), (13.7, 66.7, 3.5), (5.4, 47.9, 2.5), (0.4, 18.9, 1.0), (1.5, 35.4, 1.8),
                    (15.4, 63.7, 8.4), (9.8, 71.0, 7.9), (12.9, 73.8, 3.8), (8.6, 52.2, 3.1), (2.0, 27.9, 2.1)]
# Fit of the same paper (basalt, exponent 2/3), measured only up to about 20 1/s
padmanabha_fit(rate) = 16.38 * (1 + (rate / 2.40)^(2 / 3))

# Nakamura et al. (2007): Weibull scale parameter of Yakuno basalt, the target material of
# Nakamura & Fujiwara (1991). Quasi-static Brazilian test, discs of 0.391 cm^3.
const YAKUNO_STRENGTH = 19.4    # MPa
const YAKUNO_VOLUME   = 0.391e-6


# ---------------------------------------------------------------------------- #
#                                 Grady & Kipp                                 #
# ---------------------------------------------------------------------------- #
# Constant strain rate, 1D: D(t) = α rate^m t^(m+3), σ = E rate t (1 - D).
# Strength is the maximum of σ, L the size at the peak of the fragment volume distribution.
struct GradyKipp
    E::Float64
    k::Float64
    m::Float64
    c_g::Float64
    V::Float64          # flawed volume
end
GradyKipp(p::Dict) = GradyKipp((parse(Float64, p[key]) for key in ("E_damage", "weibull_k", "weibull_m", "c_g", "V_flaw"))...)

alpha(g::GradyKipp) = 8π * g.c_g^3 * g.k / ((g.m + 1) * (g.m + 2) * (g.m + 3))
gk_strength(g, rate) = g.E * (g.m + 3) / (g.m + 4) * ((g.m + 4) * alpha(g))^(-1 / (g.m + 3)) * rate^(3 / (g.m + 3))
gk_time(g, rate) = (alpha(g) * rate^g.m)^(-1 / (g.m + 3))       # D = (t / gk_time)^(m + 3)
gk_size(g, rate) = 6 * g.c_g / (g.m + 2) * alpha(g)^(-1 / (g.m + 3)) * rate^(-g.m / (g.m + 3))
# stress at the weakest flaw of the volume V: lower limit of the strength at low rates
weakest_flaw(g, V = g.V) = g.E * (g.k * V)^(-1 / g.m)


# ---------------------------------------------------------------------------- #
#                                     Input                                    #
# ---------------------------------------------------------------------------- #
read_params(dir) = Dict(k => v for (k, v) in split.(readlines(joinpath(dir, "run_params.txt")), " = "))

function read_series(file)
    lines = readlines(file)
    names = Symbol.(split(lines[1], ","))
    rows  = [parse.(Float64, split(line, ",")) for line in lines[2:end] if count(==(','), line) == length(names) - 1]
    return NamedTuple{Tuple(names)}(Tuple([row[j] for row in rows] for j in eachindex(names)))
end

read_time(file) = h5open(f -> read(HDF5.attributes(f)["time"]), file)

# all particle sets; set 1 is the flawed part of the rod
function read_sets(file)
    h5open(file) do f
        map(1:length(keys(f["particles"]))) do i
            g = f["particles/ParticleSet$i"]
            (x    = [SVector{3}(c) for c in eachcol(read(g["position"]))],
             mass = read(g["mass"]),
             D    = read(g["mat_state/damage"]))
        end
    end
end

is_run(dir) = isfile(joinpath(dir, "run_params.txt")) && isfile(joinpath(dir, "series.csv"))
find_runs(dir) = is_run(dir) ? [dir] : filter(is_run, readdir(dir, join = true))


# ---------------------------------------------------------------------------- #
#                                   Fragments                                  #
# ---------------------------------------------------------------------------- #
function find_root!(parent, i)
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

# Friends-of-friends as in analyze_fragments.jl (Nakamura & Fujiwara)
function friends_of_friends(x, L)
    cells = Dict{SVector{3, Int}, Vector{Int}}()
    for i in eachindex(x)
        push!(get!(Vector{Int}, cells, floor.(Int, x[i] / L)), i)
    end

    parent = collect(eachindex(x))
    for (c, members) in cells, offset in Iterators.product(-1:1, -1:1, -1:1)
        neighbor = c + SVector(offset)
        haskey(cells, neighbor) || continue
        for i in members, j in cells[neighbor]
            if i < j && sum(abs2, x[i] - x[j]) < L^2
                parent[find_root!(parent, i)] = find_root!(parent, j)
            end
        end
    end
    return [find_root!(parent, i) for i in eachindex(x)]
end

# Masses of the free fragments (descending) and whether the rod is broken through.
# A piece that still contains material of a grip is no free fragment: its size is set
# by the length of the rod, not by the fracture.
function free_fragments(sets, x_grip, D_full, L, min_particles)
    x    = reduce(vcat, [s.x[s.D .< D_full] for s in sets])
    mass = reduce(vcat, [s.mass[s.D .< D_full] for s in sets])
    label = friends_of_friends(x, L)

    left  = Set(l for (l, c) in zip(label, x) if c[1] < -x_grip)
    right = Set(l for (l, c) in zip(label, x) if c[1] > x_grip)
    M = zeros(length(x))
    n = zeros(Int, length(x))
    for (l, m) in zip(label, mass)
        M[l] += m
        n[l] += 1
    end
    free = [l for l in eachindex(M) if n[l] >= min_particles && !(l in left) && !(l in right)]
    return sort(M[free], rev = true), isempty(intersect(left, right))
end

# mass weighted mean of the volume equivalent sphere diameters
diameter(m, ρ) = cbrt(6m / (π * ρ))
mean_size(masses, ρ) = isempty(masses) ? NaN : sum(masses .* diameter.(masses, ρ)) / sum(masses)


# ---------------------------------------------------------------------------- #
#                                 Plots per run                                #
# ---------------------------------------------------------------------------- #
function plot_series(s, g, rate, i_peak, dir)
    fig = Figure(size = (800, 550))
    ax  = Axis(fig[1, 1], xlabel = "nominal strain (1e-3)", ylabel = "axial stress (MPa)",
               title = @sprintf("strain rate %g 1/s", rate))
    axD = Axis(fig[1, 1], yaxisposition = :right, ylabel = "mean damage", limits = (nothing, (0, 1)))
    hidexdecorations!(axD); hidespines!(axD); hideydecorations!(axD, label = false, ticklabels = false, ticks = false)
    linkxaxes!(ax, axD)

    ε = 1e3 .* s.eps_nominal
    for (σ, name) in ((s.s_left, "left"), (s.s_mid, "middle"), (s.s_right, "right"))
        lines!(ax, ε, σ ./ 1e6, linewidth = 1, label = name)
    end
    lines!(ax, ε, s.s_gauge ./ 1e6, color = :black, linewidth = 2.5, label = "gauge")
    scatter!(ax, [ε[i_peak]], [s.s_gauge[i_peak] / 1e6], color = :black)
    # left out if it would squeeze the curve (e.g. elastic test with a tiny k)
    if gk_strength(g, rate) < 3 * s.s_gauge[i_peak]
        hlines!(ax, [gk_strength(g, rate) / 1e6], color = :gray, linestyle = :dash, label = "Grady-Kipp")
    end
    lines!(axD, ε, s.D_mean, color = :firebrick, linestyle = :dot)
    axislegend(ax, position = :rt)
    save(joinpath(dir, "stress_strain.png"), fig)
end

# Top: work of the grips W = ∫ (σ_left + σ_right) A v_grip dt against the energy of the rod.
#      The gap is the energy lost by transfer, contact and viscosity (booked as heat with --heating).
# Bottom: difference of the stresses at both ends of the gauge up to failure.
function plot_checks(s, rate, area, v_grip, i_peak, dir)
    t = 1e6 .* s.t
    power = (s.s_left .+ s.s_right) .* area .* v_grip
    work  = cumsum([0.0; (power[1:end-1] .+ power[2:end]) ./ 2 .* diff(s.t)])
    ΔE(E) = 1e3 .* (E .- E[1])

    fig = Figure(size = (800, 800))
    ax  = Axis(fig[1, 1], xlabel = "t (µs)", ylabel = "energy change (mJ)", title = @sprintf("strain rate %g 1/s", rate))
    lines!(ax, t, 1e3 .* work, color = :black, linestyle = :dash, label = "work of the grips")
    lines!(ax, t, ΔE(s.E_kin .+ s.E_int .+ s.E_el), color = :black, linewidth = 2, label = "total")
    lines!(ax, t, ΔE(s.E_kin), label = "kinetic")
    lines!(ax, t, ΔE(s.E_int), label = "internal (with volume work)")
    lines!(ax, t, ΔE(s.E_el),  label = "elastic shear")
    vlines!(ax, [t[i_peak]], color = :gray, linestyle = :dot)
    axislegend(ax, position = :lt)

    ax  = Axis(fig[2, 1], xlabel = "t (µs)", ylabel = "|σ_left - σ_right| / σ_gauge", limits = (nothing, (0, 1)))
    idx = [i for i in 1:i_peak if s.s_gauge[i] > 0.05 * s.s_gauge[i_peak]]
    lines!(ax, t[idx], abs.(s.s_left[idx] .- s.s_right[idx]) ./ s.s_gauge[idx])
    hlines!(ax, [0.1], color = :gray, linestyle = :dash)
    save(joinpath(dir, "checks.png"), fig)
end

function plot_slice(file, spacing, dir)
    t = 1e6 * read_time(file)
    fig = Figure(size = (1000, 420))
    ax = Axis(fig[1, 1], aspect = DataAspect(), xlabel = "x (mm)", ylabel = "y (mm)",
              title = @sprintf("Damage at z = 0, t = %.2f µs", t))
    for set in read_sets(file)
        sel = [abs(x[3]) < spacing for x in set.x]
        scatter!(ax, [Point2f(1e3x[1], 1e3x[2]) for x in set.x[sel]]; color = Float64.(set.D[sel]),
                 colorrange = (0, 1), colormap = :coolwarm,
                 marker = :rect, markersize = 1e3 * spacing, markerspace = :data)
    end
    Colorbar(fig[1, 2], colorrange = (0, 1), colormap = :coolwarm, label = "damage D")
    save(joinpath(dir, @sprintf("slice_%07.2fus.png", t)), fig)
end


# ---------------------------------------------------------------------------- #
#                                   One run                                    #
# ---------------------------------------------------------------------------- #
function analyze_run(dir, args)
    p    = read_params(dir)
    num(key) = parse(Float64, p[key])
    num(key, default) = haskey(p, key) ? num(key) : default     # lag: older runs, tau_c ...: newer runs
    rate, dx = num("strain_rate"), num("dx")
    g    = GradyKipp(p)
    s    = read_series(joinpath(dir, "series.csv"))

    files = filter(f -> startswith(basename(f), "rod_") && endswith(f, ".h5"), readdir(dir, join = true))
    isempty(files) && error("no output files rod_*.h5 in $dir")
    sort!(files, by = read_time)

    i = argmax(s.s_gauge)
    strength = s.s_gauge[i]
    # stress difference between the ends of the gauge at the peak: 0 in equilibrium
    imbalance = abs(s.s_left[i] - s.s_right[i]) / strength

    masses, broken = free_fragments(read_sets(last(files)), num("x_held"), args.D_full,
                                    args.link_factor * 1.5 * dx, args.min_particles)

    plot_dir = mkpath(joinpath(dir, "plots"))
    plot_series(s, g, rate, i, plot_dir)
    plot_checks(s, rate, g.V / (2 * num("x_flaw")), rate * num("x_held"), i, plot_dir)
    foreach(f -> plot_slice(f, dx / num("ppc_1d"), plot_dir), args.all ? files : [last(files)])

    return (; dir = basename(rstrip(dir, '/')), damage = p["damage"], transfer = p["transfer"], heating = p["heating"],
              contact = p["fracture_contact"], start = p["start"], rate, dx,
              lag = num("lag", 0.0), tau_c = num("tau_c", 0.0), delay_a = num("delay_a", 10.0), min_cells = num("min_cells", -1.0),
              k = g.k, m = g.m, seed = parse(Int, p["seed"]), t_peak = s.t[i], eps_peak = s.eps_nominal[i], strength,
              imbalance, D_full = s.D_full[end], broken, n_fragments = length(masses),
              size = mean_size(masses, num("rho")), largest = isempty(masses) ? NaN : diameter(masses[1], num("rho")),
              strength_GK = gk_strength(g, rate), size_GK = gk_size(g, rate), gk = g,
              series = s, masses, rho = num("rho"))
end


# ---------------------------------------------------------------------------- #
#                                 All runs                                     #
# ---------------------------------------------------------------------------- #
const TABLE = (:dir, :damage, :transfer, :heating, :contact, :start, :rate, :dx, :lag, :tau_c, :delay_a, :min_cells,
               :k, :m, :seed, :t_peak, :eps_peak, :strength, :imbalance,
               :D_full, :broken, :n_fragments, :size, :largest, :strength_GK, :size_GK)

function write_table(runs, file)
    open(file, "w") do io
        println(io, join(TABLE, ","))
        foreach(r -> println(io, join((r[key] for key in TABLE), ",")), runs)
    end
end

# setup: everything except strain rate and seed; config: everything except the seed
setup(r)    = (; r.damage, r.transfer, r.heating, r.contact, r.start, r.k, r.m, r.lag, r.tau_c, r.delay_a, r.min_cells, r.dx)
config(r)   = (; setup(r)..., r.rate)
without_dx(c) = Base.structdiff(c, NamedTuple{(:dx,)})
grouped(runs, key) = [(c, filter(r -> key(r) == c, runs)) for c in sort!(unique(key.(runs)), by = Tuple)]

field_text(key, v) = key == :dx ? @sprintf("dx %g mm", 1e3 * v) :
                     key == :rate ? @sprintf("%g 1/s", v) :
                     v isa Real ? @sprintf("%s %g", key, v) : "$key $v"

# Label with only those fields that differ between the setups (dx always)
function short_label(c, all)
    keep = [key for key in keys(c) if key == :dx || length(unique(a[key] for a in all)) > 1]
    return join((field_text(key, c[key]) for key in keep), ", ")
end
file_label(c, all) = replace(short_label(c, all), " mm" => "mm", ", " => "_", " " => "")

# color i of n along viridis, without the bright yellow end
rate_color(i, n) = cgrad(:viridis)[0.9 * (i - 1) / max(n - 1, 1)]

setup_color(n) = (c = CairoMakie.Makie.wong_colors(); c[mod1(n, length(c))])

# one Grady-Kipp curve per (k, m): the flawed volume differs slightly between grids
theories(runs) = [first(r.gk for r in runs if (r.k, r.m) == km) for km in unique((r.k, r.m) for r in runs)]

finite(x) = filter(v -> isfinite(v) && v > 0, x)


# ---------------------------------------------------------------------------- #
#                                Printed results                               #
# ---------------------------------------------------------------------------- #
mean_std_text(x) = isempty(x) ? "-" : @sprintf("%.2f ± %.2f", mean(x), std(x))

function print_groups(runs)
    setups = unique(setup.(runs))
    @printf("\n%8s %4s | %17s %9s %9s | %9s %15s %9s | %s\n", "rate", "runs", "strength (MPa)", "GK (MPa)",
            "imbalance", "fragments", "size (mm)", "GK (mm)", "setup")
    for (c, rs) in grouped(runs, config)
        @printf("%8g %4d | %17s %9.1f %8.1f%% | %9.1f %15s %9.2f | %s\n", c.rate, length(rs),
                mean_std_text([r.strength / 1e6 for r in rs]), rs[1].strength_GK / 1e6,
                100 * mean([r.imbalance for r in rs]), mean([r.n_fragments for r in rs]),
                mean_std_text(finite([1e3 * r.size for r in rs])), 1e3 * rs[1].size_GK,
                short_label(setup(rs[1]), setups))
    end
end

# slope of log y against log x (least squares)
function log_slope(x, y)
    lx, ly = log.(x), log.(y)
    return sum((lx .- mean(lx)) .* (ly .- mean(ly))) / sum(abs2, lx .- mean(lx))
end

# Exponents of the power laws, only from rates at which many flaws are active, i.e. the
# Grady-Kipp strength lies above the stress of the weakest flaw. At least 3 rates.
function print_exponents(runs)
    setups = unique(setup.(runs))
    println("\nExponents of the strain rate (theory: strength 3/(m+3), size -m/(m+3)):")
    for (c, rs) in grouped(runs, setup)
        fast = filter(r -> r.strength_GK > weakest_flaw(r.gk), rs)
        fit(sel, value) = length(unique(r.rate for r in sel)) < 3 ? "-" :
                          @sprintf("%.3f", log_slope([r.rate for r in sel], [value(r) for r in sel]))
        broken = filter(r -> isfinite(r.size), fast)
        @printf("  strength %6s (%.3f), size %7s (%.3f) | %s\n", fit(fast, r -> r.strength), 3 / (c.m + 3),
                fit(broken, r -> r.size), -c.m / (c.m + 3), short_label(c, setups))
    end
end


# ---------------------------------------------------------------------------- #
#                         Strength and size against rate                       #
# ---------------------------------------------------------------------------- #
# small symbols: single seeds, line with error bars: mean and standard deviation
function simulated!(ax, runs, value)
    groups = grouped(runs, setup)
    for (n, (c, rs)) in enumerate(groups)
        points = [(rate = q.rate, y = finite(value.(sel))) for (q, sel) in grouped(rs, config)]
        filter!(q -> !isempty(q.y), points)
        isempty(points) && continue
        for q in points
            scatter!(ax, fill(q.rate, length(q.y)), q.y, color = (:black, 0.25), markersize = 5)
        end
        x, y = [q.rate for q in points], [mean(q.y) for q in points]
        # lower end cut off at 5 % of the mean: the axis is logarithmic
        errorbars!(ax, x, y, [min(std(q.y), 0.95 * mean(q.y)) for q in points], [std(q.y) for q in points],
                   color = setup_color(n), whiskerwidth = 6)
        scatterlines!(ax, x, y, color = setup_color(n), label = short_label(c, first.(groups)))
    end
end

theory_label(g) = @sprintf("Grady-Kipp, k %g, m %g", g.k, g.m)
theory_style(n) = n == 1 ? :solid : :dashdot

function plot_strength(runs, plot_dir)
    top = 2 * maximum(r.rate for r in runs)
    log_range(a, b) = exp10.(range(log10(a), log10(b), length = 200))
    fig = Figure(size = (900, 800))
    ax  = Axis(fig[1, 1], xscale = log10, yscale = log10, xlabel = "strain rate (1/s)", ylabel = "tensile strength (MPa)")

    errorbars!(ax, getindex.(PADMANABHA, 1), getindex.(PADMANABHA, 2), getindex.(PADMANABHA, 3), color = :gray)
    scatter!(ax, getindex.(PADMANABHA, 1), getindex.(PADMANABHA, 2), color = :gray, marker = :diamond, label = "Padmanabha et al. 2022 (Hegau basalt)")
    low = log_range(0.3, 20)
    lines!(ax, low, padmanabha_fit.(low), color = :gray)
    if top > 20
        high = log_range(20, top)
        lines!(ax, high, padmanabha_fit.(high), color = :gray, linestyle = :dot, label = "their fit, extrapolated")
    end
    hlines!(ax, [YAKUNO_STRENGTH], color = :darkorange, linestyle = :dash, label = "Yakuno basalt, quasi-static (Nakamura et al. 2007)")

    # Grady-Kipp, but never below the weakest flaw of the gauge
    rates = log_range(0.3, max(top, 1.0))
    for (n, g) in enumerate(theories(runs))
        lines!(ax, rates, max.(gk_strength.(Ref(g), rates), weakest_flaw(g)) ./ 1e6, color = :black,
               linestyle = theory_style(n), label = theory_label(g))
    end
    simulated!(ax, runs, r -> r.strength / 1e6)
    Legend(fig[2, 1], ax, nbanks = 2, merge = true, tellheight = true, tellwidth = false)
    save(joinpath(plot_dir, "strength_vs_rate.png"), fig)
end

function plot_size(runs, plot_dir)
    lo, hi = extrema(r.rate for r in runs)
    rates  = exp10.(range(log10(lo / 2), log10(2hi), length = 200))
    fig = Figure(size = (900, 750))
    ax  = Axis(fig[1, 1], xscale = log10, yscale = log10, xlabel = "strain rate (1/s)", ylabel = "fragment size (mm)")
    for (n, g) in enumerate(theories(runs))
        lines!(ax, rates, 1e3 .* gk_size.(Ref(g), rates), color = :black, linestyle = theory_style(n), label = theory_label(g))
    end
    hlines!(ax, [2e3 * dx for dx in unique(r.dx for r in runs)], color = :lightgray, linestyle = :dash, label = "2 dx (resolution)")
    simulated!(ax, runs, r -> 1e3 * r.size)
    Legend(fig[2, 1], ax, nbanks = 2, merge = true, tellheight = true, tellwidth = false)
    save(joinpath(plot_dir, "fragment_size_vs_rate.png"), fig)
end


# ---------------------------------------------------------------------------- #
#                                 Convergence                                  #
# ---------------------------------------------------------------------------- #
# Strength and fragment size against dx for all configurations with at least two dx
function plot_convergence(runs, plot_dir)
    groups = filter(((_, rs),) -> length(unique(r.dx for r in rs)) > 1, grouped(runs, r -> without_dx(config(r))))
    isempty(groups) && return
    all_c = first.(groups)
    # like short_label, but the rate instead of dx is always shown
    label(c) = join((field_text(key, c[key]) for key in keys(c) if key == :rate || length(unique(a[key] for a in all_c)) > 1), ", ")

    fig = Figure(size = (1100, 550))
    for (col, (value, theory, ylabel)) in enumerate(((r -> r.strength / 1e6, r -> r.strength_GK / 1e6, "tensile strength (MPa)"),
                                                     (r -> 1e3 * r.size,     r -> 1e3 * r.size_GK,     "fragment size (mm)")))
        ax = Axis(fig[1, col], xscale = log2, xlabel = "dx (mm)", ylabel = ylabel)
        for (n, (c, rs)) in enumerate(groups)
            points = [(dx = 1e3 * dx, y = finite([value(r) for r in rs if r.dx == dx])) for dx in sort!(unique(r.dx for r in rs))]
            filter!(q -> !isempty(q.y), points)
            isempty(points) && continue
            x, y = [q.dx for q in points], [mean(q.y) for q in points]
            errorbars!(ax, x, y, [std(q.y) for q in points], color = setup_color(n), whiskerwidth = 8)
            scatterlines!(ax, x, y, color = setup_color(n), label = label(c))
            hlines!(ax, [theory(rs[1])], color = setup_color(n), linestyle = :dash)
        end
        col == 1 && Legend(fig[2, 1:2], ax, orientation = :horizontal, nbanks = 2, tellheight = true)
    end
    save(joinpath(plot_dir, "convergence.png"), fig)
end


# ---------------------------------------------------------------------------- #
#                               Plots per setup                                #
# ---------------------------------------------------------------------------- #
# Left:  stress-strain curves of all rates and seeds.
# Right: mean damage against t / t_GK. In the theory all rates fall on D = (t / t_GK)^(m+3).
function plot_curves(c, runs, name, plot_dir)
    rates = sort!(unique(r.rate for r in runs))
    fig = Figure(size = (1200, 550))
    ax  = Axis(fig[1, 1], xlabel = "nominal strain (1e-3)", ylabel = "mean axial stress (MPa)")
    axD = Axis(fig[1, 2], xlabel = "t / t_GK", ylabel = "mean damage", limits = ((0, 3), (0, 1)))
    for r in runs
        color = rate_color(findfirst(==(r.rate), rates), length(rates))
        s = r.series
        # up to three times the failure strain, the rest is unloading and flight
        last_i = something(findlast(<=(3 * r.eps_peak), s.eps_nominal), 1)
        lines!(ax, 1e3 .* s.eps_nominal[1:last_i], s.s_gauge[1:last_i] ./ 1e6; color, linewidth = 1.2, label = field_text(:rate, r.rate))
        lines!(axD, s.t ./ gk_time(r.gk, r.rate), s.D_mean; color, linewidth = 1.2)
    end
    τ = range(0, 1, length = 200)
    lines!(axD, τ, τ .^ (c.m + 3), color = :black, linestyle = :dash, linewidth = 2, label = "Grady-Kipp")
    axislegend(ax, merge = true, position = :rt)
    axislegend(axD, position = :rb)
    save(joinpath(plot_dir, "curves_$name.png"), fig)
end

# Mass fraction in free fragments smaller than d, all seeds of a rate together.
# Dashed: size at the peak of the Grady-Kipp distribution. Dotted: 2 dx.
function plot_fragments(c, runs, name, plot_dir)
    groups = [(q.rate, rs, sort(reduce(vcat, [r.masses for r in rs]))) for (q, rs) in grouped(runs, config)]
    filter!(((_, _, masses),) -> length(masses) > 1, groups)
    isempty(groups) && return
    fig = Figure(size = (800, 550))
    ax  = Axis(fig[1, 1], xscale = log10, xlabel = "fragment diameter d (mm)", ylabel = "mass fraction smaller than d")
    for (n, (rate, rs, masses)) in enumerate(groups)
        color = rate_color(n, length(groups))
        stairs!(ax, 1e3 .* diameter.(masses, rs[1].rho), cumsum(masses) ./ sum(masses); step = :post, color, linewidth = 2,
                label = @sprintf("%g 1/s (%d fragments, %d runs)", rate, length(masses), length(rs)))
        vlines!(ax, [1e3 * rs[1].size_GK]; color, linestyle = :dash)
    end
    vlines!(ax, [2e3 * c.dx], color = :gray, linestyle = :dot)
    axislegend(ax, position = :lt)
    save(joinpath(plot_dir, "fragments_$name.png"), fig)
end


# ---------------------------------------------------------------------------- #
#                                     Main                                     #
# ---------------------------------------------------------------------------- #
function main()
    args = read_args()
    dirs = unique(reduce(vcat, find_runs.(args.dir)))
    isempty(dirs) && error("no runs (run_params.txt and series.csv) in $(join(args.dir, ", "))")
    runs = map(dirs) do dir
        println("reading $dir")
        analyze_run(dir, args)
    end

    plot_dir = mkpath(isempty(args.out) ? joinpath(first(args.dir), "plots") : args.out)
    write_table(runs, joinpath(plot_dir, "summary.csv"))
    print_groups(runs)
    print_exponents(runs)

    println("\nWeakest flaw of the volume of the Yakuno discs (measured $(YAKUNO_STRENGTH) MPa):")
    for g in theories(runs)
        @printf("  k %g, m %g: %.1f MPa\n", g.k, g.m, weakest_flaw(g, YAKUNO_VOLUME) / 1e6)
    end
    unbroken = [r.dir for r in runs if !r.broken]
    isempty(unbroken) || println("\nNot broken through at the last output (increase --t_end):\n  ", join(unbroken, "\n  "))

    plot_strength(runs, plot_dir)
    plot_size(runs, plot_dir)
    plot_convergence(runs, plot_dir)
    setups = unique(setup.(runs))
    for (c, rs) in grouped(runs, setup)
        name = file_label(c, setups)
        plot_curves(c, rs, name, plot_dir)
        plot_fragments(c, rs, name, plot_dir)
    end
    println("\nplots and summary.csv in $plot_dir")
end

main()