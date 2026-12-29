# Calibration of the Weibull parameters from a sweep over PHI with sweep_nf.sh: core mass
# against phi = ln(k V) / m, and the phi (and k) at which the measured core mass is met.
# The seeds are averaged, every combination of the other swept parameters (m, tau_c, ...)
# gets its own calibration. Started by the plot job, or by hand after plot_sweep.jl:
#
#   julia --project=examples calibrate_phi.jl --dir output/nf_sweep_m-phi-seed
#
# Output: core_mass_vs_phi.png, calibration.csv

using CairoMakie
using ArgParse
using Printf

function read_args()
    s = ArgParseSettings(description = "Calibration of k at fixed m")
    @add_arg_table! s begin
        "--dir";    arg_type = String;  required = true; help = "directory of the sweep"
        "--target"; arg_type = Float64; default = 0.31;  help = "measured core mass / target mass"
    end
    return (; parse_args(ARGS, s; as_symbols = true)...)
end

const V_T = 4π / 3 * 0.03^3         # target volume (m^3), as in nakamura_fujiwara.jl
weibull_k(phi, m) = exp(phi * m) / V_T

mean(x) = sum(x) / length(x)
std(x)  = length(x) > 1 ? sqrt(sum(abs2, x .- mean(x)) / (length(x) - 1)) : NaN


# ---------------------------------------------------------------------------- #
#                                     Input                                    #
# ---------------------------------------------------------------------------- #
# m of the runs if it was not swept: the same in every run, so any finished run will do
function fixed_m(dir)
    for run in readdir(dir, join = true)
        isfile(joinpath(run, "DONE")) || continue
        for line in eachline(joinpath(run, "run_params.txt"))
            startswith(line, "weibull_m = ") && return parse(Float64, split(line, " = ")[2])
        end
    end
    error("no finished run with weibull_m in $dir")
end

# The columns before t_s are the swept parameters. group: all of them except phi and seed
function read_runs(dir)
    file = joinpath(dir, "core_summary.csv")
    isfile(file) || error("$file not found, start plot_sweep.jl first")
    lines  = readlines(file)
    header = split(lines[1], ",")
    vars   = header[1:findfirst(==("t_s"), header)-1]
    "phi" in vars || error("phi was not swept in $dir")
    others = filter(v -> !(v in ("phi", "seed")), vars)
    m0     = "weibull_m" in vars ? NaN : fixed_m(dir)

    return map(lines[2:end]) do line
        row = Dict(zip(header, split(line, ",")))
        (; phi  = parse(Float64, row["phi"]),
           core = parse(Float64, row["core_mass_fraction"]),
           m    = haskey(row, "weibull_m") ? parse(Float64, row["weibull_m"]) : m0,
           seed = get(row, "seed", "fixed"),
           group = isempty(others) ? "all runs" : join(("$v = $(row[v])" for v in others), ", "))
    end
end


# ---------------------------------------------------------------------------- #
#                                  Calibration                                 #
# ---------------------------------------------------------------------------- #
# All phi at which the piecewise linear curve through the points (phi, core) meets the target
function crossings(phi, core, target)
    found = Float64[]
    for i in 1:length(phi)-1
        a, b = core[i] - target, core[i+1] - target
        (a == 0 || a * b < 0) && push!(found, phi[i] + (phi[i+1] - phi[i]) * a / (a - b))
    end
    last(core) == target && push!(found, last(phi))
    return found
end

function curve(runs)
    sorted = sort(runs, by = r -> r.phi)
    return [r.phi for r in sorted], [r.core for r in sorted]
end

function calibrate(runs, target)
    group = runs[1].group
    phis  = sort!(unique(r.phi for r in runs))
    cores = [[r.core for r in runs if r.phi == phi] for phi in phis]
    seeds = unique(r.seed for r in runs)
    curves = [curve(filter(r -> r.seed == seed, runs)) for seed in seeds]

    # best value from the mean over the seeds, scatter from the crossing of every single seed
    found  = crossings(phis, mean.(cores), target)
    single = [c[1] for c in (crossings(x, y, target) for (x, y) in curves) if length(c) == 1]

    length(found) == 1 || @warn "$group: the mean core mass meets the target $(length(found)) times. " *
                                "0: extend PHI, more: use more seeds"
    length(single) == length(seeds) ||
        @warn "$group: only $(length(single)) of $(length(seeds)) seeds meet the target exactly once"
    return (; group, m = runs[1].m, phis, cores, curves, phi = length(found) == 1 ? found[1] : NaN,
              dphi = std(single), n_seeds = length(single))
end


# ---------------------------------------------------------------------------- #
#                                    Output                                    #
# ---------------------------------------------------------------------------- #
function plot_calibration(results, target, file)
    fig = Figure(size = (800, 600))
    ax  = Axis(fig[1, 1], xlabel = "Φ = ln(k V) / m", ylabel = "core mass / target mass")
    hlines!(ax, [target], color = :black, linestyle = :dash, label = "experiment")
    colors = CairoMakie.Makie.wong_colors()
    for (n, r) in enumerate(results)
        color = colors[mod1(n, length(colors))]
        for (x, y) in r.curves      # thin lines: single seeds
            lines!(ax, x, y, color = (color, 0.3), linewidth = 1)
        end
        scatterlines!(ax, r.phis, mean.(r.cores); color, linewidth = 2.5, label = r.group)
        isnan(r.phi) || scatter!(ax, [r.phi], [target]; color, marker = :star5, markersize = 20)
    end
    Legend(fig[2, 1], ax, nbanks = 2, orientation = :horizontal, framevisible = false)
    save(file, fig, px_per_unit = 2)
end

function print_result(r)
    @printf("\n%s (m = %g)\n%8s %12s %6s %10s %9s\n", r.group, r.m, "phi", "k (1/m^3)", "seeds", "core (%)", "std (%)")
    for (phi, core) in zip(r.phis, r.cores)
        @printf("%8.3f %12.3e %6d %10.1f %9.1f\n", phi, weibull_k(phi, r.m), length(core), 100mean(core), 100std(core))
    end
    # the scatter of phi is a factor in k: exp(m dphi)
    @printf("=> phi = %.3f ± %.3f, k = %.2e 1/m^3 (factor %.1f up and down)\n",
            r.phi, r.dphi, weibull_k(r.phi, r.m), exp(r.m * r.dphi))
end

function main()
    args = read_args()
    runs = read_runs(args.dir)
    results = [calibrate(filter(r -> r.group == group, runs), args.target) for group in unique(r.group for r in runs)]
    foreach(print_result, results)

    open(joinpath(args.dir, "calibration.csv"), "w") do io
        println(io, "group,weibull_m,phi,phi_std,weibull_k,n_seeds")
        foreach(r -> println(io, join(("\"$(r.group)\"", r.m, r.phi, r.dphi, weibull_k(r.phi, r.m), r.n_seeds), ",")), results)
    end
    plot_calibration(results, args.target, joinpath(args.dir, "core_mass_vs_phi.png"))
    println("\nplot and calibration.csv in $(args.dir)")
end

main()