# Evaluation of nakamura_fujiwara.jl as in Schäfer et al. (2016), Sec. 4.4:
# damage in the symmetry plane (Fig. 7) and fragment mass spectrum (Fig. 8).
#
#   julia --project=examples analyze_fragments.jl --dir output/nakamura_fujiwara --time 50e-6

using HDF5
using CairoMakie
using ArgParse
using Printf
using StaticArrays

function read_args()
    s = ArgParseSettings(description = "Evaluation of the Nakamura & Fujiwara simulation")
    @add_arg_table! s begin
        "--dir";           arg_type = String;  default = "output/nakamura_fujiwara"
        "--time";          arg_type = Float64; default = Inf;  help = "time after impact (s), default: last output"
        "--all";           action = :store_true;               help = "slice plot of every output"
        "--D_full";        arg_type = Float64; default = 0.99; help = "particles with D >= D_full are removed"
        "--link_factor";   arg_type = Float64; default = 0.5;  help = "linking length / (1.5 dx)"
        "--min_particles"; arg_type = Int;     default = 3;    range_tester = >=(1); help = "smallest fragment"
    end
    return (; parse_args(ARGS, s; as_symbols = true)...)
end


# ---------------------------------------------------------------------------- #
#                                     Input                                    #
# ---------------------------------------------------------------------------- #
read_params(dir) = Dict(k => v for (k, v) in split.(readlines(joinpath(dir, "run_params.txt")), " = "))

read_time(file) = h5open(f -> read(HDF5.attributes(f)["time"]), file)

function read_set(file, i)
    h5open(file) do f
        g = f["particles/ParticleSet$i"]
        return (x    = [SVector{3}(c) for c in eachcol(read(g["position"]))],
                v    = [SVector{3}(c) for c in eachcol(read(g["velocity"]))],
                mass = read(g["mass"]),
                D    = read(g["mat_state/damage"]))
    end
end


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

# Friends-of-friends: particles closer than L belong to the same fragment.
# Cells of size L, so only the 27 surrounding cells have to be searched.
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

# Fragment masses in descending order, without the fully damaged particles
function fragment_masses(set, D_full, L, min_particles)
    keep = set.D .< D_full
    mass = set.mass[keep]
    M = zeros(length(mass))
    n = zeros(Int, length(mass))
    for (label, m) in zip(friends_of_friends(set.x[keep], L), mass)
        M[label] += m
        n[label] += 1
    end
    return sort(M[n .>= min_particles], rev = true)
end


# ---------------------------------------------------------------------------- #
#                                     Plots                                    #
# ---------------------------------------------------------------------------- #
function plot_slice(file, spacing, plot_dir)
    t = 1e6 * read_time(file)
    fig = Figure(size = (900, 800))
    ax = Axis(fig[1, 1], aspect = DataAspect(), xlabel = "x (cm)", ylabel = "y (cm)",
              title = @sprintf("Damage at z = 0, t = %.2f µs", t))
    for i in 1:2
        set = read_set(file, i)
        sel = [abs(x[3]) < spacing for x in set.x]
        scatter!(ax, [Point2f(100x[1], 100x[2]) for x in set.x[sel]]; color = set.D[sel],
                 colorrange = (0, 1), colormap = :coolwarm,
                 marker = :rect, markersize = 100 * spacing, markerspace = :data)
    end
    Colorbar(fig[1, 2], colorrange = (0, 1), colormap = :coolwarm, label = "damage D")
    save(joinpath(plot_dir, @sprintf("slice_%07.2fus.png", t)), fig)
end

function plot_spectrum(masses, t, plot_dir)
    N = 1:length(masses)
    fig = Figure(size = (700, 550))
    ax = Axis(fig[1, 1], xscale = log10, yscale = log10, xlabel = "M_f / M_T", ylabel = "N(m ≥ M_f)",
              title = @sprintf("Fragment mass spectrum, t = %.2f µs", 1e6 * t))
    stairs!(ax, masses, N, step = :post)
    scatter!(ax, masses, N, markersize = 5)
    save(joinpath(plot_dir, @sprintf("spectrum_%07.2fus.png", 1e6 * t)), fig)
end


# ---------------------------------------------------------------------------- #
#                                     Main                                     #
# ---------------------------------------------------------------------------- #
function main()
    args    = read_args()
    params  = read_params(args.dir)
    dx      = parse(Float64, params["dx"])
    spacing = dx / parse(Int, params["ppc_1d"])

    files = filter(f -> startswith(basename(f), "nf_") && endswith(f, ".h5"), readdir(args.dir, join = true))
    isempty(files) && error("no output files nf_*.h5 in $(args.dir)")
    times = read_time.(files)
    i = args.time == Inf ? argmax(times) : argmin(abs.(times .- args.time))
    file, t = files[i], times[i]

    plot_dir = mkpath(joinpath(args.dir, "plots"))
    for f in (args.all ? files : [file])
        plot_slice(f, spacing, plot_dir)
    end

    target = read_set(file, 1)
    M_T    = sum(target.mass)
    damaged = sum(target.mass[target.D .>= args.D_full])
    # 1.5 dx is the support radius of the quadratic B-spline (h in SPH)
    masses = fragment_masses(target, args.D_full, args.link_factor * 1.5 * dx, args.min_particles) ./ M_T

    @printf("%s, t = %.2f µs\n", basename(file), 1e6 * t)
    # Runs from before the delayed damage have a lag. BA94 and YAN used it even if tau_c is listed
    old_delay = haskey(params, "lag") && !(params["damage"] == "BA95" && haskey(params, "tau_c"))
    delay = old_delay ? "lag" : "tau_c"
    @printf("damage %s, k = %s, m = %s, %s = %s, dx = %s, %s, heating %s\n",
            params["damage"], params["weibull_k"], params["weibull_m"], delay, params[delay],
            (params[k] for k in ("dx", "transfer", "heating"))...)
    @printf("mean damage:      %.3f\n", sum(target.mass .* target.D) / M_T)
    @printf("fully damaged:    %.1f %% of M_T\n", 100 * damaged / M_T)
    @printf("fragments:        %d\n", length(masses))
    isempty(masses) && return
    @printf("largest fragment: %.1f %% of M_T (experiment 31 %%, Schäfer et al. 30.4 %%)\n", 100 * masses[1])
    for m in masses[2:min(5, end)]
        @printf("                  %.2e M_T\n", m)
    end
    plot_spectrum(masses, t, plot_dir)
    println("plots in $plot_dir")
end

# plot_sweep.jl includes this file for its functions only
abspath(PROGRAM_FILE) == @__FILE__() && main()