# ---------------------------------------------------------------------------- #
#           Energy and angular momentum of HDF5 output (shared by examples)     #
# ---------------------------------------------------------------------------- #
# Reads the files written by HDF5Exporter: every particle set in
# particles/ParticleSet{i}, the grid as a node list in grid/ (or grid/Field{f}
# for a MultiFieldGrid). Needs export_grid = true for the grid values.
using HDF5
using StaticArrays
using LinearAlgebra
using CairoMakie
using Glob

const V3 = SVector{3, Float64}

columns(A) = [V3(view(A, :, n)) for n in axes(A, 2)]

"Kinetic energy and |angular momentum| (about the center of mass) of mass points m, x, v."
function kinetic_and_angular(m, x, v)
    M    = sum(m)
    x_cm = sum(m .* x) / M
    v_cm = sum(m .* v) / M
    E    = 0.5 * sum(m .* dot.(v, v))
    L    = sum(m .* cross.(x .- Ref(x_cm), v .- Ref(v_cm)))
    return E, norm(L)
end

function read_step(path)
    h5open(path, "r") do file
        t = read(HDF5.attributes(file)["time"])
        p = file["particles"]
        sets = [p[k] for k in keys(p)]
        m = reduce(vcat, [Float64.(read(s["mass"])) for s in sets])
        x = reduce(vcat, [columns(Float64.(read(s["position"]))) for s in sets])
        v = reduce(vcat, [columns(Float64.(read(s["velocity"]))) for s in sets])
        E_p, L_p = kinetic_and_angular(m, x, v)

        E_g, L_g = NaN, NaN
        if haskey(file, "grid")
            g = file["grid"]
            blocks = haskey(g, "mass") ? [g] : [g[k] for k in keys(g) if startswith(k, "Field")]
            mg = reduce(vcat, [Float64.(read(b["mass"])) for b in blocks])
            xg = reduce(vcat, [columns(Float64.(read(b["position"]))) for b in blocks])
            pg = reduce(vcat, [columns(Float64.(read(b["momentum"]))) for b in blocks])
            keep = mg .> 0
            E_g, L_g = kinetic_and_angular(mg[keep], xg[keep], pg[keep] ./ mg[keep])
        end
        return (; t, E_p, L_p, E_g, L_g)
    end
end

"""
    conservation_check(pattern; t_range = (-Inf, Inf), plot = "energy_and_angular_momentum.png")

Relative change of kinetic energy and angular momentum of the files `pattern`
(e.g. "output/rotating_cube*.h5") in the time window `t_range`, printed and plotted.
"""
function conservation_check(pattern; t_range = (-Inf, Inf), plot = "energy_and_angular_momentum.png")
    files = glob(pattern)
    isempty(files) && error("no files match $pattern")
    sort!(files, by = f -> parse(Int, match(r"(\d+)\.h5$", basename(f))[1]))
    steps = filter(s -> t_range[1] <= s.t <= t_range[2], map(read_step, files))
    length(steps) >= 2 || error("less than two output steps in the time window $t_range")

    t = getfield.(steps, :t)
    rel(q) = (vals = getfield.(steps, q); vals ./ vals[1])
    for (q, name) in ((:E_p, "particles: kinetic energy"), (:L_p, "particles: angular momentum"),
                      (:E_g, "grid: kinetic energy"), (:L_g, "grid: angular momentum"))
        println(rpad(name, 30), "final relative deviation ", abs(rel(q)[end] - 1))
    end

    fig = Figure(size = (800, 700))
    for (i, (q, label)) in enumerate(((:E_p, "particle E_kin / E_kin(0)"), (:L_p, "particle L / L(0)"),
                                      (:E_g, "grid E_kin / E_kin(0)"),     (:L_g, "grid L / L(0)")))
        ax = Axis(fig[fld1(i, 2), mod1(i, 2)], xlabel = "time", ylabel = label)
        lines!(ax, t, rel(q))
    end
    save(plot, fig)
    println("Saved $plot")
    return steps
end
