# ---------------------------------------------------------------------------- #
#                       Output: HDF5 / XDMF and JLD2 snapshots                  #
# ---------------------------------------------------------------------------- #
# The written data must be the model data: positions, masses, G2P velocities,
# the stress of the material model, the nodal fields of the read grid (with the
# same totals as the grid itself). A JLD2 snapshot must continue bit-identically.
using HDF5
using JLD2

function export_models()
    solid  = Basalt(Float64; eos = MurnaghanEOS, elasticity = HypoElasticity, damage = NoDamage)
    neo    = NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3)
    bodies = (Body(Part(Sphere(radius = 0.3, center = V3(-0.4, 0, 0)), solid); velocity = V3(1, 0, 0), angular_velocity = V3(0, 0, 5)),
              Body(Part(Sphere(radius = 0.3, center = V3(0.4, 0.1, 0)), neo); velocity = V3(-1, 0, 0)))
    box    = BoxDomain((-1, -0.7, -0.7), (1, 0.8, 0.7))
    setup(; kw...) = SimulationSetup(dx = 0.1, t_max = 1.0; kw...)
    models = (dense = build_mpm_model(bodies, setup(grid_type = DenseGrid, domain = box)),
              open  = build_mpm_model(bodies, setup(grid_type = SparseGrid)),
              box   = build_mpm_model(bodies, setup(grid_type = SparseGrid, domain = box)))
    foreach(m -> run!(m, 3), models)
    return models
end

h5read_all(path, group) = h5open(f -> Dict(k => read(f[group][k]) for k in keys(f[group])), path)
h5attr(path, obj, name) = h5open(f -> read(attributes(obj == "/" ? f : f[obj])[name]), path)
xmf(path) = read(replace(path, ".h5" => ".xmf"), String)

@testset "HDF5 export" begin
    models = export_models()
    dir    = mktempdir()

    @testset "particle sets" begin
        model = models.open
        path  = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "p_"), model, 7)
        @test h5attr(path, "/", "step") == 7 && h5attr(path, "/", "time") == model.t
        @test h5attr(path, "particles", "n_sets") == 2

        for (i, ps) in enumerate(model.particle_sets)
            p, d = ps.particles, h5read_all(path, "particles/ParticleSet$i")
            @test h5attr(path, "particles/ParticleSet$i", "material") == string(nameof(typeof(ps.material)))
            @test d["position"] == vcat(p.pos.x', p.pos.y', p.pos.z')
            @test d["mass"] == p.mass && d["id"] == Int.(p.id) && all(==(i), d["set_index"])
            @test d["F"] == S._matrices(p.F)
            v, _ = S.extract_velocities(model.grid, ps, model.shapefunction)
            @test d["velocity"] == reduce(hcat, v)                     # G2P of the read grid

            # stress = material model of the stored state (dt = 0, no viscosity)
            σ_ref = if ps.material isa NeoHookean
                map(F -> (ps.material.μ * (F * F' - I) + ps.material.λ * log(det(F)) * I) / det(F), p.F)
            else
                [st.elastic_state.s - st.eos_state.p * I for st in p.mat_state]
            end
            @test d["stress"] ≈ S._matrices(σ_ref) rtol = 1e-10            # (@fastmath det in NeoHookean)
            @test haskey(d, "mat_state") == (ps.material isa SolidMaterial)   # only real state fields
        end
        d1 = h5open(f -> Dict(k => read(f["particles/ParticleSet1/mat_state"][k]) for k in ("c", "e")), path)
        @test d1["e"] == [st.e for st in model.particle_sets[1].particles.mat_state]
        @test occursin("<Grid Name=\"ParticleSet1\"", xmf(path)) && occursin("<Grid Name=\"ParticleSet2\"", xmf(path))
    end

    @testset "damage and acting damage" begin
        # models with a delayed response: D and the damage that the stress sees (D_act)
        mat = Basalt(Float64)
        st  = SmashMPM.remake_state(SmashMPM.initial_material_state(mat);
                                    damage_state = GradyKipp95State(0.9, 0.3, Int32(1), Int32(3)))
        f   = SmashMPM._state_fields([st])
        @test f["mat_state/damage"] == [0.9] && f["mat_state/damage_acting"] == [0.3]
    end

    @testset "grid nodes ($name)" for name in keys(models)
        model = models[name]
        g     = model.grid
        path  = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "g$(name)_", export_grid = true,
                                          grid_fields = :all), model, 1)
        d     = h5read_all(path, "grid")
        n     = h5attr(path, "grid", "n_nodes")
        tot   = grid_totals(g)
        ijk   = d["node_index"]

        @test size(ijk) == (3, n) && allunique(eachcol(ijk))
        @test maximum(c -> norm(d["position"][:, c] - S.node_position(g.origin, g.inv_dx, ijk[:, c]...)), 1:n) < 1e-12
        @test sum(d["mass"]) ≈ tot.M rtol = 1e-13
        @test vec(sum(d["momentum"]; dims = 2)) ≈ tot.P rtol = 1e-12
        @test vec(sum(d["mass"]' .* d["velocity"]; dims = 2)) ≈ tot.P rtol = 1e-12
        if g isa DenseGrid
            @test n == length(g.state_read.mass) && reshape(d["mass"], size(g.state_read.mass)) == g.state_read.mass
        else
            @test n <= S.TILE_VOLUME * g.n_active_read                 # active tiles only, no dense box
        end
        if g isa SparseGrid && g.nodes isa S.IndexBox                # boundary tiles stick out, their nodes not
            @test all(g.nodes.lo .<= vec(minimum(ijk; dims = 2))) && all(vec(maximum(ijk; dims = 2)) .<= g.nodes.hi)
        end
        @test occursin("<Grid Name=\"MPM_Grid\"", xmf(path))
    end

    @testset "field selection" begin
        model = models.dense
        path  = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "sel_", particle_fields = (:mass,),
                                          export_grid = true, grid_fields = (:mass,)), model, 2)
        @test Set(keys(h5read_all(path, "particles/ParticleSet1"))) == Set(["position", "mass"])
        @test Set(keys(h5read_all(path, "grid"))) == Set(["position", "mass", "origin", "dx"])

        path = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "ms_",
                                         particle_fields = ("mat_state/eos_state", :von_mises)), model, 3)
        d    = h5open(f -> Set(keys(f["particles/ParticleSet1"])), path)
        @test d == Set(["position", "von_mises", "mat_state"])
        @test h5open(f -> Set(keys(f["particles/ParticleSet1/mat_state"])), path) == Set(["eos_state"])
        @test !occursin("ParticleSet1/velocity", xmf(path))

        # typos fail when the exporter is created, not at the first output
        @test_throws ArgumentError HDF5Exporter(interval = 1.0, particle_fields = (:stres,))
        @test_throws ArgumentError HDF5Exporter(interval = 1.0, grid_fields = (:stress,))
        @test_throws ArgumentError HDF5Exporter(interval = 0.0)
    end
    rm(dir; recursive = true, force = true)
end

@testset "HDF5 export: MultiFieldGrid ($(nameof(G)))" for G in (DenseGrid, SparseGrid)
    # one block per field, particle velocities from the field of their own body
    model = colliding_blocks(; grid_type = G, contact = BardenhagenContact(μ = 0.3))
    run!(model, 20)
    dir  = mktempdir()
    path = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "c_", export_grid = true,
                                     grid_fields = :all), model, 4)
    g    = model.grid
    @test h5attr(path, "grid", "n_fields") == 2 && h5attr(path, "grid", "type") == "MultiFieldGrid"
    n = 0
    for f in 1:2
        d   = h5read_all(path, "grid/Field$f")
        tot = grid_totals(g.fields[f])
        n  += size(d["position"], 2)
        @test sum(d["mass"]) ≈ tot.M rtol = 1e-13
        @test vec(sum(d["momentum"]; dims = 2)) ≈ tot.P rtol = 1e-12
        @test occursin("<Grid Name=\"MPM_Grid_Field$f\"", xmf(path))
    end
    @test h5attr(path, "grid", "n_nodes") == n
    for (i, ps) in enumerate(model.particle_sets)
        v, _ = S.extract_velocities(g, ps, model.shapefunction, i)
        @test h5read_all(path, "particles/ParticleSet$i")["velocity"] == reduce(hcat, v)
    end
    rm(dir; recursive = true, force = true)
end

@testset "HDF5 export: FractureContact" begin
    # 2 groups x (base, split, dust); particle velocities by the field mask of every particle
    model = colliding_blocks(; grid_type = SparseGrid, contact = FractureContact(μ_body = 0.3))
    run!(model, 10)
    dir  = mktempdir()
    path = write_output(HDF5Exporter(interval = 1.0, output_dir = dir, filename_prefix = "f_", export_grid = true), model, 1)
    @test h5attr(path, "grid", "n_fields") == 6
    for (i, ps) in enumerate(model.particle_sets)
        v, _ = S.extract_velocities(model.grid, ps, model.shapefunction, i)
        @test h5read_all(path, "particles/ParticleSet$i")["velocity"] == reduce(hcat, v)
    end
    restored = S.model_to_cpu(model)
    @test restored.grid.fracture.masks == model.grid.fracture.masks
    rm(dir; recursive = true, force = true)
end

@testset "JLD2 snapshot continues the run" begin
    dir      = mktempdir()
    for contact in (NoContact(), BardenhagenContact(μ = 0.3))
        model    = colliding_blocks(; transfer = PolyPIC(), grid_type = SparseGrid, contact)
        run!(model, 5)
        path     = write_output(JLD2Exporter(interval = 1.0, output_dir = dir, filename_prefix = "snap_"), model, 5)
        restored = JLD2.load(path, "model")
        run!(model, 5)
        run!(restored, 5)
        # identical up to the (thread order dependent) rounding of the atomic adds
        @test restored.t ≈ model.t rtol = 1e-14
        @test maximum(norm.(all_positions(restored) .- all_positions(model))) < 1e-12
    end
    rm(dir; recursive = true, force = true)
end

# ---------------------------------------------------------------------------- #
#                                AsyncExporter                                 #
# ---------------------------------------------------------------------------- #
# A minimal exporter of a user: everything AsyncExporter may rely on. `gate` holds
# the output back until the test has advanced the model.
struct GatedExporter <: AbstractExporter
    interval::Float64
    gate::Base.Event
    log::Vector{Any}
end
GatedExporter(interval) = GatedExporter(interval, Base.Event(), [])
function SmashMPM.write_output(ex::GatedExporter, model::MPMModel, step::Int, time::Real = model.t)
    wait(ex.gate)
    step == 13 && error("disk full")
    push!(ex.log, (; step, time, t = model.t, x = all_positions(model), M = grid_totals(model.grid)))
    return step
end
SmashMPM.finish_output(ex::GatedExporter) = (push!(ex.log, :finished); nothing)

@testset "AsyncExporter" begin
    @testset "snapshot ($(nameof(G)), $(nameof(typeof(contact))))" for (G, contact) in
            ((DenseGrid, NoContact()), (SparseGrid, BardenhagenContact(μ = 0.3)), (SparseGrid, FractureContact(μ_body = 0.3)))
        # the output shows the state at the call, although the solver has moved on
        model = run!(colliding_blocks(; grid_type = G, contact), 3)
        ref   = (t = model.t, x = all_positions(model), M = grid_totals(model.grid))
        ex    = GatedExporter(1.0)
        async = AsyncExporter(ex)
        task  = write_output(async, model, 3)
        run!(model, 5)
        @test !istaskdone(task) && all_positions(model) != ref.x
        notify(ex.gate)
        @test fetch(task) == 3
        @test (ex.log[1].time, ex.log[1].t, ex.log[1].x, ex.log[1].M) == (ref.t, ref.t, ref.x, ref.M)
        finish_output(async)
        @test ex.log[end] === :finished && isnothing(async.task)
    end

    @testset "solve! writes the same files" begin
        dir = mktempdir()
        for (prefix, wrap) in (("sync_", identity), ("async_", AsyncExporter))
            model = colliding_blocks(; grid_type = SparseGrid)
            model.t_max = 0.02
            redirect_stdout(devnull) do
                solve!(model, wrap(HDF5Exporter(interval = 0.005, output_dir = dir, filename_prefix = prefix, export_grid = true)))
            end
        end
        files(prefix, ext) = filter(f -> startswith(f, prefix) && endswith(f, ext), readdir(dir))
        steps(prefix, ext) = replace.(files(prefix, ext), prefix => "")
        @test length(files("async_", ".h5")) == 5
        @test steps("async_", ".h5") == steps("sync_", ".h5") && steps("async_", ".xmf") == steps("sync_", ".xmf")
        for (a, s) in zip(files("async_", ".h5"), files("sync_", ".h5")), group in ("particles/ParticleSet1", "grid")
            da, ds = h5read_all(joinpath(dir, a), group), h5read_all(joinpath(dir, s), group)
            @test keys(da) == keys(ds) && da["position"] ≈ ds["position"] && da["mass"] ≈ ds["mass"]
        end
        rm(dir; recursive = true, force = true)
    end

    @testset "errors of the background task" begin
        model = colliding_blocks()
        ex    = GatedExporter(1.0)
        notify(ex.gate)
        async = AsyncExporter(ex)
        write_output(async, model, 13)
        @test_throws TaskFailedException write_output(async, model, 14)     # not lost ...
        @test fetch(write_output(async, model, 15)) == 15                   # ... and thrown once
        write_output(async, model, 13)
        @test_throws TaskFailedException finish_output(async)
        @test ex.log[end] === :finished
    end

    # nothing to export: no snapshots
    @test AsyncExporter(NoExporter()) === NoExporter()
    @test S.export_interval(AsyncExporter(HDF5Exporter(interval = 0.5))) == 0.5
    # copy of a DenseGrid as for a GPU model
    dense = colliding_blocks().grid
    @test S.grid_to_cpu(dense).domain == dense.domain
end