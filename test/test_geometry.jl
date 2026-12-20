# ---------------------------------------------------------------------------- #
#             Geometry: CSG, triangle meshes, parts, bodies, density           #
# ---------------------------------------------------------------------------- #
#   CSG          union / intersection / difference have the analytic volume;
#                a combination keeps the lattice of its first shape
#   meshes       an STL / OBJ cube is filled exactly like the RectangularPrism
#                (the rays of the inside test run through the face diagonals)
#   parts        density fields set the particle masses, ρ ≤ 0 removes particles
#   bodies       rigid motion about the common center of mass, velocity fields,
#                one particle set per part and one contact field per body

volume(shape, h) = length(generate_particles(shape, h)) * h^3

@testset "CSG volumes and lattice" begin
    h  = 0.01
    s1 = Sphere(radius = 0.3)
    s2 = Sphere(radius = 0.2)
    shell = setdiff(s1, s2)
    @test volume(shell, h) ≈ 4 / 3 * π * (0.3^3 - 0.2^3) rtol = 0.03
    @test volume(s1 ∪ Sphere(radius = 0.3, center = (0.3, 0, 0)), h) ≈
          2 * 4 / 3 * π * 0.3^3 - π / 12 * (4 * 0.3 + 0.3) * (2 * 0.3 - 0.3)^2 rtol = 0.03    # two balls - lens
    box = RectangularPrism(width = 0.4, height = 0.4, depth = 0.4)
    @test all(x -> S.inside(box, x) && S.inside(s1, x), generate_particles(s1 ∩ box, h))
    @test volume(s1 ∩ box, h) < min(volume(s1, h), volume(box, h))
    @test volume(intersect(box, s1, Sphere(radius = 0.25, center = (0.1, 0, 0))), h) <= volume(box ∩ s1, h)
    big = Sphere(radius = 0.4)                                          # covers the box (corners at 0.35)
    @test setdiff(box, s2, big) isa S.ShapeDifference && volume(setdiff(box, s2, big), h) == 0
    # a box of 20 spacings gets exactly 20 particles per axis (0.4 / 0.02 rounds up)
    @test length(generate_particles(box, 0.02)) == 20^3

    # a plate with a hole keeps the (rotated) lattice of the plate: its particles are a subset
    plate = RectangularPrism(width = 0.6, height = 0.4, depth = 0.1, center = (0.1, 0.2, 0.3), euler_angles = (0.2, 0.1, 0.7))
    hole  = Cylinder(radius = 0.1, height = 0.5, center = (0.1, 0.2, 0.3))
    holed = generate_particles(setdiff(plate, hole), h)
    @test issubset(holed, Set(generate_particles(plate, h)))
    @test length(holed) < length(generate_particles(plate, h))
    @test all(x -> !S.inside(hole, x), holed)
end

"Cube [-a, a]³ + c as 12 triangles (outward orientation)."
function cube_mesh(a, c)
    v = [SVector{3, Float64}(c) + a * V3(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    idx(x, y, z) = Int32(1 + (z > 0) + 2 * (y > 0) + 4 * (x > 0))
    quads = [(idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)), (idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)),
             (idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)), (idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)),
             (idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)), (idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1))]
    return v, quads
end

@testset "Triangle meshes (STL, OBJ)" begin
    # dyadic sizes: exact in Float32 (STL), so the mesh is exactly the box
    a, c, h = 0.25, (0.5, 0.25, -0.125), 0.0625
    v, quads = cube_mesh(a, c)
    tris = reduce(vcat, [[(q[1], q[2], q[3]), (q[1], q[3], q[4])] for q in quads])
    prism = generate_particles(RectangularPrism(width = 2a, height = 2a, depth = 2a, center = c), h)
    dir = mktempdir()

    stl = S.write_stl(joinpath(dir, "cube.stl"), v, tris)
    m   = TriangleMesh(stl)
    @test length(m.triangles) == 12 && length(m.vertices) == 8          # corners merged
    @test generate_particles(m, h) == prism

    # ASCII STL with reversed orientation (even-odd rule does not care)
    open(joinpath(dir, "cube_ascii.stl"), "w") do io
        println(io, "solid cube")
        for t in tris
            println(io, "facet normal 0 0 0\n outer loop")
            foreach(i -> println(io, "  vertex ", join(v[i], " ")), reverse(t))
            println(io, " endloop\nendfacet")
        end
        println(io, "endsolid cube")
    end
    @test generate_particles(TriangleMesh(joinpath(dir, "cube_ascii.stl")), h) == prism

    # OBJ with quads (triangle fans), relative indices in the last face
    open(joinpath(dir, "cube.obj"), "w") do io
        foreach(p -> println(io, "v ", join(p, " ")), v)
        foreach(q -> println(io, "f ", join(q, " ")), quads[1:end-1])
        println(io, "f ", join(Int.(quads[end]) .- 9, " "))
    end
    @test generate_particles(TriangleMesh(joinpath(dir, "cube.obj")), h) == prism

    # placement: scale, rotation, translation; and CSG with a mesh
    m2 = TriangleMesh(stl; scale = 2, euler_angles = (0, 0, π / 2), translation = (1, 0, 0))
    lo, hi = S.bounds(m2)
    @test lo ≈ V3(1 - 0.5 - 0.5, 1.0 - 0.5, -0.25 - 0.5) && hi ≈ V3(1 - 0.5 + 0.5, 1.0 + 0.5, -0.25 + 0.5)
    @test volume(setdiff(m, Sphere(radius = 0.1, center = c)), h) < volume(m, h)

    @test_throws ArgumentError TriangleMesh(joinpath(dir, "cube.ply"))
    rm(dir; recursive = true, force = true)
end

@testset "Parts: density fields" begin
    h, ρ0 = 0.02, 1000.0
    box   = RectangularPrism(width = 0.4, height = 0.4, depth = 0.4)
    mat   = NeoHookean(ρ = ρ0, E = 1e6, ν = 0.3)
    mass(part) = sum(only(S.body_particles(Body(part), h, Float64)).mass)

    # linear profile: the midpoint rule on the lattice is exact
    lin = Part(box, mat; density = x -> ρ0 * (1 + x[1]))
    @test mass(lin) ≈ ρ0 * 0.4^3 rtol = 1e-12
    d = only(S.body_particles(Body(lin), h, Float64))
    @test d.mass ≈ [ρ0 * (1 + x[1]) * h^3 for x in d.pos]

    # ρ ≤ 0 removes the particles: only the half x > 0 is left
    half = only(S.body_particles(Body(Part(box, mat; density = x -> x[1] > 0 ? ρ0 : 0.0)), h, Float64))
    @test all(x -> x[1] > 0, half.pos) && length(half.pos) == length(generate_particles(box, h)) ÷ 2
    @test_throws ArgumentError S.body_particles(Body(Part(box, mat; density = 0.0)), h, Float64)

    # materials without a density need one
    @test_throws ArgumentError Part(box, NoMaterialModel())
    @test Part(box, NoMaterialModel(); density = 5.0).density == 5.0

    # the solid material starts at the local density: initial pressure of the EoS
    gas = SolidMaterial(; eos = PolytropicEOS(K = 1e5, γ = 1.4, ρ0 = 1.0), elasticity = HypoElasticity(0.0), ρ = 1.0)
    model = build_mpm_model((Body(Part(box, gas; density = x -> 1 + x[1])),), SimulationSetup(dx = 0.04, t_max = 1.0))
    run!(model, 1)
    ps = model.particle_sets[1].particles
    ρ_p = ps.mass ./ (ps.V0 .* det.(ps.F))
    @test maximum(abs.(map(st -> st.eos_state.p, ps.mat_state) .- 1e5 .* ρ_p .^ 1.4) ./ (1e5 .* ρ_p .^ 1.4)) < 1e-10
end

@testset "Bodies: rigid motion, velocity fields, contact groups" begin
    h = 0.02
    a = Part(RectangularPrism(width = 0.4, height = 0.2, depth = 0.2, center = (-0.1, 0, 0)), NeoHookean(ρ = 1000.0, E = 1e6, ν = 0.3))
    b = Part(Sphere(radius = 0.15, center = (0.25, 0.05, 0)), NeoHookean(ρ = 3000.0, E = 4e6, ν = 0.3))
    v0, ω = V3(1, -2, 0.5), V3(0.5, 1, -3)
    parts = S.body_particles(Body(a, b; velocity = v0, angular_velocity = ω), h, Float64)
    @test length(parts) == 2
    m = reduce(vcat, map(p -> p.mass, parts)); x = reduce(vcat, map(p -> p.pos, parts)); v = reduce(vcat, map(p -> p.vel, parts))
    x_cm = sum(m .* x) / sum(m)
    # rigid motion about the COMMON center of mass (not about the part centers)
    @test maximum(norm.(v .- (Ref(v0) .+ cross.(Ref(ω), x .- Ref(x_cm))))) < 1e-13
    @test sum(m .* v) ≈ sum(m) * v0 rtol = 1e-12

    # velocity field: the two parts move apart
    apart = S.body_particles(Body(a, b; velocity = x -> V3(sign(x[1]), 0, 0)), h, Float64)
    @test all(vp -> abs(vp[1]) == 1 && vp[2] == vp[3] == 0, reduce(vcat, map(p -> p.vel, apart)))
    @test all(vp -> vp[1] == 1, apart[2].vel)

    # one particle set per part, one contact field per body
    c = Part(Sphere(radius = 0.1, center = (0.8, 0, 0)), Aluminum())
    model = build_mpm_model((Body(a, b), Body(c; velocity = (-1, 0, 0))),
                            SimulationSetup(dx = 0.05, t_max = 1.0, contact = BardenhagenContact()))
    @test length(model.particle_sets) == 3 && model.grid.set_field == (1, 1, 2)
    @test model.particle_sets[2].material.ρ == 3000.0
    @test_throws ArgumentError Body()
end
