# File: benchmarks/benchmark_external_forces.jl

"""
    add_external_force_benchmarks!(suite, backend; T=Float32, n_side=64, n_particles_sparse=25_000)

Register the external force benchmarks in `suite["external_forces"]`.
"""
function add_external_force_benchmarks!(
    suite::BenchmarkGroup,
    backend::Backend;
    T::Type{<:AbstractFloat}=Float32,
    n_side::Int=64,
    n_particles_sparse::Int=25_000,
)
    grp = suite["external_forces"] = BenchmarkGroup()
    dt  = T(1e-4)

    no_force = NoExternalForce()
    gravity  = ConstantGravity(SVector{3, T}(0.0, -9.81, 0.0))

    # ------------------------------------------------------------------------ #
    #                                Dense Grid                                #
    # ------------------------------------------------------------------------ #
    N          = SVector{3, Int}(n_side, n_side, n_side)
    o          = zero(SVector{3, T})
    dense_grid = DenseGrid(T(1.0), o, N, BoxDomain(o, o .+ (n_side - 1)); backend)
    populate_dense_grid!(dense_grid, backend)

    c_dense      = SVector{3, T}(n_side / 2, n_side / 2, n_side / 2)
    radial_dense = AccelerationField(x -> T(-10) * (x - c_dense) / (norm(x - c_dense) + eps(T))^3)

    dense = grp["DenseGrid_$(n_side)³"] = BenchmarkGroup()
    dense["NoExternalForce"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $no_force, $dense_grid, $dt)
    )
    dense["ConstantGravity"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $gravity, $dense_grid, $dt)
    )
    dense["AccelerationField"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $radial_dense, $dense_grid, $dt)
    )
    # NoExternalForce is a no-op, the other forces launch kernels
    is_cpu(backend) && expect_no_allocs!(dense, "NoExternalForce")

    # ------------------------------------------------------------------------ #
    #                               Sparse Grid                                #
    # ------------------------------------------------------------------------ #
    sparse_grid, _, _ = make_populated_sparse_grid(n_particles_sparse, backend; T=T, bounded=false)
    radial_sparse = AccelerationField(x -> T(-10) * x / (norm(x) + eps(T))^3)

    sparse = grp["SparseGrid_$(n_particles_sparse)p"] = BenchmarkGroup()
    sparse["NoExternalForce"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $no_force, $sparse_grid, $dt)
    )
    sparse["ConstantGravity"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $gravity, $sparse_grid, $dt)
    )
    sparse["AccelerationField"] = @benchmarkable(
        sync_run!(apply_external_forces!, $backend, $radial_sparse, $sparse_grid, $dt)
    )
    is_cpu(backend) && expect_no_allocs!(sparse, "NoExternalForce")

    return grp
end
