# File: benchmarks/benchmark_grid.jl

"""
    add_grid_benchmarks!(suite, backend; T=Float32, n_side=64, n_particles_sparse=25_000)

Register the grid benchmarks (reset, tile activation) in `suite["grid"]`.
The CFL reduction `max_wavespeed` works on the particles, see benchmark_solver.jl.
"""
function add_grid_benchmarks!(
    suite::BenchmarkGroup,
    backend::Backend;
    T::Type{<:AbstractFloat}=Float32,
    n_side::Int=64,
    n_particles_sparse::Int=25_000,
)
    grp = suite["grid"] = BenchmarkGroup()

    # ------------------------------------------------------------------------ #
    #                                Dense Grid                                #
    # ------------------------------------------------------------------------ #
    N          = SVector{3, Int}(n_side, n_side, n_side)
    o          = zero(SVector{3, T})
    dense_grid = DenseGrid(T(1.0), o, N, BoxDomain(o .+ 2, o .+ (n_side - 3)); backend)
    populate_dense_grid!(dense_grid, backend)

    dense = grp["DenseGrid_$(n_side)³"] = BenchmarkGroup()
    dense["swap_states!"] = @benchmarkable(
        sync_run!(SmashMPM.swap_states!, $backend, $dense_grid)
    )
    # fill! on plain arrays, no kernel launch on the CPU
    is_cpu(backend) && expect_no_allocs!(dense, "swap_states!")

    # ------------------------------------------------------------------------ #
    #                               Sparse Grid                                #
    # ------------------------------------------------------------------------ #
    sparse_grid, p_sets, spline = make_populated_sparse_grid(n_particles_sparse, backend; T=T, bounded=false)

    sparse = grp["SparseGrid_$(n_particles_sparse)p"] = BenchmarkGroup()
    # activate_tiles! needs an empty write map before every evaluation (evals = 1)
    sparse["activate_tiles!"] = @benchmarkable(
        sync_run!(activate_tiles!, $backend, $sparse_grid, $p_sets, $spline),
        setup = (reset_tile_activation!($sparse_grid, $backend))
    )
    sparse["grid_reset_and_activate!"] = @benchmarkable(
        sync_run!(grid_reset!, $backend, $sparse_grid, $p_sets, $spline)
    )
    # Tile activation launches a kernel and reads the tile counter back to the host,
    # so no benchmark of this group is allocation-free

    return grp
end