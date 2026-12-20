mutable struct FFTSelfGravity{T, A} <: AbstractExternalForce
    G::T                    # Gravity constant
    coarsening::Int         # h / dx <-> dx of coarse grid = coarsening * dx of MPM grid
    max_nodes::Int          # limit for the padded FFT array
    density_grid::A         # node masses, after the solve the potential
    greens::A               # transformed Green's function (real, as g is even)
end

FFTSelfGravity(G::Real; coarsening::Int = 2, max_nodes::Int = 2^27) =
    FFTSelfGravity(float(G), coarsening, max_nodes, nothing, nothing)

# The arrays need precision and backend of the grid; they are sized in the first solve
function init_external_force(force::FFTSelfGravity, grid::AbstractGrid)
    T = eltype(grid.origin)
    state = first(gravity_fields(grid)).state_write
    backend = KernelAbstractions.get_backend(state.mass)
    empty() = KernelAbstractions.allocate(backend, T, (0, 0, 0))
    return FFTSelfGravity(T(force.G), force.coarsening, force.max_nodes, empty(), empty())
end

gravity_fields(grid::AbstractGrid) = (grid,)
gravity_fields(grid::MultiFieldGrid) = grid.fields


# ---------------------------------------------------------------------------- #
#                                  Gravity grid                                #
# ---------------------------------------------------------------------------- #
# Lower gravity node of a fine node (1-based) and the position in between (0..1).
# `lo` is the fine node index of the gravity node (1, 1, 1).
@inline function coarse_stencil(node, lo, coarsening, ::Type{T}) where {T}
    d = node .- Tuple(lo)
    base = fld.(d, coarsening)
    frac = T.(d .- coarsening .* base) ./ T(coarsening)
    return base .+ 1, frac
end

@inline linear_weight(frac, di, dj, dk) =
    (di == 0 ? 1 - frac[1] : frac[1]) *
    (dj == 0 ? 1 - frac[2] : frac[2]) *
    (dk == 0 ? 1 - frac[3] : frac[3])

@kernel function deposit_mass_kernel!(density, grid, lo, coarsening)
    I = @index(Global, Cartesian)
    m = node_mass(grid, Tuple(I))

    if m > 0
        base, frac = coarse_stencil(node_index(grid, I), lo, coarsening, eltype(density))
        for dk in 0:1, dj in 0:1, di in 0:1
            atomic_add!(density, base .+ (di, dj, dk), linear_weight(frac, di, dj, dk) * m)
        end
    end
end

# F = -m ∇φ: central differences on the gravity grid, interpolated to the fine node.
# The indices wrap around, so the outer nodes use the potential of the padded region.
@kernel function self_gravity_kernel!(grid, φ, lo, coarsening, factor)
    I = @index(Global, Cartesian)
    m = node_mass(grid, Tuple(I))

    if m > 0
        base, frac = coarse_stencil(node_index(grid, I), lo, coarsening, eltype(φ))
        n1, n2, n3 = size(φ)
        fx = fy = fz = zero(eltype(φ))

        for dk in 0:1, dj in 0:1, di in 0:1
            w = linear_weight(frac, di, dj, dk)
            i, j, k = base .+ (di, dj, dk)
            i0, j0, k0 = mod1(i, n1), mod1(j, n2), mod1(k, n3)
            fx += w * (φ[mod1(i + 1, n1), j0, k0] - φ[mod1(i - 1, n1), j0, k0])
            fy += w * (φ[i0, mod1(j + 1, n2), k0] - φ[i0, mod1(j - 1, n2), k0])
            fz += w * (φ[i0, j0, mod1(k + 1, n3)] - φ[i0, j0, mod1(k - 1, n3)])
        end

        add_force!(grid, Tuple(I), (factor * m) .* (fx, fy, fz))
    end
end

function greens_function(G::T, h::T, dims) where {T}
    # 2.3800774 / h: potential at the center of a homogeneous cube of unit mass
    return map(CartesianIndices(dims)) do I
        d = min.(Tuple(I) .- 1, dims .- Tuple(I) .+ 1)
        r = h * sqrt(T(sum(abs2, d)))
        -G * (iszero(r) ? T(2.3800774) / h : 1 / r)
    end
end

# Reallocate (with 25 % headroom) if `need` gravity nodes per axis do not fit anymore
function fit_gravity_grid!(force::FFTSelfGravity, need::NTuple{3, Int}, h)
    capacity = size(force.density_grid) .÷ 2
    all(need .<= capacity) && return nothing

    fft_size(n) = nextprod((2, 3, 5), n)
    new = max.(capacity, fft_size.(ceil.(Int, 1.25 .* need)))
    prod(2 .* new) <= force.max_nodes || (new = fft_size.(need))
    prod(2 .* new) <= force.max_nodes ||
        error("FFTSelfGravity: $(2 .* new) FFT nodes exceed max_nodes = $(force.max_nodes). " *
              "Use a larger coarsening or max_nodes.")

    @info "FFTSelfGravity: growing gravity grid from $capacity to $new nodes"
    T = eltype(force.density_grid)
    backend = KernelAbstractions.get_backend(force.density_grid)
    force.density_grid = KernelAbstractions.allocate(backend, T, 2 .* new)
    force.greens = real.(rfft(_to_backend(backend, greens_function(force.G, h, 2 .* new))))
    return nothing
end


# ---------------------------------------------------------------------------- #
#                                      Solve                                   #
# ---------------------------------------------------------------------------- #
function add_self_gravity!(force::FFTSelfGravity, fields)
    # a SparseGrid field can be empty
    fields = filter(f -> prod(node_range(f)) > 0, fields)
    isempty(fields) && return nothing

    coarsening = force.coarsening
    boxes = map(node_box, fields)
    lo = reduce((a, b) -> min.(a, b), map(first, boxes))
    hi = reduce((a, b) -> max.(a, b), map(last, boxes))
    # gravity nodes stay on the global nodes x = n * coarsening * dx, wherever the box is
    # and whatever the origin of the grid (node i is the global node k = i - 1 + k0)
    k0 = round.(Int, first(fields).origin .* first(fields).inv_dx)
    lo = coarsening .* fld.(lo .- 1 .+ k0, coarsening) .+ 1 .- k0

    dx = 1 / first(fields).inv_dx
    fit_gravity_grid!(force, Tuple(fld.(hi .- lo, coarsening) .+ 2), coarsening * dx)

    density = force.density_grid
    backend = KernelAbstractions.get_backend(density)
    fill!(density, 0)
    foreach(fields) do field
        deposit_mass_kernel!(backend)(density, write_access(field), lo, coarsening;
                                      ndrange=node_range(field))
    end
    KernelAbstractions.synchronize(backend)

    density .= irfft(rfft(density) .* force.greens, size(density, 1))

    factor = -1 / (2 * coarsening * dx)
    foreach(fields) do field
        self_gravity_kernel!(backend)(write_access(field), density, lo, coarsening, factor;
                                      ndrange=node_range(field))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end


# Since apply_external_forces!(force::AbstractExternalForce, grid::MultiFieldGrid, dt::Real) is 
# as specific as apply_external_forces!(force::FFTSelfGravity, grid::AbstractGrid, dt::Real)
# apply_external_forces!(force::FFTSelfGravity, grid, dt) cant be used (MethodError)
apply_external_forces!(force::FFTSelfGravity, grid, dt::Real) =
    add_self_gravity!(force, gravity_fields(grid))

apply_external_forces!(force::FFTSelfGravity, grid::MultiFieldGrid, dt::Real) =
    add_self_gravity!(force, grid.fields)