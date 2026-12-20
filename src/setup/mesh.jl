# ---------------------------------------------------------------------------- #
#                         Triangle meshes (STL / OBJ files)                    #
# ---------------------------------------------------------------------------- #
# A closed triangle mesh is a shape like any other: it can be filled with
# particles and combined with the other shapes (∪, ∩, setdiff).
#
# Inside test: a ray from x in +x direction crosses a closed surface an odd
# number of times iff x is inside (even-odd rule, independent of the triangle
# orientation, so inconsistently oriented STL files work as well). The crossings
# are found in the (y, z) projection: only the triangles of the 2D bin of x are
# tested. Points exactly on a projected edge or vertex are assigned to exactly
# one of the triangles that share it (half-open edge rule with an edge function
# that is evaluated identically for both triangles of the edge), so rays through
# edges and vertices of the lattice-aligned meshes count correctly.
#
# Supported files: binary and ASCII STL, Wavefront OBJ (`v` and `f` lines,
# polygons are split into triangle fans). The mesh must be closed (watertight).
# ---------------------------------------------------------------------------- #
struct TriangleMesh{T} <: AbstractShape
    vertices::Vector{SVector{3, T}}
    triangles::Vector{NTuple{3, Int32}}
    lo::SVector{3, T}                       # bounding box
    hi::SVector{3, T}
    # (y, z) bins of the inside test: triangles of bin b are bin_tris[bin_start[b]:bin_start[b+1]-1]
    bin_lo::SVector{2, T}
    inv_bin::SVector{2, T}
    n_bins::NTuple{2, Int}
    bin_start::Vector{Int32}
    bin_tris::Vector{Int32}
end

"""
    TriangleMesh(filename; scale = 1, euler_angles = (0, 0, 0), translation = (0, 0, 0), T = Float64)

Closed triangle mesh from an STL (binary or ASCII) or OBJ file. The file
coordinates are scaled, rotated by `euler_angles = (roll, pitch, yaw)` and
translated: x = R (scale x_file) + translation. Use `scale` for the units of the
file (e.g. `scale = 1e-3` for a CAD file in mm).
"""
function TriangleMesh(filename::AbstractString; scale::Real = 1, euler_angles = (0, 0, 0),
                      translation = (0, 0, 0), T::Type{<:AbstractFloat} = Float64)
    ext = lowercase(splitext(filename)[2])
    vertices, triangles = ext == ".stl" ? read_stl(filename) :
                          ext == ".obj" ? read_obj(filename) :
                          throw(ArgumentError("TriangleMesh: unknown file type `$ext` (supported: .stl, .obj)"))
    isempty(triangles) && throw(ArgumentError("TriangleMesh: no triangles in $filename"))
    R = rotation_matrix(SVector{3, Float64}(euler_angles))
    t = SVector{3, Float64}(translation)
    return TriangleMesh(map(v -> SVector{3, T}(R * (Float64(scale) * v) + t), vertices), triangles)
end

"""
    TriangleMesh(vertices, triangles)

Mesh of the given vertices and triangles (1-based vertex indices).
"""
function TriangleMesh(vertices::Vector{SVector{3, T}}, triangles::Vector{NTuple{3, Int32}}) where {T}
    lo = reduce((a, b) -> min.(a, b), vertices)
    hi = reduce((a, b) -> max.(a, b), vertices)

    # about 4 triangles per bin
    nb = ntuple(_ -> clamp(round(Int, sqrt(length(triangles) / 4)), 1, 1024), 2)
    bin_lo  = SVector(lo[2], lo[3])
    inv_bin = SVector(nb[1] / max(hi[2] - lo[2], eps(T)), nb[2] / max(hi[3] - lo[3], eps(T)))
    bin_of(y, z) = (clamp(floor(Int, (y - bin_lo[1]) * inv_bin[1]) + 1, 1, nb[1]),
                    clamp(floor(Int, (z - bin_lo[2]) * inv_bin[2]) + 1, 1, nb[2]))
    bins = [Int32[] for _ in 1:nb[1], _ in 1:nb[2]]
    for (n, tri) in enumerate(triangles)
        a, b, c = vertices[tri[1]], vertices[tri[2]], vertices[tri[3]]
        y0, z0 = bin_of(min(a[2], b[2], c[2]), min(a[3], b[3], c[3]))
        y1, z1 = bin_of(max(a[2], b[2], c[2]), max(a[3], b[3], c[3]))
        for bz in z0:z1, by in y0:y1
            push!(bins[by, bz], Int32(n))
        end
    end
    bin_start = Int32.(cumsum([1; length.(vec(bins))]))
    return TriangleMesh{T}(vertices, triangles, lo, hi, bin_lo, inv_bin, nb, bin_start, reduce(vcat, vec(bins)))
end

bounds(m::TriangleMesh) = (m.lo, m.hi)
lattice_frame(m::TriangleMesh{T}) where {T} = (one(SMatrix{3, 3, T, 9}), (m.lo + m.hi) / 2, m.hi - m.lo)

function inside(m::TriangleMesh, x)
    all(m.lo .<= x .<= m.hi) || return false
    y, z = Float64(x[2]), Float64(x[3])
    by = clamp(floor(Int, (x[2] - m.bin_lo[1]) * m.inv_bin[1]) + 1, 1, m.n_bins[1])
    bz = clamp(floor(Int, (x[3] - m.bin_lo[2]) * m.inv_bin[2]) + 1, 1, m.n_bins[2])
    b  = by + m.n_bins[1] * (bz - 1)
    crossings = 0
    for n in m.bin_start[b]:(m.bin_start[b + 1] - 1)
        tri = m.triangles[m.bin_tris[n]]
        crossings += _ray_crosses(m.vertices[tri[1]], m.vertices[tri[2]], m.vertices[tri[3]], Float64(x[1]), y, z)
    end
    return isodd(crossings)
end

# Edge function of the edge {a, b} at (y, z) in the (y, z) projection, evaluated
# with the endpoints in a fixed order, so both triangles of an edge get exactly
# the same value up to the sign (positive: left of a -> b).
@inline function _edge_function(a, b, y, z)
    flip = (a[2], a[3]) > (b[2], b[3])
    p, q = flip ? (b, a) : (a, b)
    e = (q[2] - p[2]) * (z - p[3]) - (q[3] - p[3]) * (y - p[2])
    return flip ? -e : e
end

# Does the projected edge a -> b of a counterclockwise triangle own the points on it?
# Exactly one of the directions d and -d owns an edge.
@inline _owns_edge(a, b) = (b[3] < a[3]) | ((b[3] == a[3]) & (b[2] > a[2]))

@inline _edge_inside(e, a, b) = (e > 0) | ((e == 0) & _owns_edge(a, b))

# 1 if the ray (x, y, z) + t e_x, t > 0, crosses the triangle abc, else 0
function _ray_crosses(a::SVector{3}, b::SVector{3}, c::SVector{3}, x, y, z)
    A, B, C = SVector{3, Float64}(a), SVector{3, Float64}(b), SVector{3, Float64}(c)
    area = (B[2] - A[2]) * (C[3] - A[3]) - (B[3] - A[3]) * (C[2] - A[2])
    area == 0 && return 0                       # parallel to the ray (edge-on)
    if area < 0                                 # counterclockwise in (y, z)
        B, C = C, B
        area = -area
    end
    eA = _edge_function(B, C, y, z)             # opposite of A (weight of A)
    eB = _edge_function(C, A, y, z)
    eC = _edge_function(A, B, y, z)
    (_edge_inside(eA, B, C) & _edge_inside(eB, C, A) & _edge_inside(eC, A, B)) || return 0
    x_hit = (eA * A[1] + eB * B[1] + eC * C[1]) / area
    return Int(x_hit > x)
end


# ---------------------------------------------------------------------------- #
#                                 File readers                                 #
# ---------------------------------------------------------------------------- #
"""
    read_stl(filename) -> (vertices, triangles)

Binary or ASCII STL. Coinciding vertices are merged (exact match).
"""
function read_stl(filename::AbstractString)
    data = read(filename)
    corners = SVector{3, Float64}[]
    # binary: 80 byte header, UInt32 count, 50 bytes per triangle
    n = length(data) >= 84 ? Int(only(reinterpret(UInt32, data[81:84]))) : -1
    if n >= 0 && length(data) == 84 + 50n
        for t in 0:n-1
            off = 84 + 50t + 12                 # skip the normal
            f = reinterpret(Float32, data[off+1:off+36])
            for v in 0:2
                push!(corners, SVector{3, Float64}(f[3v+1], f[3v+2], f[3v+3]))
            end
        end
    else
        for line in eachline(IOBuffer(data))
            words = split(strip(line))
            (length(words) == 4 && words[1] == "vertex") || continue
            push!(corners, SVector{3, Float64}(parse.(Float64, words[2:4])))
        end
        length(corners) % 3 == 0 || throw(ArgumentError("read_stl: $filename is no valid STL file"))
    end
    return _merge_vertices(corners)
end

# triangle soup (3 corners per triangle) -> indexed mesh
function _merge_vertices(corners::Vector{SVector{3, Float64}})
    index = Dict{SVector{3, Float64}, Int32}()
    vertices = SVector{3, Float64}[]
    ids = map(corners) do v
        get!(index, v) do
            push!(vertices, v)
            Int32(length(vertices))
        end
    end
    triangles = [(ids[3t-2], ids[3t-1], ids[3t]) for t in 1:length(corners) ÷ 3]
    return vertices, triangles
end

"""
    read_obj(filename) -> (vertices, triangles)

Wavefront OBJ: `v x y z` and `f i j k ...` (also `i/t/n`, negative = relative
indices). Polygons are split into triangle fans, everything else is ignored.
"""
function read_obj(filename::AbstractString)
    vertices  = SVector{3, Float64}[]
    triangles = NTuple{3, Int32}[]
    for line in eachline(filename)
        words = split(strip(line))
        isempty(words) && continue
        if words[1] == "v"
            push!(vertices, SVector{3, Float64}(parse.(Float64, words[2:4])))
        elseif words[1] == "f"
            ids = map(words[2:end]) do w
                i = parse(Int, first(split(w, '/')))
                Int32(i < 0 ? length(vertices) + 1 + i : i)
            end
            for k in 2:length(ids)-1
                push!(triangles, (ids[1], ids[k], ids[k+1]))
            end
        end
    end
    return vertices, triangles
end

"""
    write_stl(filename, mesh)

Binary STL of a triangle mesh (e.g. to export a generated geometry).
"""
function write_stl(filename::AbstractString, vertices::AbstractVector{<:SVector{3}}, triangles)
    open(filename, "w") do io
        write(io, zeros(UInt8, 80), UInt32(length(triangles)))
        for tri in triangles
            a, b, c = vertices[tri[1]], vertices[tri[2]], vertices[tri[3]]
            nrm = cross(b - a, c - a)
            nrm = iszero(nrm) ? nrm : nrm / norm(nrm)
            write(io, Float32.(nrm)..., Float32.(a)..., Float32.(b)..., Float32.(c)..., UInt16(0))
        end
    end
    return filename
end
write_stl(filename::AbstractString, m::TriangleMesh) = write_stl(filename, m.vertices, m.triangles)
