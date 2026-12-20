# ---------------------------------------------------------------------------- #
#                                Parts and bodies                              #
# ---------------------------------------------------------------------------- #
# Part   one material in one shape, with a constant density or a density field
#        ρ(x). Every part becomes one particle set.
# Body   one or more parts that start as ONE rigid body (common velocity and
#        angular velocity about the common center of mass) and form ONE contact
#        group: with a contact algorithm all parts of a body share one velocity
#        field (they are welded together), different bodies get their own.
#        Without contact all bodies share one grid anyway.
#
# A multi-material projectile is therefore one body of several parts, e.g. a
# steel core in an aluminium shell:
#
#   core  = Sphere(radius = 1e-3)
#   shell = setdiff(Sphere(radius = 2e-3), core)
#   projectile = Body(Part(core, steel), Part(shell, aluminium); velocity = (5e3, 0, 0))
# ---------------------------------------------------------------------------- #
"""
    Part(shape, material; density = material.ρ)

Material in a shape. `density` is a number or a function `x -> ρ(x)` of the
position (world coordinates), e.g. a gas cloud with a density profile. Every
particle gets the mass ρ(x_p) V_p, its volume is the lattice volume
(`spacing^3`). Lattice points with ρ(x_p) ≤ 0 get no particle, so a density field
can also cut the shape.

Materials that take the reference density from the particle (ρ0 = m / V0, e.g.
`SolidMaterial`) start at ρ(x_p): with an equation of state the initial pressure
follows from the density field.
"""
struct Part{S <: AbstractShape, M <: AbstractMaterial, D}
    shape::S
    material::M
    density::D          # Real or callable x -> ρ(x)
end

Part(shape::AbstractShape, material::AbstractMaterial; density = default_density(material)) =
    Part(shape, material, density)

"Density of a part if none is given: the reference density `ρ` of the material."
default_density(material::AbstractMaterial) =
    hasproperty(material, :ρ) ? material.ρ :
    throw(ArgumentError("$(nameof(typeof(material))) has no density ρ: pass Part(shape, material; density = ...)"))

@inline density_at(ρ::Real, x) = ρ
@inline density_at(ρ, x) = ρ(x)


"""
    Body(parts::Part...; velocity = (0, 0, 0), angular_velocity = (0, 0, 0))

One or more parts that move with `velocity` and rotate with `angular_velocity`
about the center of mass of all parts: v_p = v(x_p) + ω × (x_p - x_cm).
`velocity` is a 3-vector or a function `x -> v(x)` of the position (e.g. a
flow field, or two halves of a bar pulled apart). The initial APIC matrix of
the particles is the rigid rotation [ω]×. With a contact algorithm the body is
one contact group (its parts are welded together).
"""
struct Body{P <: Tuple{Vararg{Part}}, V, T}
    parts::P
    velocity::V                         # SVector{3, T} or callable x -> v(x)
    angular_velocity::SVector{3, T}
end

function Body(parts::Part...; velocity = (0, 0, 0), angular_velocity = (0, 0, 0))
    isempty(parts) && throw(ArgumentError("Body: at least one Part is needed"))
    T = shape_float_type(first(parts).shape)
    v = velocity isa Union{Tuple, AbstractVector} ? SVector{3, T}(velocity) : velocity
    return Body(parts, v, SVector{3, T}(angular_velocity))
end

@inline velocity_at(v::SVector{3}, x) = v
@inline velocity_at(v, x) = v(x)

"Skew matrix [ω]×, the velocity gradient of a rigid rotation (initial APIC matrix)."
function skew(ω::SVector{3, T}) where {T}
    z = zero(T)
    return SMatrix{3, 3, T, 9}(z, ω[3], -ω[2], -ω[3], z, ω[1], ω[2], -ω[1], z)
end

"""
    body_particles(body, spacing, T) -> NTuple{n_parts, NamedTuple}

Particles of every part of `body` in precision `T`: positions `pos`, velocities
`vel` (v(x) + rotation about the center of mass of the body), masses `mass`
(ρ(x_p) spacing³), volumes `vol`, the `material` and the initial APIC matrix
`affine` = [ω]×.
"""
function body_particles(body::Body, spacing, ::Type{T}) where {T}
    V0 = T(spacing)^3
    parts = map(body.parts) do part
        pos  = SVector{3, T}.(generate_particles(part.shape, spacing))
        ρ    = T[density_at(part.density, x) for x in pos]
        keep = ρ .> 0
        pos, ρ = pos[keep], ρ[keep]
        isempty(pos) && throw(ArgumentError("Part with a $(nameof(typeof(part.shape))) has no particles: " *
                                            "the shape is smaller than the particle spacing $spacing or ρ ≤ 0 everywhere"))
        (pos = pos, mass = ρ .* V0, vol = fill(V0, length(pos)), material = part.material)
    end

    # rotation about the common center of mass of all parts
    M     = sum(map(p -> sum(p.mass), parts))
    x_com = sum(map(p -> sum(p.mass .* p.pos), parts)) / M
    ω     = SVector{3, T}(body.angular_velocity)
    return map(parts) do p
        vel = [SVector{3, T}(velocity_at(body.velocity, x)) + cross(ω, x - x_com) for x in p.pos]
        (; p..., vel, affine = skew(ω))
    end
end

# Flatten a tuple of tuples (unrolled, inferable)
_flatten(::Tuple{}) = ()
_flatten(t::Tuple) = (first(t)..., _flatten(Base.tail(t))...)
