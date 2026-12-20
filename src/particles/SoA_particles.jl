# ---------------------------------------------------------------------------- #
#                               SoA Particle Set                               #
# ---------------------------------------------------------------------------- #

mutable struct SoAParticleSet{MatType<:AbstractMaterial, SA<:StructArray}<:AbstractParticleSet
    particles::SA                          # StructArray{Particle{T,MaterialState}}
    particles_buffer::Union{SA, Nothing}   # same size, target of a reordering (e.g. sorting); nothing: off
    material::MatType
end

"""True if the particle set has a reorder buffer (`SimulationSetup(particle_buffer = true)`)."""
has_buffer(ps::SoAParticleSet) = !isnothing(ps.particles_buffer)



function _allocate_soa(backend, particle_vector::Vector{Particle{T,MS}}) where {T, MS}
    n = length(particle_vector)

    # Fill on CPU
    ids = Vector{UInt32}(undef, n)
    pos_x = Vector{T}(undef, n); pos_y = Vector{T}(undef, n); pos_z = Vector{T}(undef, n)
    mass   = Vector{T}(undef, n)
    vol    = Vector{T}(undef, n)
    F      = Vector{SMatrix{3,3,T,9}}(undef, n)
    mstate = Vector{MS}(undef, n)
    ws     = Vector{T}(undef, n)

    @inbounds for i in eachindex(particle_vector)
        p = particle_vector[i]
        ids[i] = p.id
        pos_x[i] = p.pos[1]; pos_y[i] = p.pos[2]; pos_z[i] = p.pos[3]
        mass[i]   = p.mass
        vol[i]    = p.V0
        F[i]      = p.F
        mstate[i] = p.mat_state
        ws[i]       = p.wave_speed
    end

    # transfer to backend; Manual unwrap to prevent type instabilities
    pos = StructArray{SVector{3,T}}((
        x = _to_backend(backend, pos_x),
        y = _to_backend(backend, pos_y),
        z = _to_backend(backend, pos_z)
    ))
    return StructArray{Particle{T,MS}}((
        id              = _to_backend(backend, ids),
        pos             = pos,
        mass            = _to_backend(backend, mass),
        V0  = _to_backend(backend, vol),
        F               = _to_backend(backend, F),
        mat_state       = _to_backend(backend, mstate),
        wave_speed      = _to_backend(backend, ws)
    ))
end

"""
    SoAParticleSet(particle_vector, material, backend; buffer = false)

Particle set of one material: the particles as a StructArray on the backend.
`buffer = true` adds a buffer of the same size for reordering (e.g. sorting);
without it `particles_buffer` is `nothing` and needs no memory.
"""
function SoAParticleSet(particle_vector::Vector{<:Particle}, material::AbstractMaterial, backend; buffer::Bool = false)
    particles = _allocate_soa(backend, particle_vector)
    return SoAParticleSet(particles, buffer ? _allocate_soa(backend, particle_vector) : nothing, material)
end