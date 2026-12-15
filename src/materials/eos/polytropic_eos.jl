# ---------------------------------------------------------------------------- #
#                                Polytropic EoS                                #
# ---------------------------------------------------------------------------- #
@kwdef struct PolytropicEoS{T} <: AbstractEquationOfState
    K::T
    γ::T
    ρ0::T
end

struct PolytropicState{T} <: AbstractEoSState
    p::T
end


init_state(::PolytropicEoS{T}) where {T} = PolytropicState(zero(T))
reference_soundspeed(eos::PolytropicEoS) = sqrt(eos.γ * eos.K * eos.ρ0^(eos.γ - one(eltype(eos.ρ0))))



# ---------------------------------------------------------------------------- #
#                          Update EoS internal energy                          #
# ---------------------------------------------------------------------------- #
@inline correct_eos_energy(::PolytropicEoS, st::PolytropicState, ρ, e_new, dpde, Δe) = st

@inline function update_eos(eos::PolytropicEoS{T}, ::PolytropicState{T}, ρ::T, e::T) where {T}
    p = eos.K * ρ^eos.γ
    c = sqrt(max(eos.γ * eos.K * ρ^(eos.γ - one(T)), zero(T)))

    return PolytropicState(p), c
end