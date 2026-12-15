# ---------------------------------------------------------------------------- #
#                          Tillotson Equation of State                         #
# ---------------------------------------------------------------------------- #
@kwdef struct TillotsonEOS{T} <: AbstractEquationOfState
    ρ0::T   # Reference density
    A::T    # Tillotson parameter A
    B::T    # Tillotson parameter B
    α::T    # Tillotson parameter α
    β::T    # Tillotson parameter β
    E0::T   # Reference energy
    Eiv::T  # Initial energy for condensed state
    Ecv::T  # Critical energy for expanded state
    a::T    # Tillotson parameter a
    b::T    # Tillotson parameter b
    ρiv::T = zero(ρ0)   # Incipient vaporization density (0 = disabled)
end

TillotsonEOS{T}(ρ0, A, B, α, β, E0, Eiv, Ecv, a, b) where {T} =
    TillotsonEOS{T}(ρ0, A, B, α, β, E0, Eiv, Ecv, a, b, zero(T))

@kwdef struct TillotsonState{T} <: AbstractEoSState
    p::T    # Pressure
end


# Initialization and reference sound speed
init_state(::TillotsonEOS{T}) where {T} = TillotsonState(zero(T))
reference_soundspeed(eos::TillotsonEOS) = sqrt(eos.A / eos.ρ0)


# ---------------------------------------------------------------------------- #
#                           update_eos implementation                          #
# ---------------------------------------------------------------------------- #
@inline function update_eos(eos::TillotsonEOS{T}, ::TillotsonState{T}, ρ::T, e::T) where {T}
    p, c, _ = _tillotson_p_c_dpde(eos, ρ, e)
    return TillotsonState(p), c
end

# Same as update_eos, plus ∂p/∂e|_ρ for the implicit (trapezoidal) energy update
@inline function update_eos_dpde(eos::TillotsonEOS{T}, ::TillotsonState{T}, ρ::T, e::T) where {T}
    p, c, dp_de = _tillotson_p_c_dpde(eos, ρ, e)
    return TillotsonState(p), c, dp_de
end

# The pressure is evaluated at max(e, 0) (see _tillotson_p_c_dpde): constant for e < 0
@inline eos_energy(::TillotsonEOS, e) = max(e, zero(e))

# Linearized pressure at the corrected energy (same linearization as the energy update).
# Only the part of Δe above e = 0 changes p, otherwise p would drift off the clamped EoS.
@inline function correct_eos_energy(eos::TillotsonEOS{T}, st::TillotsonState{T}, ρ, e_new, dpde, Δe) where {T}
    Δe_eos = eos_energy(eos, e_new) - eos_energy(eos, e_new - Δe)
    return TillotsonState(st.p + dpde * Δe_eos)
end

@inline function tillotson_eos_and_soundspeed(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    p, c, _ = _tillotson_p_c_dpde(eos, ρ, e)
    return p, c
end

@inline function _tillotson_p_c_dpde(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    ρ0 = eos.ρ0
    Eiv = eos.Eiv
    Ecv = eos.Ecv

    ρ_safe = max(T(ρ), eps(T))
    e_safe = max(T(e), zero(T))

    if ρ_safe >= ρ0
        p, dp_dρ, dp_de = _tillotson_condensed(eos, ρ_safe, e_safe)
    elseif e_safe > Ecv
        p, dp_dρ, dp_de = _tillotson_expanded(eos, ρ_safe, e_safe)
    elseif ρ_safe < eos.ρiv
        p, dp_dρ, dp_de = _tillotson_vapor(eos, ρ_safe, e_safe)
    elseif e_safe < Eiv
        p, dp_dρ, dp_de = _tillotson_condensed(eos, ρ_safe, e_safe)
    else
        pc, dp_dρ_c, dp_de_c = _tillotson_condensed(eos, ρ_safe, e_safe)
        pe, dp_dρ_e, dp_de_e = _tillotson_expanded(eos, ρ_safe, e_safe)

        ΔE  = Ecv - Eiv
        w_e = (e_safe - Eiv) / ΔE
        w_c = one(T) - w_e

        p     = w_e * pe + w_c * pc
        dp_dρ = w_e * dp_dρ_e + w_c * dp_dρ_c
        dp_de = w_e * dp_de_e + w_c * dp_de_c + (pe - pc) / ΔE
    end

    c_squared = max(dp_dρ + (p / ρ_safe^2) * dp_de, zero(T))
    
    return p, sqrt(c_squared), dp_de
end

# ---------------------------------------------------------------------------- #
#                                    Helpers                                   #
# ---------------------------------------------------------------------------- #
@inline function _tillotson_omega(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    b  = eos.b
    E0 = eos.E0
    ρ0 = eos.ρ0

    η = ρ / ρ0

    denom = one(T) + e / (E0 * η^2)
    ω = b / denom

    ddenom_dρ = -T(2) * e / (E0 * η^3 * ρ0)
    dω_dρ = -b * ddenom_dρ / denom^2

    ddenom_de = one(T) / (E0 * η^2)
    dω_de = -b * ddenom_de / denom^2

    return ω, dω_dρ, dω_de
end

@inline function _tillotson_condensed(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    ρ0 = eos.ρ0
    A  = eos.A
    B  = eos.B
    a  = eos.a

    η = ρ / ρ0
    μ = η - one(T)

    ω, dω_dρ, dω_de = _tillotson_omega(eos, ρ, e)

    p = (a + ω) * ρ * e + A * μ + B * μ^2

    dp_dρ = (a + ω) * e + ρ * e * dω_dρ + (A + T(2) * B * μ) / ρ0
    dp_de = (a + ω) * ρ + ρ * e * dω_de

    return p, dp_dρ, dp_de
end

# Low energy vapor expansion (ρ < ρiv, e < Ecv): condensed form without B μ^2
@inline function _tillotson_vapor(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    p, dp_dρ, dp_de = _tillotson_condensed(eos, ρ, e)
    μ = ρ / eos.ρ0 - one(T)
    return p - eos.B * μ^2, dp_dρ - T(2) * eos.B * μ / eos.ρ0, dp_de
end

@inline function _tillotson_expanded(eos::TillotsonEOS{T}, ρ::T, e::T) where {T}
    ρ0 = eos.ρ0
    A  = eos.A
    α  = eos.α
    β  = eos.β
    a  = eos.a

    η = ρ / ρ0
    μ = η - one(T)
    ν = ρ0 / ρ - one(T)

    ω, dω_dρ, dω_de = _tillotson_omega(eos, ρ, e)

    dν_dρ = -ρ0 / ρ^2
    dμ_dρ = one(T) / ρ0

    exp_term_1 = exp(-β * ν)
    exp_term_2 = exp(-α * ν^2)

    P_star = ω * ρ * e + A * μ * exp_term_1
    p = a * ρ * e + P_star * exp_term_2

    dP_star_dρ = e * (ω + ρ * dω_dρ) + A * exp_term_1 * (dμ_dρ - β * μ * dν_dρ)
    dP_star_de = ρ * (ω + e * dω_de)

    dp_dρ = a * e + (dP_star_dρ - T(2) * α * ν * dν_dρ * P_star) * exp_term_2
    dp_de = a * ρ + dP_star_de * exp_term_2

    return p, dp_dρ, dp_de
end