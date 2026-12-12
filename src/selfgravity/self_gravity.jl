struct FFTSelfGravity{T, A} <: AbstractExternalForces 
    G::T
    density_grid::A
end







function apply_external_forces!(force::FFTSelfGravity, grid::DenseGrid{T, S}, dt::Real) where {T, S}
    # map grid masses to force.density_grid ((2N)^3 padding)

    # FFT

    # convolution with greens function

    # reverse FFT

    # CD or shape function gradients to force 

    return nothing
end

