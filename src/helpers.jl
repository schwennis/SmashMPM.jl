# ---------------------------------------------------------------------------- #
#                               Device Management                              #
# ---------------------------------------------------------------------------- #
function _to_backend(backend, arr::AbstractArray{T, N}) where {T, N}
    dest = KernelAbstractions.allocate(backend, T, size(arr))
    copyto!(dest, arr)
    return dest
end

_to_backend(::CPU, arr::AbstractArray) = arr    # Do nothing for CPU backend, just return the array as is


# ---------------------------------------------------------------------------- #
#                                Tuple helpers                                 #
# ---------------------------------------------------------------------------- #
"""
    tuple_indices(t::Tuple) -> (1, 2, ..., length(t))

Indices of a tuple as a tuple, for `foreach(t, tuple_indices(t)) do x, i` over
heterogeneous tuples (e.g. particle sets of different materials): unrolled at
compile time, no runtime indexing into the heterogeneous tuple.
"""
@inline tuple_indices(t::Tuple) = ntuple(identity, Val(length(t)))


# ---------------------------------------------------------------------------- #
#                        Float type of user given coordinates                  #
# ---------------------------------------------------------------------------- #
_number_type(x::Number) = typeof(x)
_number_type(x) = promote_type(map(typeof, Tuple(x))...)    # tuple / vector of numbers, e.g. (1.5, 0, 0)

"""
    coordinate_type(args...)

Float type of numbers, tuples and vectors given by the user, e.g. `Float64` for
`(1.5, 0, 0)` and `Float32` for `(1f0, 0, 0)`.
"""
coordinate_type(args...) = float(promote_type(map(_number_type, args)...))


# ---------------------------------------------------------------------------- #
#                                Not Implemented                               #
# ---------------------------------------------------------------------------- #
# "not implemented" fallback for unimplemented functions
_not_implemented(f::Symbol, x) = error("$(f) is not implemented for $(typeof(x))")