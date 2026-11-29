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
#                                Not Implemented                               #
# ---------------------------------------------------------------------------- #
# "not implemented" fallback for unimplemented functions
_not_implemented(f::Symbol, x) = error("$(f) is not implemented for $(typeof(x))")