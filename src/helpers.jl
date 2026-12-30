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

"""
    each_index(f, t::Tuple)

`f(1), f(2), ..., f(length(t))`, unrolled at compile time. For device code: `foreach`
over several tuples stays a loop with run time indices, which moves the tuples to the
stack (see `pick`).
"""
@inline each_index(f::F, t::Tuple) where {F} = (ntuple(i -> (f(i); nothing), Val(length(t))); nothing)

"""
    pick(t::Tuple, i)

`t[i]` for a run time index and elements of one type, as selects of the single values
(numbers, pointers) inside the elements. A plain `t[i]` makes the compiler copy the whole
tuple to the stack; on a GPU that is slow thread-local memory, several kB for a tuple of
grid states. Unused parts of the element cost nothing (removed by the compiler).
"""
@inline @generated function pick(t::NTuple{N, T}, i) where {N, T}
    # flat expression instead of recursive calls, so that nothing depends on inlining
    ex = _pick_expr(T, [:(t[$n]) for n in 1:N])
    return :(Base.@_inline_meta; @inbounds $ex)
end

# expression of type T that takes the value number i of `x` (one expression per tuple element)
function _pick_expr(::Type{T}, x) where {T}
    Base.issingletontype(T) && return x[1]
    if isprimitivetype(T) || ismutabletype(T) || !isconcretetype(T)
        return foldr((n, ex) -> :(ifelse(i == $n, $(x[n]), $ex)), 1:length(x)-1; init = x[end])
    end
    return Expr(:new, T, [_pick_expr(fieldtype(T, f), [:(getfield($x_n, $f)) for x_n in x]) for f in 1:fieldcount(T)]...)
end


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