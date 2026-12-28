"""
    AbstractWeights

Abstract supertype for all quadrature weight types used in sampled integration methods.
"""
abstract type AbstractWeights end

"""
    UniformWeights <: AbstractWeights

Abstract type for quadrature weights with uniform (equally-spaced) sampling points.

Implementations must have:

  - field `n` for the number of points
  - field `h` for the step size between points
"""
abstract type UniformWeights <: AbstractWeights end
@inline Base.iterate(w::UniformWeights) = (0 == w.n) ? nothing : (w[1], 1)
@inline Base.iterate(w::UniformWeights, i) = (i == w.n) ? nothing : (w[i + 1], i + 1)
Base.length(w::UniformWeights) = w.n
Base.eltype(w::UniformWeights) = typeof(w.h)
Base.size(w::UniformWeights) = (length(w),)

"""
    NonuniformWeights <: AbstractWeights

Abstract type for quadrature weights with non-uniform (arbitrarily-spaced) sampling points.

Implementations must have:

  - field `x` containing the sampling points
"""
abstract type NonuniformWeights <: AbstractWeights end
@inline Base.iterate(w::NonuniformWeights) = (0 == length(w.x)) ? nothing :
    (w[firstindex(w.x)], firstindex(w.x))
@inline Base.iterate(w::NonuniformWeights, i) = (i == lastindex(w.x)) ? nothing :
    (w[i + 1], i + 1)
Base.length(w::NonuniformWeights) = length(w.x)
Base.eltype(w::NonuniformWeights) = eltype(w.x)
Base.size(w::NonuniformWeights) = (length(w),)

_eachslice(data::AbstractArray; dims = ndims(data)) = eachslice(data; dims = dims)
_eachslice(data::AbstractArray{T, 1}; dims = ndims(data)) where {T} = data

# Specialized evalrule for 1D arrays (Vector) - returns scalar
function evalrule(data::AbstractVector, weights, dim)
    # Only use fast indexing path when scalar indexing is efficient (e.g., not on GPU arrays)
    if ArrayInterface.fast_scalar_indexing(data) && !Base.has_offset_axes(data)
        n = length(data)
        n == 0 && throw(ArgumentError("No points to integrate"))
        out = data[1] * weights[1]
        if weights isa TrapezoidalUniformWeights
            @inbounds @simd for i in 2:n
                out += weights[i] * data[i]
            end
        elseif weights isa SimpsonUniformWeights && n == weights.n && n >= 8
            h = weights.h
            @inbounds for i in 2:4
                out += weights[i] * data[i]
            end
            # interior weights all equal `h`; accumulate in sample order into `out`, as a
            # separate subtotal (`sum`, `@simd`) can overflow or lose cancelling terms
            @inbounds for i in 5:(n - 4)
                out += h * data[i]
            end
            @inbounds for i in (n - 3):n
                out += weights[i] * data[i]
            end
        else
            @inbounds for i in 2:n
                out += weights[i] * data[i]
            end
        end
        return out
    else
        return _evalrule_general(data, weights, dim)
    end
end

# Specialized evalrule for 2D arrays (Matrix) integrating over last dimension
# This is the most common case for vector-valued integrands
function evalrule(data::AbstractMatrix{T}, weights, dim) where {T}
    # Only use fast indexing path when scalar indexing is efficient (e.g., not on GPU arrays)
    if ArrayInterface.fast_scalar_indexing(data) && !Base.has_offset_axes(data)
        m, n = size(data)
        n == 0 && throw(ArgumentError("No points to integrate"))
        if dim == 2 || dim == ndims(data)
            # Integration over columns (last dimension) - the common case
            w1 = weights[1]
            out_type = m == 0 ? typeof(w1 * zero(T)) : typeof(w1 * data[1, 1])
            out = Vector{out_type}(undef, m)
            @inbounds @simd for j in 1:m
                out[j] = w1 * data[j, 1]
            end
            @inbounds for i in 2:n
                w = weights[i]
                @simd for j in 1:m
                    out[j] += w * data[j, i]
                end
            end
            return out
        else
            # Integration over rows (dim=1) - less common
            # Fall back to general implementation
            return _evalrule_general(data, weights, dim)
        end
    else
        return _evalrule_general(data, weights, dim)
    end
end

# General fallback for higher-dimensional arrays
function evalrule(data::AbstractArray, weights, dim)
    return _evalrule_general(data, weights, dim)
end

function _evalrule_general(data::AbstractArray, weights, dim)
    return _evalrule_slices(_eachslice(data, dims = dim), weights)
end
function _evalrule_slices(slices, weights)
    fw = zip(slices, weights)
    next = iterate(fw)
    next === nothing && throw(ArgumentError("No points to integrate"))
    (f1, w1), state = next
    out = w1 * f1
    next = iterate(fw, state)
    if isbits(out)
        while next !== nothing
            (fi, wi), state = next
            out += wi * fi
            next = iterate(fw, state)
        end
    else
        while next !== nothing
            (fi, wi), state = next
            out .+= wi .* fi
            next = iterate(fw, state)
        end
    end
    return out
end

# can be reused for other sampled rules, which should implement find_weights(x, alg)

function init_cacheval(
        alg::SciMLBase.AbstractIntegralAlgorithm,
        prob::SampledIntegralProblem
    )
    return find_weights(prob.x, alg)
end

function __solvebp_call(
        cache::SampledIntegralCache,
        alg::SciMLBase.AbstractIntegralAlgorithm;
        kwargs...
    )
    dim = cache.dim
    err = nothing
    data = cache.y
    grid = cache.x
    if cache.isfresh
        @SciMLMessage(
            lazy"Computing $(typeof(alg).name.name) weights for grid with $(length(grid)) points",
            cache.verbosity, :weight_computation
        )
        cache.cacheval = find_weights(grid, alg)
        cache.isfresh = false
    end
    weights = cache.cacheval

    @SciMLMessage(
        lazy"$(typeof(alg).name.name): evaluating sampled integral",
        cache.verbosity, :algorithm_selection
    )

    I = evalrule(data, weights, dim)

    @SciMLMessage(
        lazy"$(typeof(alg).name.name) completed: val=$I",
        cache.verbosity, :convergence_result
    )

    prob = build_problem(cache)
    return SciMLBase.build_solution(prob, alg, I, err, retcode = ReturnCode.Success)
end
