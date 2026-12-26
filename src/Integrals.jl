module Integrals

using Reexport: Reexport, @reexport
using PrecompileTools: @compile_workload, @setup_workload
using MonteCarloIntegration: MonteCarloIntegration, vegas
using QuadGK: QuadGK, quadgk, quadgk!, BatchIntegrand
using HCubature: HCubature, hcubature, hquadrature
@reexport using SciMLBase: SciMLBase, IntegralFunction, BatchIntegralFunction,
    IntegralProblem, SampledIntegralProblem, ReturnCode,
    isinplace, remake, init, solve!, solve
using SciMLBase: init, solve!
using LinearAlgebra: LinearAlgebra, norm
using Random: Random
using ArrayInterface: ArrayInterface
using SciMLLogging: SciMLLogging, @SciMLMessage, MessageLevel, Silent,
    InfoLevel, WarnLevel, @verbosity_specifier, AbstractVerbositySpecifier,
    AbstractVerbosityPreset, None, Minimal, Standard, Detailed, All

include("verbosity.jl")
include("algorithms_meta.jl")
include("common.jl")
include("algorithms.jl")
include("algorithms_sampled.jl")
include("algorithms_extension.jl")
include("infinity_handling.jl")
include("quadrules.jl")
include("sampled.jl")
include("trapezoidal.jl")
include("simpsons.jl")

"""
    QuadSensitivityAlg

Abstract type for quadrature sensitivity algorithms.

## Interface

Subtypes are used as `sensealg` values in `init` and `solve` for `IntegralProblem`s.
Concrete algorithms must provide or select a vector-Jacobian product path compatible
with the integrand calling convention and the active automatic differentiation backend.
"""
abstract type QuadSensitivityAlg end
"""
    ReCallVJP{V}

Wrapper for custom vector-Jacobian product functions in automatic differentiation.

## Arguments

  - `vjp`: Vector-Jacobian product strategy or callable object.

# Fields

  - `vjp::V`: Stored vector-Jacobian product strategy.

## Returns

Returns a `ReCallVJP` sensitivity wrapper for the `sensealg` keyword.

## Example

```julia
using Integrals

prob = IntegralProblem((x, p) -> p[1] * x, (0.0, 1.0), [2.0])
cache = init(prob, QuadGKJL(); sensealg = Integrals.ReCallVJP(Integrals.ZygoteVJP()))
```
"""
struct ReCallVJP{V}
    vjp::V
end

"""
    IntegralVJP

Abstract type for vector-Jacobian product (VJP) methods used in automatic differentiation
of integrals.

## Interface

Subtypes identify an automatic differentiation backend. Extension methods implement the
backend-specific `_compute_dfdp_and_f` dispatch used during differentiated solves. The
method must return both the parameter derivative information and the integrand wrapper
needed by the quadrature solve.
"""
abstract type IntegralVJP end
"""
    ZygoteVJP <: IntegralVJP

Uses Zygote.jl for vector-Jacobian products in automatic differentiation of integrals.

## Returns

Returns a `ZygoteVJP` backend marker for `ReCallVJP`.
"""
struct ZygoteVJP <: IntegralVJP end
"""
    ReverseDiffVJP <: IntegralVJP

Uses ReverseDiff.jl for vector-Jacobian products in automatic differentiation of integrals.

# Fields

  - `compile::Bool`: Whether to compile the ReverseDiff tape.

## Returns

Returns a `ReverseDiffVJP` backend marker for `ReCallVJP`.
"""
struct ReverseDiffVJP <: IntegralVJP
    compile::Bool
end

"""
    MooncakeVJP <: IntegralVJP

Uses Mooncake.jl for vector-Jacobian products in automatic differentiation of integrals.

## Returns

Returns a `MooncakeVJP` backend marker for `ReCallVJP`.
"""
struct MooncakeVJP <: IntegralVJP end

# Dispatch function for computing dfdp and _f based on VJP type
# Extensions add methods for specific VJP types (ZygoteVJP, MooncakeVJP, etc.)
function _compute_dfdp_and_f end

function scale_x!(_x, ub, lb, x)
    _x .= (ub .- lb) .* x .+ lb
    return _x
end

function scale_x(ub, lb, x)
    return (ub .- lb) .* x .+ lb
end

# Type-stable check for real scalar values (handles both Number and 1-element arrays)
_is_real_scalar(y::Real) = true
_is_real_scalar(y::AbstractArray) = length(y) == 1 && eltype(y) <: Real
_is_real_scalar(y) = false

const allowedkeywords = (:maxiters, :abstol, :reltol)
const KWARGERROR_MESSAGE = """
Unrecognized keyword arguments found.
The only allowed keyword arguments to `solve` are:
$allowedkeywords
See https://docs.sciml.ai/Integrals/stable/basics/solve/ for more details.
"""
"""
    CommonKwargError <: Exception

Exception thrown when unrecognized keyword arguments are passed to `solve`.

# Fields

  - `kwargs`: Keyword arguments that were passed to `solve`.

## Returns

Constructs an exception object. `showerror` reports the allowed common solver keywords
and the unrecognized names.
"""
struct CommonKwargError <: Exception
    kwargs::Any
end
function Base.showerror(io::IO, e::CommonKwargError)
    println(io, KWARGERROR_MESSAGE)
    notin = collect(map(x -> x.first ∉ allowedkeywords, e.kwargs))
    unrecognized = collect(map(x -> x.first, e.kwargs))[notin]
    print(io, "Unrecognized keyword arguments: ")
    printstyled(io, unrecognized; bold = true, color = :red)
    return print(io, "\n\n")
end
function checkkwargs(kwargs...)
    if any(x -> x.first ∉ allowedkeywords, kwargs)
        throw(CommonKwargError(kwargs))
    end
    return nothing
end

# Give a layer for meta algorithms above AD
__solve(args...; kwargs...) = __solvebp(args...; kwargs...)
# Give a layer to intercept with AD
__solvebp(args...; kwargs...) = __solvebp_call(args...; kwargs...)

function init_cacheval(alg::ChangeOfVariables, prob::IntegralProblem)
    f, domain = alg.fu2gv(prob.f, prob.domain)
    cache_alg = init_cacheval(alg.alg, remake(prob, f = f, domain = domain))
    return (alg = cache_alg,)
end

function __solve(
        cache::IntegralCache, alg::ChangeOfVariables, sensealg, udomain, p;
        kwargs...
    )
    @SciMLMessage("Applying coordinate transformation", cache.verbosity, :domain_transformation)

    cacheval = cache.cacheval.alg
    g, vdomain = alg.fu2gv(cache.f, udomain)

    @SciMLMessage(
        lazy"Domain transformed: $udomain → $vdomain",
        cache.verbosity, :domain_transformation
    )

    _cache = IntegralCache(
        Val(isinplace(g)),
        g,
        vdomain,
        p,
        cache.prob_kwargs,
        alg.alg,
        sensealg,
        cache.kwargs,
        cacheval
        ,
        cache.verbosity
    )
    sol = __solve(_cache, alg.alg, sensealg, vdomain, p; kwargs...)
    prob = build_problem(cache)
    return SciMLBase.build_solution(
        prob, alg.alg, sol.u, sol.resid, chi = sol.chi, retcode = sol.retcode, stats = sol.stats
    )
end

function get_prototype(prob::IntegralProblem)
    f = prob.f
    f.integrand_prototype !== nothing && return f.integrand_prototype
    isinplace(f) && throw(ArgumentError("in-place integral functions require a prototype"))
    lb, ub = prob.domain
    mid = (lb + ub) / 2
    p = prob.p
    return if f isa BatchIntegralFunction
        mid isa Number ? f(eltype(mid)[], p) :
            f(Matrix{eltype(mid)}(undef, length(mid), 0), p)
    else
        f(mid, p)
    end
end

# An out-of-place integrand may return any array type, but when an `integrand_prototype`
# is given the returned value has to agree with it about being an array or a scalar: a
# scalar returned for an array-valued prototype silently loses the array structure of the
# integral (issue #249). The `y isa P` test is resolved at compile time when the integrand
# is type stable, so it costs nothing in that case.
@inline function _check_integrand_output(y, proto::P) where {P}
    y isa P && return y
    return _integrand_output_mismatch(y, proto)
end

@noinline function _integrand_output_mismatch(y, proto)
    if proto isa AbstractArray && y isa Number
        throw(
            ArgumentError(
                "The integrand returned a scalar ($(typeof(y))) but `integrand_prototype` " *
                    "is an array of size $(size(proto)). An out-of-place integrand for an " *
                    "array-valued integral has to return an array of that shape; use an " *
                    "in-place integrand if the output has to be written into a buffer."
            )
        )
    elseif proto isa Number && y isa AbstractArray
        throw(
            ArgumentError(
                "The integrand returned an array ($(typeof(y))) but `integrand_prototype` " *
                    "is the scalar $(typeof(proto))."
            )
        )
    end
    return y
end

function init_cacheval(alg::QuadGKJL, prob::IntegralProblem)
    alg.buffer === nothing && return
    lb, ub = map(first, prob.domain)
    mid = (lb + ub) / 2
    prototype = get_prototype(prob) * mid
    TX = typeof(mid)
    TI = typeof(prototype)
    TE = typeof(alg.norm(prototype))
    return QuadGK.alloc_segbuf(TX, TI, TE)
end

function __solvebp_call(
        cache::IntegralCache, alg::QuadGKJL, sensealg, domain, p;
        reltol = 1.0e-8, abstol = 0.0,
        maxiters = typemax(Int)
    )
    @SciMLMessage(
        lazy"QuadGKJL: starting 1D integration with reltol=$reltol, abstol=$abstol, order=$(alg.order)",
        cache.verbosity, :algorithm_selection
    )

    prob = build_problem(cache)
    lb, ub = map(first, domain)
    if any(!isone ∘ length, domain)
        error("QuadGKJL only accepts one-dimensional quadrature problems.")
    end

    f = cache.f
    mid = (lb + ub) / 2

    if cache.cacheval !== nothing
        @SciMLMessage("Using pre-allocated buffer for QuadGKJL", cache.verbosity, :buffer_allocation)
    end
    if f isa BatchIntegralFunction
        @SciMLMessage("Using batch evaluation mode", cache.verbosity, :batch_mode)
        if isinplace(f)
            @SciMLMessage("Batch integrand: in-place evaluation", cache.verbosity, :batch_mode)
            # quadgk only works with vector buffers. If the buffer is an array, we have to
            # turn it into a vector of arrays
            prototype = f.integrand_prototype
            _f = if prototype isa AbstractVector
                BatchIntegrand((y, u) -> f(y, u, p), similar(prototype))
            else
                fsize = size(prototype)[begin:(end - 1)]
                BatchIntegrand{Array{eltype(prototype), length(fsize)}}() do v, u
                    let y = similar(v, eltype(eltype(v)), fsize..., length(v))
                        f(y, u, p)
                        map!(collect, v, eachslice(y; dims = ndims(y)))
                    end
                    return
                end
            end
            val,
                err = quadgk(
                _f, lb, ub, segbuf = cache.cacheval, maxevals = maxiters,
                rtol = reltol, atol = abstol, order = alg.order, norm = alg.norm
            )
        else
            @SciMLMessage("Batch integrand: out-of-place evaluation", cache.verbosity, :batch_mode)
            prototype = f(typeof(mid)[], p)
            _f = if prototype isa AbstractVector
                BatchIntegrand((y, u) -> y .= f(u, p), prototype)
            else
                BatchIntegrand{Array{eltype(prototype), ndims(prototype) - 1}}() do v, u
                    y = f(u, p)
                    map!(collect, v, eachslice(y; dims = ndims(y)))
                    return
                end
            end
            val,
                err = quadgk(
                _f, lb, ub, segbuf = cache.cacheval, maxevals = maxiters,
                rtol = reltol, atol = abstol, order = alg.order, norm = alg.norm
            )
        end
    else
        if isinplace(f)
            @SciMLMessage("Using in-place evaluation", cache.verbosity, :batch_mode)
            result = f.integrand_prototype * mid   # result may have different units than prototype
            _f = (y, u) -> f(y, u, p)
            val,
                err = quadgk!(
                _f, result, lb, ub, segbuf = cache.cacheval,
                maxevals = maxiters,
                rtol = reltol, atol = abstol, order = alg.order, norm = alg.norm
            )
        else
            @SciMLMessage("Using out-of-place evaluation", cache.verbosity, :batch_mode)
            proto = f.integrand_prototype
            _f = u -> _check_integrand_output(f(u, p), proto)
            val,
                err = quadgk(
                _f, lb, ub, segbuf = cache.cacheval, maxevals = maxiters,
                rtol = reltol, atol = abstol, order = alg.order, norm = alg.norm
            )
        end
    end
    @SciMLMessage(lazy"QuadGKJL converged: val=$val, err=$err", cache.verbosity, :convergence_result)
    return SciMLBase.build_solution(prob, alg, val, err, retcode = ReturnCode.Success)
end

function init_cacheval(alg::HCubatureJL, prob::IntegralProblem)
    alg.buffer === nothing && return
    prototype = get_prototype(prob)
    lb, ub = map(x -> x isa Number ? tuple(x) : x, prob.domain)
    return HCubature.hcubature_buffer(x -> prototype, lb, ub; norm = alg.norm)
end
function __solvebp_call(
        cache::IntegralCache, alg::HCubatureJL, sensealg, domain, p;
        reltol = 1.0e-8, abstol = 0.0,
        maxiters = typemax(Int)
    )
    @SciMLMessage(
        lazy"HCubatureJL: starting multidimensional h-adaptive integration with reltol=$reltol, abstol=$abstol, initdiv=$(alg.initdiv)",
        cache.verbosity, :algorithm_selection
    )

    prob = build_problem(cache)
    lb, ub = domain
    f = cache.f

    if cache.cacheval !== nothing
        @SciMLMessage("Using pre-allocated buffer for HCubatureJL", cache.verbosity, :buffer_allocation)
    end

    if f isa BatchIntegralFunction
        throw(
            ArgumentError(
                "HCubatureJL does not support BatchIntegralFunction. " *
                    "Use an algorithm that supports batching such as QuadGKJL, VEGAS, " *
                    "CubatureJLh, CubatureJLp, CubaVegas, CubaSUAVE, CubaDivonne, or CubaCuhre."
            )
        )
    end
    @assert f isa IntegralFunction
    if isinplace(f)
        # allocate a new output array at each evaluation since HCubature.jl doesn't support
        # inplace ops
        prototype = f.integrand_prototype
        _f = let f = f.f
            u -> (y = similar(prototype); f(y, u, p); y)
        end
    else
        _f = let g = f.f, proto = f.integrand_prototype
            u -> _check_integrand_output(g(u, p), proto)
        end
    end

    val,
        err = if lb isa Number
        hquadrature(
            _f, lb, ub;
            rtol = reltol, atol = abstol, buffer = cache.cacheval,
            maxevals = maxiters, norm = alg.norm, initdiv = alg.initdiv
        )
    else
        ret = get_prototype(prob) * (prod(ub - lb) / 2) # this calculation for type stability with vector endpoints
        hcubature(
            _f, lb, ub;
            rtol = reltol, atol = abstol, buffer = cache.cacheval,
            maxevals = maxiters, norm = alg.norm,
            initdiv = alg.initdiv
        )::Tuple{typeof(ret), typeof(alg.norm(ret))}
    end
    @SciMLMessage(lazy"HCubatureJL converged: val=$val, err=$err", cache.verbosity, :convergence_result)
    return SciMLBase.build_solution(prob, alg, val, err, retcode = ReturnCode.Success)
end

function __solvebp_call(
        cache::IntegralCache, alg::VEGAS, sensealg, domain, p;
        reltol = 1.0e-4, abstol = 1.0e-4,
        maxiters = 1000
    )
    @SciMLMessage(
        lazy"VEGAS: starting Monte Carlo integration with nbins=$(alg.nbins), ncalls=$(alg.ncalls), maxiters=$maxiters",
        cache.verbosity, :algorithm_selection
    )

    prob = build_problem(cache)
    lb, ub = domain
    mid = (lb + ub) / 2
    f = prob.f

    if alg.seed !== nothing
        Random.seed!(alg.seed)
        @SciMLMessage(lazy"Random seed set to $(alg.seed)", cache.verbosity, :algorithm_selection)
    end
    if f isa BatchIntegralFunction
        @SciMLMessage("Using batch Monte Carlo sampling", cache.verbosity, :batch_mode)
        # MonteCarloIntegration v0.0.x passes points as rows of a matrix
        # MonteCarloIntegration v0.1 passes batches as a vector of views of
        # a matrix with points as columns of a matrix
        # see https://github.com/ranjanan/MonteCarloIntegration.jl/issues/16
        # This is an ugly hack that is compatible with both
        wrangle = x -> begin
            xx = eltype(x) <: SubArray ? parent(first(x)) : x'
            mid isa Number ? vec(xx) : xx
        end
        if isinplace(prob)
            # MonteCarloIntegration's `vegas` evaluates the integrand once per
            # iteration on `alg.ncalls` points, so the output buffer must hold
            # one value per point. When `max_batch` is smaller than the batch,
            # evaluate in chunks of at most `max_batch` points and assemble the
            # chunk outputs into the full-length result.
            front = size(prob.f.integrand_prototype)[begin:(end - 1)]
            nchunk = max(1, min(prob.f.max_batch, alg.ncalls))
            y = similar(prob.f.integrand_prototype, front..., nchunk)
            _f = x -> begin
                pts = wrangle(x)
                n = size(pts, ndims(pts))
                yfull = similar(prob.f.integrand_prototype, front..., n)
                if n <= nchunk
                    f(yfull, pts, p)
                else
                    pax = ntuple(_ -> (:), ndims(pts) - 1)
                    yax = ntuple(_ -> (:), length(front))
                    for s in 1:nchunk:n
                        e = min(s + nchunk - 1, n)
                        ychunk = similar(prob.f.integrand_prototype, front..., e - s + 1)
                        f(ychunk, pts[pax..., s:e], p)
                        yfull[yax..., s:e] .= ychunk
                    end
                end
                return vec(yfull)
            end
        else
            y = mid isa Number ? f(typeof(mid)[], p) :
                f(Matrix{eltype(mid)}(undef, length(mid), 0), p)
            _f = x -> vec(f(wrangle(x), p))
        end
    else
        if isinplace(prob)
            @assert prob.f.integrand_prototype isa
                AbstractArray{<:Real}&&length(prob.f.integrand_prototype) == 1 "VEGAS only supports Float64-valued integrands"
            y = similar(prob.f.integrand_prototype)
            _f = x -> (prob.f(y, mid isa Number ? only(x) : x, p); only(y))
        else
            y = prob.f(mid, p)
            _f = x -> only(prob.f(mid isa Number ? only(x) : x, prob.p))
        end
    end

    if f isa BatchIntegralFunction
        @assert prod(size(y)[begin:(end - 1)]) == 1&&eltype(y) <: Real "VEGAS only supports Float64-valued scalar integrands"
    else
        @assert _is_real_scalar(y) "VEGAS only supports Float64-valued scalar integrands"
    end

    ncalls = alg.ncalls
    out = vegas(
        _f, lb, ub, rtol = reltol, atol = abstol,
        maxiter = maxiters, nbins = alg.nbins, debug = alg.debug,
        ncalls = ncalls, batch = prob.f isa BatchIntegralFunction
    )
    val, err,
        chi = out isa Tuple ? out :
        (out.integral_estimate, out.standard_deviation, out.chi_squared_average)
    @SciMLMessage(lazy"VEGAS converged: val=$val, err=$err, χ²=$chi", cache.verbosity, :convergence_result)
    return SciMLBase.build_solution(prob, alg, val, err, chi = chi, retcode = ReturnCode.Success)
end

export QuadGKJL, HCubatureJL, VEGAS, VEGASMC, GaussLegendre, QuadratureRule,
    TrapezoidalRule, SimpsonsRule
export CubaVegas, CubaSUAVE, CubaDivonne, CubaCuhre
export CubatureJLh, CubatureJLp
export ArblibJL
export HAdaptiveIntegrationJL
export FastTanhSinhQuadratureJL
export ChangeOfVariables
export transformation_if_inf, transformation_tan_inf, transformation_cot_inf

include("precompile.jl")

end # module
