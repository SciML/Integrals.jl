module IntegralsGSLExt

using GSL
using Integrals
using Integrals: IntegralCache

function Integrals.check_gsl_integration(::typeof(integration_cquad), wssize)
    wssize isa Integer && wssize >= 3 ||
        throw(ArgumentError("CQUAD requires an integer wssize of at least 3"))
    wssize <= typemax(Csize_t) ÷ sizeof(GSL.gsl_integration_cquad_ival) ||
        throw(ArgumentError("wssize is too large for CQUAD"))
    return nothing
end

function check_cquad_maxiters(maxiters)
    isnothing(maxiters) || throw(ArgumentError("GSLIntegration does not support maxiters"))
    return nothing
end

function SciMLBase.init(
        prob::IntegralProblem, alg::GSLIntegration{typeof(integration_cquad)};
        kwargs...)
    check_cquad_maxiters(get(kwargs, :maxiters, nothing))
    return invoke(
        SciMLBase.init, Tuple{IntegralProblem, SciMLBase.AbstractIntegralAlgorithm},
        prob, alg; kwargs...)
end

mutable struct GSLCache{T}
    value::T
end
getvalue(cache::GSLCache) = cache.value

function Integrals.init_cacheval(alg::GSLIntegration{typeof(integration_cquad)}, prob::IntegralProblem)
    ws = integration_cquad_workspace_alloc(alg.kws.wssize)
    ws == C_NULL && throw(OutOfMemoryError())
    gslcache = GSLCache(ws)
    finalizer(integration_cquad_workspace_free∘getvalue, gslcache)
    result = Cdouble[0]
    abserr = Cdouble[0]
    nevals = C_NULL # Csize_t[0]
    return (; gslcache, result, abserr, nevals)
end

function cquad_callback(x, params)
    f = unsafe_load(Ptr{Any}(params))
    return f(x)
end

function cquad_double(x, name)
    if x isa Real
        value = try
            Cdouble(x)
        catch err
            err isa Union{InexactError, OverflowError, MethodError} || rethrow()
            NaN
        end
        isfinite(value) && return value
    end
    throw(ArgumentError("CQUAD requires $name to be convertible to a finite Float64"))
end

function cquad_bounds(domain)
    lb, ub = map(only, domain)
    a = cquad_double(lb, "the first bound")
    b = cquad_double(ub, "the second bound")
    (a == lb && b == ub) ||
        throw(ArgumentError("CQUAD bounds must be exactly representable as Float64"))

    # GSL adds and subtracts the endpoints of each subinterval before halving.
    max(abs(a), abs(b)) <= floatmax(Cdouble) / 2 ||
        throw(ArgumentError("These bounds can overflow CQUAD's midpoint or width calculation"))
    midpoint = (a + b) / 2
    width = abs(b - a)
    if a != b && (!(min(a, b) < midpoint < max(a, b)) || 2 * (width / 2) != width)
        throw(ArgumentError("CQUAD cannot represent the interval midpoint and width in Float64"))
    end
    return a, b
end

function cquad_tolerances(abstol, reltol)
    epsabs = cquad_double(abstol, "abstol")
    epsrel = cquad_double(reltol, "reltol")
    (abstol >= 0 && reltol >= 0) ||
        throw(ArgumentError("CQUAD tolerances must be nonnegative"))
    (epsabs > 0 || epsrel >= eps(Cdouble)) ||
        throw(ArgumentError("CQUAD requires positive abstol or reltol of at least eps(Float64)"))
    return epsabs, epsrel
end

function Integrals.__solvebp_call(cache::IntegralCache,
        alg::GSLIntegration{typeof(integration_cquad)}, sensealg, domain, p;
        reltol = 1e-8, abstol = 1e-8, maxiters = nothing)
    check_cquad_maxiters(maxiters)
    check_cquad_maxiters(get(cache.prob_kwargs, :maxiters, nothing))
    epsabs, epsrel = cquad_tolerances(abstol, reltol)

    if !all(isone∘length, domain)
        error("GSLIntegration only accepts one-dimensional quadrature problems.")
    end
    a, b = cquad_bounds(domain)
    prob = Integrals.build_problem(cache)
    @assert prob.f isa IntegralFunction

    lb = first(domain)
    point = lb isa Number ? identity : x -> map(_ -> x, lb)

    f = if isinplace(prob)
        @assert isone(length(prob.f.integrand_prototype)) "GSL only supports scalar, real-valued integrands"
        y = similar(prob.f.integrand_prototype, Cdouble)
        x -> (prob.f(y, point(x), p); only(y))
    else
        x -> Cdouble(only(prob.f(point(x), p)))
    end
    reversed = a > b
    if reversed
        a, b = b, a
    end

    ptr = @cfunction(cquad_callback, Cdouble, (Cdouble, Ptr{Cvoid}))
    saw_finite = Ref(false)
    context = Ref{Any}(x -> begin
        value = f(x)
        saw_finite[] |= isfinite(value)
        return value
    end)
    (; gslcache, result, abserr, nevals) = cache.cacheval
    status = GC.@preserve context gslcache begin
        gslf = gsl_function(ptr, Base.unsafe_convert(Ptr{Any}, context))
        integration_cquad(
            gslf, a, b, epsabs, epsrel, getvalue(gslcache), result, abserr, nevals)
    end
    if status != GSL_SUCCESS || !saw_finite[]
        return SciMLBase.build_solution(prob, alg, NaN, NaN; retcode = ReturnCode.Failure)
    end

    value, estimate = only(result), only(abserr)
    retcode = if !isfinite(value) || !isfinite(estimate) || estimate < 0
        ReturnCode.Failure
    elseif estimate <= max(abstol, reltol * abs(value))
        ReturnCode.Success
    else
        ReturnCode.ConvergenceFailure
    end
    return SciMLBase.build_solution(prob, alg, reversed ? -value : value, estimate; retcode)
end

end
