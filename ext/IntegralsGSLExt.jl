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

function SciMLBase.init(
        prob::IntegralProblem, alg::GSLIntegration{typeof(integration_cquad)};
        kwargs...)
    haskey(kwargs, :maxiters) &&
        throw(ArgumentError("GSLIntegration does not support maxiters"))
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

function Integrals.__solvebp_call(cache::IntegralCache,
        alg::GSLIntegration{typeof(integration_cquad)}, sensealg, domain, p;
        reltol = 1e-8, abstol = 1e-8)
    prob = Integrals.build_problem(cache)

    if !all(isone∘length, domain)
        error("GSLIntegration only accepts one-dimensional quadrature problems.")
    end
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
    a, b = map(Cdouble ∘ only, domain)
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
            gslf, a, b, abstol, reltol, getvalue(gslcache), result, abserr, nevals)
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
