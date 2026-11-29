using Integrals
using Cuba, Cubature, Arblib, GSL
using Test

gsl_cquad() = GSLIntegration(integration_cquad; wssize = 100)

@testset "GSL CQUAD" begin
    for (lb, ub) in ((1.0, 3.0), (3.0, 1.0))
        collected = Ref(false)
        f = (x, p) -> begin
            if !collected[]
                GC.gc()
                collected[] = true
            end
            return p * cos(100 * x)
        end
        f! = (y, x, p) -> (y[1] = f(x, p); nothing)
        p = 2.0
        expected = p * (sin(100 * ub) - sin(100 * lb)) / 100
        abstol = 1e-4
        cases = (("Scalar", f), ("In-place", IntegralFunction(f!, zeros(1))))
        for (label, integrand) in cases
            @testset "$label CQUAD from $lb to $ub" begin
                collected[] = false
                prob = IntegralProblem(integrand, (lb, ub), p)
                sol = solve(prob, gsl_cquad(); abstol = abstol, reltol = 0.0)
                @test sol.retcode == ReturnCode.Success
                @test sol.u ≈ expected atol=abstol rtol=0
                @test 0 <= sol.resid <= abstol
                @test collected[]
            end
        end
    end
end

@testset "GSL CQUAD regression tests" begin
    @testset "Convergence" begin
        prob = IntegralProblem((x, p) -> cos(1000x), (0.0, 1.0))
        alg = GSLIntegration(integration_cquad; wssize = 3)
        sol = solve(prob, alg; abstol = 1e-8, reltol = 0.0)
        @test sol.retcode == ReturnCode.ConvergenceFailure
        @test sol.resid > 1e-8

        prob = IntegralProblem((x, p) -> exp(x), (0.0, 1.0))
        sol = solve(prob, gsl_cquad(); abstol = 0.0, reltol = 1e-8)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ expm1(1.0) rtol=1e-8
        @test 0 <= sol.resid <= 1e-8 * abs(sol.u)
    end

    @testset "Native failure and cached outputs" begin
        prob = IntegralProblem((x, p) -> p ? inv(x^2) : x^2, (0.0, 1.0), false)
        cache = init(prob, gsl_cquad())
        sol = solve!(cache)
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ 1 / 3

        cache.p = true
        failed = solve!(cache)
        @test failed.retcode == ReturnCode.Failure
        @test isnan(failed.u) && isnan(failed.resid)

        cache.p = false
        recovered = solve!(cache)
        @test recovered.retcode == ReturnCode.Success
        @test recovered.u ≈ 1 / 3
    end

    @testset "Unrepresentable intervals" begin
        # The analytical integral is log(1.1), but the native midpoint overflows.
        prob = IntegralProblem((x, p) -> inv(x), (1e308, 1.1e308))
        @test_throws ArgumentError solve(prob, gsl_cquad())

        # The analytical integral is 1, but both bounds convert to the same Float64.
        lb = BigFloat(2)^54
        prob = IntegralProblem((x, p) -> 1.0, (lb, lb + 1))
        @test_throws ArgumentError solve(prob, gsl_cquad())

        for domain in (
            (big"1e309", big"2e309"), (-1e308, 1e308), (1.0, nextfloat(1.0)),
            (0.0, nextfloat(0.0, 3)), (nextfloat(BigFloat(1)), BigFloat(2)),
        )
            prob = IntegralProblem((x, p) -> 1.0, domain)
            @test_throws ArgumentError solve(prob, gsl_cquad())
        end

        prob = IntegralProblem((x, p) -> 1.0, (1.0, 1.0))
        sol = solve(prob, gsl_cquad())
        @test sol.retcode == ReturnCode.Success
        @test iszero(sol.u)
    end

    @testset "Tolerance validation" begin
        prob = IntegralProblem((x, p) -> x, (0.0, 1.0))
        for (abstol, reltol) in (
            (-1.0, 1e-8), (1e-8, -1.0), (NaN, 1e-8), (1e-8, Inf),
            (0.0, 0.0), (0.0, prevfloat(eps(Cdouble))), (big"1e400", 0.0)
        )
            @test_throws ArgumentError solve(prob, gsl_cquad(); abstol, reltol)
        end
    end

    @testset "Integrand finiteness" begin
        prob = IntegralProblem((x, p) -> 1e308, (0.0, 2.0))
        sol = solve(prob, gsl_cquad(); abstol = 0.0, reltol = 1e-8)
        @test sol.retcode == ReturnCode.Failure

        prob = IntegralProblem((x, p) -> NaN, (0.0, 1.0))
        sol = solve(prob, gsl_cquad())
        @test sol.retcode == ReturnCode.Failure

        prob = IntegralProblem((x, p) -> iszero(x) ? NaN : x^2, (0.0, 1.0))
        sol = solve(prob, gsl_cquad())
        @test sol.retcode == ReturnCode.Success
        @test sol.u ≈ 1 / 3
    end

    @testset "Vector points" begin
        f(x, p) = x isa Vector{Float64} && length(x) == 1 ? only(x)^2 : 0.0
        f!(y, x, p) = (y[1] = f(x, p); nothing)
        for integrand in (f, IntegralFunction(f!, zeros(1)))
            prob = IntegralProblem(integrand, ([0.0], [1.0]))
            sol = solve(prob, gsl_cquad())
            @test sol.retcode == ReturnCode.Success
            @test sol.u ≈ 1 / 3
        end
    end

    @testset "Maxiters forwarding" begin
        f(x, p) = x^2
        domain = (0.0, 1.0)
        alg = gsl_cquad()
        prob = IntegralProblem(f, domain)
        maxiters_error = ArgumentError("GSLIntegration does not support maxiters")
        @test_throws maxiters_error solve(prob, alg; maxiters = 1)
        @test_throws maxiters_error init(prob, alg; maxiters = 1)
        @test solve(prob, alg; maxiters = nothing).u ≈ 1 / 3
        @test solve!(init(prob, alg; maxiters = nothing)).u ≈ 1 / 3

        prob = IntegralProblem(f, domain; maxiters = 1)
        @test_throws maxiters_error solve(prob, alg)
        @test_throws maxiters_error solve(prob, alg; maxiters = nothing)
        @test_throws maxiters_error solve!(init(prob, alg))
        prob = IntegralProblem(f, domain; maxiters = nothing)
        @test solve(prob, alg).u ≈ 1 / 3

        cache = init(prob, alg)
        @test_throws maxiters_error Integrals.__solvebp_call(
            cache, alg, cache.sensealg, domain, cache.p; maxiters = 1)
        @test Integrals.__solvebp_call(
            cache, alg, cache.sensealg, domain, cache.p; maxiters = nothing).u ≈ 1 / 3
    end

    @testset "Constructor arguments" begin
        @test_throws ArgumentError GSLIntegration(integration_qags; wssize = 100)
        @test_throws ArgumentError GSLIntegration(integration_cquad)
        for wssize in (1, 2, 3.0, typemax(Csize_t))
            @test_throws ArgumentError GSLIntegration(integration_cquad; wssize)
        end
    end
end

max_dim_test = 2
max_nout_test = 2
reltol = 1e-3
abstol = 1e-3

algs = [QuadGKJL, HCubatureJL, CubatureJLh, CubatureJLp, #VEGAS, #CubaVegas,
    CubaSUAVE, CubaDivonne, CubaCuhre, ArblibJL, gsl_cquad]

alg_req = Dict(
    QuadGKJL => (nout = 1, allows_batch = true, min_dim = 1, max_dim = 1,
        allows_iip = true),
    HCubatureJL => (nout = Inf, allows_batch = false, min_dim = 1,
        max_dim = Inf, allows_iip = true),
    VEGAS => (nout = 1, allows_batch = true, min_dim = 2, max_dim = Inf,
        allows_iip = true),
    CubatureJLh => (nout = Inf, allows_batch = true, min_dim = 1,
        max_dim = Inf, allows_iip = true),
    CubatureJLp => (nout = Inf, allows_batch = true, min_dim = 1,
        max_dim = Inf, allows_iip = true),
    CubaVegas => (nout = Inf, allows_batch = true, min_dim = 1, max_dim = Inf,
        allows_iip = true),
    CubaSUAVE => (nout = Inf, allows_batch = true, min_dim = 1, max_dim = Inf,
        allows_iip = true),
    CubaDivonne => (nout = Inf, allows_batch = true, min_dim = 2,
        max_dim = Inf, allows_iip = true),
    CubaCuhre => (nout = Inf, allows_batch = true, min_dim = 2, max_dim = Inf,
        allows_iip = true),
    ArblibJL =>
        (nout = 1, allows_batch = false, min_dim = 1, max_dim = 1, allows_iip = true),
    gsl_cquad =>
        (nout = 1, allows_batch = false, min_dim = 1, max_dim = 1, allows_iip = true))

integrands = [
    (x, p) -> 1.0,
    (x, p) -> x isa Number ? cos(x) : prod(cos.(x)),
]
iip_integrands = [(dx, x, p) -> (dx .= f(x, p)) for f in integrands]

integrands_v = [(x, p, nout) -> collect(1.0:nout)
    (x, p, nout) -> integrands[2](x, p) * collect(1.0:nout)]
iip_integrands_v = [(dx, x, p, nout) -> (dx .= f(x, p, nout)) for f in integrands_v]

exact_sol = [
    (ndim, nout, lb, ub) -> prod(ub - lb),
    (ndim, nout, lb, ub) -> prod(sin.(ub) - sin.(lb)),
]

exact_sol_v = [
    (ndim, nout, lb, ub) -> prod(ub - lb) * collect(1.0:nout),
    (ndim, nout, lb, ub) -> exact_sol[2](ndim, nout, lb, ub) * collect(1:nout),
]

batch_f(f) = (pts, p) -> begin
    fevals = zeros(size(pts, ndims(pts)))
    for i in axes(pts, ndims(pts))
        x = pts isa Vector ? pts[i] : pts[:, i]
        fevals[i] = f(x, p)
    end
    fevals
end

batch_iip_f(f) = (fevals, pts, p) -> begin
    ax = axes(pts)
    for i in ax[end]
        x = pts[ax[begin:(end-1)]..., i]
        fevals[i] = f(x, p)
    end
    nothing
end

batch_f_v(f, nout) = (pts, p) -> begin
    fevals = zeros(nout, size(pts, ndims(pts)))
    for i in axes(pts, ndims(pts))
        x = pts isa Vector ? pts[i] : pts[:, i]
        fevals[:, i] .= f(x, p, nout)
    end
    fevals
end

# TODO ? check if pts is a vector or matrix
batch_iip_f_v(f, nout) = (fevals, pts, p) -> begin
    for i in 1:size(pts, 2)
        x = pts[:, i]
        fevals[:, i] .= f(x, p, nout)
    end
    nothing
end

@testset "Standard Single Dimension Integrands" begin
    lb, ub = (1.0, 3.0)
    nout = 1
    dim = 1
    for alg in algs
        if alg_req[alg].min_dim > 1
            continue
        end
        for i in 1:length(integrands)
            prob = IntegralProblem(integrands[i], lb, ub)
            @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
            sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
            @test sol.u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
        end
    end
end

@testset "Standard Integrands" begin
    nout = 1
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands)
            for dim in 1:max_dim_test
                lb, ub = (ones(dim), 3ones(dim))
                prob = IntegralProblem(integrands[i], lb, ub)
                if dim > req.max_dim || dim < req.min_dim
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                @test sol.u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
            end
        end
    end
end

@testset "In-place Standard Integrands" begin
    nout = 1
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(iip_integrands)
            for dim in 1:max_dim_test
                lb, ub = (ones(dim), 3ones(dim))
                prob = IntegralProblem(iip_integrands[i], lb, ub)
                if dim > req.max_dim || dim < req.min_dim
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                if sol.u isa Number
                    @test sol.u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
                else
                    @test sol.u≈[exact_sol[i](dim, nout, lb, ub)] rtol=1e-2
                end
            end
        end
    end
end

@testset "Batched Single Dimension Integrands" begin
    (lb, ub) = (1.0, 3.0)
    (dim, nout) = (1, 1)
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands)
            prob = IntegralProblem(batch_f(integrands[i]), lb, ub, batch = 1000)
            if req.min_dim > 1 || !req.allows_batch
                continue
            end
            @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
            sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
            @test sol.u[1]≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
        end
    end
end

@testset "Batched Standard Integrands" begin
    nout = 1
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands)
            for dim in 1:max_dim_test
                (lb, ub) = (ones(dim), 3ones(dim))
                prob = IntegralProblem(batch_f(integrands[i]), lb, ub, batch = 1000)
                if dim > req.max_dim || dim < req.min_dim || !req.allows_batch
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                if sol.u isa Number
                    @test sol.u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
                else
                    @test sol.u≈[exact_sol[i](dim, nout, lb, ub)] rtol=1e-2
                end
            end
        end
    end
end

@testset "In-Place Batched Standard Integrands" begin
    nout = 1
    for alg in algs
        req = req = alg_req[alg]
        for i in 1:length(iip_integrands)
            for dim in 1:max_dim_test
                (lb, ub) = (ones(dim), 3ones(dim))
                prob = IntegralProblem(batch_iip_f(integrands[i]), lb, ub, batch = 1000)
                if dim > req.max_dim || dim < req.min_dim || !req.allows_batch ||
                   !req.allows_iip
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                if sol.u isa Number
                    @test sol.u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
                else
                    @test sol.u≈[exact_sol[i](dim, nout, lb, ub)] rtol=1e-2
                end
            end
        end
    end
end

######## Vector Valued Integrands
@testset "Standard Single Dimension Vector Integrands" begin
    lb, ub = (1.0, 3.0)
    dim = 1
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands_v)
            for nout in 1:max_nout_test
                prob = IntegralProblem((x, p) -> integrands_v[i](x, p, nout), lb, ub,
                    nout = nout)
                if req.min_dim > 1 || req.nout < nout
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                if nout == 1
                    @test sol.u[1]≈exact_sol_v[i](dim, nout, lb, ub)[1] rtol=1e-2
                else
                    @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
                end
            end
        end
    end
end

@testset "Standard Vector Integrands" begin
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands_v)
            for dim in 1:max_dim_test
                lb, ub = (ones(dim), 3ones(dim))
                for nout in 1:max_nout_test
                    if dim > req.max_dim || dim < req.min_dim || req.nout < nout ||
                        alg() isa VEGAS # broken for integrand 2 due to sign problem?
                        continue
                    end
                    prob = IntegralProblem((x, p) -> integrands_v[i](x, p, nout), lb, ub,
                        nout = nout)
                    @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                    sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                    if nout == 1
                        @test sol.u[1]≈exact_sol_v[i](dim, nout, lb, ub)[1] rtol=1e-2
                    else
                        @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
                    end
                end
            end
        end
    end
end

@testset "In-place Standard Vector Integrands" begin
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(iip_integrands_v)
            for dim in 1:max_dim_test
                lb, ub = (ones(dim), 3ones(dim))
                for nout in 1:max_nout_test
                    prob = IntegralProblem((dx, x, p) -> iip_integrands_v[i](dx, x, p, nout),
                        lb, ub, nout = nout)
                    if dim > req.max_dim || dim < req.min_dim || req.nout < nout
                        continue
                    end
                    @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                    sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                    if nout == 1
                        @test sol.u[1]≈exact_sol_v[i](dim, nout, lb, ub)[1] rtol=1e-2
                    else
                        @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
                    end
                end
            end
        end
    end
end

@testset "Batched Single Dimension Vector Integrands" begin
    (lb, ub) = (1.0, 3.0)
    (dim, nout) = (1, 2)
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands_v)
            prob = IntegralProblem(batch_f_v(integrands_v[i], nout), lb, ub, batch = 1000,
                nout = nout)
            if req.min_dim > 1 || !req.allows_batch || req.nout < nout
                continue
            end
            @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
            sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
            @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
        end
    end
end

@testset "Batched Standard Vector Integrands" begin
    nout = 2
    for alg in algs
        req = alg_req[alg]
        for i in 1:length(integrands_v)
            for dim in 1:max_dim_test
                (lb, ub) = (ones(dim), 3ones(dim))
                prob = IntegralProblem(batch_f_v(integrands_v[i], nout), lb, ub,
                    batch = 1000,
                    nout = nout)
                if dim > req.max_dim || dim < req.min_dim || !req.allows_batch ||
                   req.nout < nout
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
            end
        end
    end
end

@testset "In-Place Batched Standard Vector Integrands" begin
    nout = 2
    for alg in algs
        req = req = alg_req[alg]
        for i in 1:length(iip_integrands_v)
            for dim in 1:max_dim_test
                (lb, ub) = (ones(dim), 3ones(dim))
                prob = IntegralProblem(batch_iip_f_v(integrands_v[i], nout), lb, ub,
                    batch = 10, nout = nout)
                if dim > req.max_dim || dim < req.min_dim || !req.allows_batch ||
                   !req.allows_iip || req.nout < nout
                    continue
                end
                @info "Alg = $alg, Integrand = $i, Dimension = $dim, Output Dimension = $nout"
                sol = solve(prob, alg(), reltol = reltol, abstol = abstol)
                @test sol.u≈exact_sol_v[i](dim, nout, lb, ub) rtol=1e-2
            end
        end
    end
end

@testset "Allowed keyword test" begin
    f(u, p) = sum(sin.(u))
    prob = IntegralProblem(f, ones(3), 3ones(3))
    @test_throws Integrals.CommonKwargError((:relztol => 1e-3, :abstol => 1e-3)) solve(prob,
        HCubatureJL();
        relztol = 1e-3,
        abstol = 1e-3)
end

@testset "Caching interface" begin
    lb, ub = (1.0, 3.0)
    p = NaN # the integrands don't actually use this
    nout = 1
    dim = 1
    for alg in algs
        if alg_req[alg].min_dim > 1
            continue
        end
        for i in 1:length(integrands)
            prob = IntegralProblem(integrands[i], lb, ub, p)
            cache = init(prob, alg(), reltol = reltol, abstol = abstol)
            @test solve!(cache).u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
            cache.lb = lb = 0.5
            @test solve!(cache).u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
            cache.ub = ub = 3.5
            @test solve!(cache).u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
            cache.p = Inf
            @test solve!(cache).u≈exact_sol[i](dim, nout, lb, ub) rtol=1e-2
        end
    end
end
