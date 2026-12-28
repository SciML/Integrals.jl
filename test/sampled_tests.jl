using Integrals, OffsetArrays, Test, Unitful
@testset "Sampled Integration" begin
    lb = 0.4
    ub = 1.1
    npoints = 1000

    grid1 = range(lb, ub, length = npoints)
    grid2 = rand(npoints) .* (ub - lb) .+ lb
    grid2 = [lb; sort(grid2); ub]

    grid3 = rand(npoints + 1) .* (ub - lb) .+ lb # also test odd number of points
    grid3 = [lb; sort(grid3); ub]

    exact_sols = [1 / 6 * (ub^6 - lb^6), sin(ub) - sin(lb)]
    for method in [TrapezoidalRule, SimpsonsRule]
        for grid in [grid1, grid2, grid3]
            for (i, f) in enumerate([x -> x^5, x -> cos(x)])
                exact = exact_sols[i]
                # single dimensional y
                y = f.(grid)
                prob = SampledIntegralProblem(y, grid)
                error = solve(prob, method()).u .- exact
                @test all(error .< 10^-4)

                # along dim=2
                y = f.([grid grid]')
                prob = SampledIntegralProblem(y, grid; dim = 2)
                error = solve(prob, method()).u .- exact
                @test all(error .< 10^-4)
            end
        end
    end

    # Uniform-grid SimpsonsRule end corrections overlap for n < 8 without small-n weights.
    @testset "SimpsonsRule small uniform grids" begin
        for T in (Float64, Float32, BigFloat)
            for n in 3:10
                x = range(zero(T), one(T); length = n)
                xv = collect(x)
                for y in (ones(T, n), xv .^ 2)
                    u_range = solve(SampledIntegralProblem(y, x), SimpsonsRule()).u
                    u_vec = solve(SampledIntegralProblem(y, xv), SimpsonsRule()).u
                    @test u_range ≈ u_vec
                end
                @test solve(SampledIntegralProblem(ones(T, n), x), SimpsonsRule()).u ≈ one(T)
                @test solve(SampledIntegralProblem(xv .^ 2, x), SimpsonsRule()).u ≈ one(T) / 3
                @test solve(SampledIntegralProblem(xv .^ 3, x), SimpsonsRule()).u ≈ one(T) / 4
            end
        end
        x = range(0, 1; length = 5)
        @inferred Integrals.find_weights(x, SimpsonsRule())
        @test Integrals.find_weights(x, SimpsonsRule()) isa Integrals.SimpsonUniformWeights
        @test_throws ArgumentError Integrals.find_weights(range(0, 1; length = 2), SimpsonsRule())
    end
end

@testset "1-D sampled reduction matches sequential reference sum" begin
    for N in (8, 100, 1000, 10_000)
        x = range(0.0, 1.0; length = N)
        xv = collect(x)
        y = sin.(x) .+ 0.1 .* collect(x)
        for (grid, alg) in (
                (x, TrapezoidalRule()),
                (xv, TrapezoidalRule()),
                (x, SimpsonsRule()),
                (xv, SimpsonsRule()),
            )
            cache = init(SampledIntegralProblem(y, grid), alg)
            w = cache.cacheval
            ref = w[1] * y[1]
            @inbounds for i in 2:length(y)
                ref += w[i] * y[i]
            end
            @test solve!(cache).u ≈ ref rtol = 1.0e-12
        end
    end
end

@testset "SimpsonsRule uniform 1-D is exact for cubics" begin
    for T in (Float32, Float64, ComplexF64, BigFloat), n in (8, 9, 12, 101, 1000)
        x = range(real(T)(0), real(T)(2); length = n)
        y = T[t^3 for t in x]
        sol = @inferred solve(SampledIntegralProblem(y, x), SimpsonsRule())
        @test sol.u ≈ T(4) rtol = 100 * eps(real(T))
        @test sol.u isa T
    end
end

# Signed periodic signal whose small net area is lost if long partial sums are formed
@testset "SimpsonsRule uniform 1-D preserves cancelling sums" begin
    d = 2.0f0^-14
    cycle = Float32[0, 0.5, 1, 0.5, 0, -0.5, -1 + d, -0.5]
    y = [zeros(Float32, 4); repeat(cycle, 2^16); zeros(Float32, 4)]
    x = range(0.0f0; step = 1.0f0, length = length(y))
    alg = SimpsonsRule()
    @test only(solve(SampledIntegralProblem(reshape(y, 1, :), x), alg).u) == 4.0f0
    @test solve(SampledIntegralProblem(y, x), alg).u == 4.0f0
end

@testset "SimpsonsRule uniform 1-D keeps the accumulator range and precision" begin
    alg = SimpsonsRule()
    cases = (
        (
            [zeros(Float16, 4); ones(Float16, 65_536); zeros(Float16, 4)],
            0:65_543, 65_536.0,
        ),
        (
            Float32[48, 0, 0, 0, -17, 2.0f0^-25, 0, 0, 0, 0],
            range(0.0f0; step = 1.0f0, length = 10), 2.0f0^-25,
        ),
    )
    for (y, x, expected) in cases
        @test only(solve(SampledIntegralProblem(reshape(y, 1, :), x), alg).u) == expected
        @test solve(SampledIntegralProblem(y, x), alg).u == expected
    end
end

@testset "SimpsonsRule uniform 1-D solve! does not allocate" begin
    x = range(0.0, 1.0; length = 101)
    cache = init(SampledIntegralProblem(x .^ 2, x), SimpsonsRule())
    solve!(cache)
    count_allocs(cache) = @allocated solve!(cache)
    count_allocs(cache)
    @test count_allocs(cache) == 0
end

@testset "Sampled integration with dimensional axes" begin
    data = ones(2, 3)
    axis = [0.0, 1.0, 2.0]u"m"

    prob = SampledIntegralProblem(data, axis; dim = 2)
    sol = solve(prob, TrapezoidalRule())

    @test sol.u == [2.0, 2.0]u"m"
end

@testset "Sampled integration with OffsetArrays" begin
    x = range(0, 1, length = 5)
    y = OffsetArray(ones(2, 5), 0:1, 1:5)
    sol = solve(SampledIntegralProblem(y, x; dim = 2), TrapezoidalRule())
    @test collect(sol.u) == [1.0, 1.0]

    yv = OffsetArray(ones(5), 0:4)
    xv = OffsetArray(collect(x), 0:4)
    solv = solve(SampledIntegralProblem(yv, xv), TrapezoidalRule())
    @test solv.u == 1.0
end

@testset "Caching interface" begin
    x = 0.0:0.1:1.0
    y = sin.(x)

    prob = SampledIntegralProblem(y, x)
    alg = TrapezoidalRule()

    cache = init(prob, alg)
    sol1 = solve!(cache)

    @test sol1 == solve(prob, alg)

    cache.y = cos.(x)   # use .= to update in-place
    sol2 = solve!(cache)

    @test sol2 == solve(SampledIntegralProblem(cache.y, cache.x), alg)

    cache.x = 0.0:0.2:2.0
    cache.y = sin.(cache.x)
    sol3 = solve!(cache)

    @test sol3 == solve(SampledIntegralProblem(cache.y, cache.x), alg)

    x = 0.0:0.1:1.0
    y = sin.(x) .* cos.(x')

    prob = SampledIntegralProblem(y, x)
    alg = TrapezoidalRule()

    cache = init(prob, alg)
    sol1 = solve!(cache)

    @test sol1 == solve(prob, alg)

    cache.dim = 1
    sol2 = solve!(cache)

    @test sol2 == solve(SampledIntegralProblem(y, x, dim = 1), alg)

    @testset "SimpsonsRule cache reuse across n = 8" begin
        alg = SimpsonsRule()
        for (n1, n2) in ((5, 11), (11, 5))
            x1 = range(0, 1; length = n1)
            cache = init(SampledIntegralProblem(ones(n1), x1), alg)
            @test solve!(cache).u ≈ 1
            x2 = range(0, 1; length = n2)
            cache.x = x2
            cache.y = ones(n2)
            @test solve!(cache).u ≈ 1
            @test solve!(cache).u == solve(SampledIntegralProblem(ones(n2), x2), alg).u
        end
    end
end

@testset "SampledIntegration dim=1 allocations" begin
    N = 10_000
    x = range(0.0, 1.0; length = N)
    Y = rand(N, 4)
    prob = SampledIntegralProblem(Y, x; dim = 1)
    alg = TrapezoidalRule()
    solve(prob, alg)
    count_allocs(prob, alg) = @allocated solve(prob, alg)
    @test count_allocs(prob, alg) < 2_000
end
