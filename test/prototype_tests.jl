using Integrals, QuadGK, Test

@testset "out-of-place integrand and integrand_prototype" begin
    proto = zeros(2)
    oop_scalar(u, p) = exp(-u^2)
    oop_vector(u, p) = [exp(-u^2), exp(-u^2)]
    iip!(y, u, p) = (@. y = exp(-u^2); nothing)

    # a scalar returned for an array-valued prototype is an error rather than a
    # silently scalar-valued integral (#249)
    @test_throws ArgumentError solve(
        IntegralProblem(IntegralFunction(oop_scalar, proto), (-Inf, Inf)), QuadGKJL()
    )

    # the array-valued integrand that matches the prototype is unchanged
    sol = solve(IntegralProblem(IntegralFunction(oop_vector, proto), (-Inf, Inf)), QuadGKJL())
    @test sol.u ≈ [sqrt(pi), sqrt(pi)]
    @test sol.u isa Vector{Float64}

    # an element type that differs from the prototype is not an error
    oop_f32(u, p) = Float32[exp(-u^2), exp(-u^2)]
    sol32 = solve(
        IntegralProblem(IntegralFunction(oop_f32, proto), (-Inf, Inf)), QuadGKJL()
    )
    @test sol32.u ≈ [sqrt(pi), sqrt(pi)]

    # the in-place path is unaffected
    sol_iip = solve(IntegralProblem(IntegralFunction(iip!, proto), (-Inf, Inf)), QuadGKJL())
    @test sol_iip.u ≈ [sqrt(pi), sqrt(pi)]

    # without a prototype nothing is checked and the scalar result is kept
    sol_noproto = solve(IntegralProblem(oop_scalar, (-Inf, Inf)), QuadGKJL())
    @test sol_noproto.u ≈ sqrt(pi)

    # the same check runs on the HCubatureJL path
    oop2d_scalar(u, p) = exp(-sum(abs2, u))
    oop2d_vector(u, p) = [prod(u), prod(u)]
    box = ([0.0, 0.0], [1.0, 1.0])
    @test_throws ArgumentError solve(
        IntegralProblem(IntegralFunction(oop2d_scalar, proto), box), HCubatureJL()
    )
    sol2d = solve(IntegralProblem(IntegralFunction(oop2d_vector, proto), box), HCubatureJL())
    @test sol2d.u ≈ [0.25, 0.25]
end
