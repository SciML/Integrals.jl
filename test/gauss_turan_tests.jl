using Integrals, Test, Optim, TaylorDiff, PreallocationTools, ForwardDiff

basis(x, j) = j == 1 ? 1.0 : x^(j - 1)

@testset "Unit interval" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 1)
    @test rule(x -> x^2) ≈ 1 / 3
    @test rule(x -> x^3) ≈ 1 / 4
    @test rule.A[1, 3] ≈ 1 / 24
end

@testset "Translated interval" begin
    a, b = 2.0, 3.0
    rule = @test_logs Integrals.GaussTuran(basis, a, b, 1, 1)
    node = only(rule.X)
    @test a < node < b
    @test node ≈ 2.5
    @test rule(x -> 1.0) ≈ b - a
    for k in 1:3
        @test rule(x -> x^k) ≈ (b^(k + 1) - a^(k + 1)) / (k + 1)
    end
end

@testset "Moment residual validation" begin
    centered_basis(x, j) = j == 1 ? one(x) : (x - 0.5)^2
    @test_throws "moment residual" Integrals.GaussTuran(centered_basis, 0.0, 1.0, 1, 0)
    @test_throws "moment residual" Integrals.GaussTuran(
        basis, 0.0, 1.0, 1, 0; w = x -> 2x, optimization_options = Optim.Options(iterations = 0)
    )

    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; w = zero)
    @test iszero(rule(x -> x^2))
    @test all(isfinite, ForwardDiff.gradient(rule.df.f, [0.5]))
    @test all(isfinite, ForwardDiff.hessian(rule.df.f, [0.5]))
end

@testset "Endpoint precision" begin
    polynomial(x, j) = j == 1 ? one(x) : x^(j - 1)
    rule32 = Integrals.GaussTuran(polynomial, 0.0f0, 1.0f0, 1, 1)
    @test rule32(x -> x^2) isa Float32
    @test rule32(x -> x^2) ≈ 1.0f0 / 3
    setprecision(BigFloat, 128) do
        rule = Integrals.GaussTuran(polynomial, BigFloat(0), BigFloat(1), 1, 1)
        @test rule(x -> x^2) isa BigFloat
        @test rule(x -> x^2) ≈ BigFloat(1) / 3 rtol = 100eps(BigFloat)
    end
    @test_throws ArgumentError Integrals.GaussTuran(
        polynomial, Float16(0), Float16(1), 1, 1)
end

@testset "Mixed-precision initial nodes" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; X₀ = [0.3f0])
    @test rule.X isa Vector{Float64}
    @test only(rule.X) ≈ 0.5
    @test rule(identity) ≈ 0.5
end

@testset "Moment integration budget" begin
    oscillatory_basis(x, j) = j == 1 ? one(x) : sin(700x)
    @test_throws "moment 2 integration error" Integrals.GaussTuran(
        oscillatory_basis, 0.0, 1.0, 1, 0;
        integration_kwargs = (; abstol = 0.0, reltol = 1e-12, maxiters = 15),
        optimization_options = Optim.Options(iterations = 0)
    )
end

@testset "Weighted two-node rule" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 2, 0; w = x -> 2x)
    @test 0 < rule.X[1] < rule.X[2] < 1
    for k in 0:3
        @test rule(x -> x^k) ≈ 2 / (k + 2)
    end
end

@testset "Rule ownership and callbacks" begin
    task = current_task()
    called_on_caller = Threads.Atomic{Bool}(true)
    function tracked_basis(x, j)
        current_task() === task || (called_on_caller[] = false)
        return basis(x, j)
    end
    rule = Integrals.GaussTuran(tracked_basis, 0.0, 1.0, 2, 0)
    @test called_on_caller[]
    weights = copy(rule.A)
    rule.df.f([0.2, 0.5])
    @test rule.A == weights
end
