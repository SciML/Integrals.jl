using Integrals, Test, ADTypes, Optim, TaylorDiff, PreallocationTools, ForwardDiff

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

@testset "Monomials at a zero node" begin
    rule = Integrals.GaussTuran(basis, -1.0, 1.0, 1, 1)
    @test only(rule.X) ≈ 0 atol = 1.0e-12
    for k in 0:3
        @test rule(x -> x^k) ≈ (1 - (-1)^(k + 1)) / (k + 1) atol = 1.0e-12
    end
end

@testset "Runtime powers in rule evaluation" begin
    multiplication_basis(x, j) = prod(_ -> x, 1:(j - 1); init = one(x))
    rule = Integrals.GaussTuran(multiplication_basis, -1.0, 1.0, 1, 1)
    @test only(rule.X) ≈ 0 atol = 1.0e-12
    @test rule(x -> x * x) ≈ 2 / 3
    apply_power(k) = rule(x -> x^k)
    @test apply_power(2) ≈ 2 / 3
end

@testset "Runtime power at a tiny offset" begin
    for s in 1:3
        @testset "s = $s" begin
            rule = Integrals.GaussTuran(
                basis, 0.0, 1.0, 1, s; optimization_options = Optim.Options(iterations = 0)
            )
            @test only(rule.X) == 0.5
            apply_power(k) = rule(x -> (x - 0.5 + 1.0e-170)^k)
            @test apply_power(2) ≈ 1 / 12
        end
    end
end

@testset "Two-node derivative rule" begin
    rule = Integrals.GaussTuran(basis, -1.0, 1.0, 2, 1)
    for k in 0:7
        @test rule(x -> x^k) ≈ (1 - (-1)^(k + 1)) / (k + 1) atol = 1.0e-12
    end
end

@testset "Basis row permutation" begin
    centered_basis(x, j) = j == 1 ? one(x) : x - 0.5
    reversed_basis(x, j) = centered_basis(x, 3 - j)
    reference = Integrals.GaussTuran(centered_basis, 0.0, 1.0, 1, 0)
    @test reference(identity) ≈ 0.5
    for X₀ in (nothing, [0.25])
        @testset "X₀ = $X₀" begin
            rule = Integrals.GaussTuran(reversed_basis, 0.0, 1.0, 1, 0; X₀)
            @test only(rule.X) ≈ 0.5
            @test rule(one) ≈ 1
            @test rule(identity) ≈ reference(identity)
        end
    end
end

@testset "Moment residual validation" begin
    @test_throws "moment residual" Integrals.GaussTuran(
        basis, 0.0, 1.0, 1, 0; w = x -> 2x, optimization_options = Optim.Options(iterations = 0)
    )

    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; w = zero)
    @test iszero(rule(x -> x^2))
    @test all(isfinite, ForwardDiff.gradient(rule.df.f, [0.5]))
    @test all(isfinite, ForwardDiff.hessian(rule.df.f, [0.5]))
end

@testset "Basis row scaling" begin
    scaled_basis(x, j) = j == 1 ? one(x) : 1.0e-14 * x
    unscaled = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; w = x -> 2x)
    scaled = Integrals.GaussTuran(scaled_basis, 0.0, 1.0, 1, 0; w = x -> 2x)
    @test unscaled(identity) ≈ 2 / 3
    @test scaled(identity) ≈ 2 / 3
    @test scaled(identity) ≈ unscaled(identity)

    # The second basis moment is zero, but its row still constrains the node.
    zero_moment_basis(x, j) = j == 1 ? one(x) : 1.0e-14 * (2x - 1)
    rule = Integrals.GaussTuran(zero_moment_basis, 0.0, 1.0, 1, 0; X₀ = [0.3])
    @test rule(identity) ≈ 1 / 2
end

@testset "Tiny weight and basis scales" begin
    for scale in (1.0, 1.0e-200)
        scaled_basis(x, j) = scale * basis(x, j)
        rule = Integrals.GaussTuran(scaled_basis, 0.0, 1.0, 1, 0; w = x -> 1.0e-200)
        @test rule(one) ≈ 1.0e-200 rtol = 1.0e-12
    end
end

@testset "Tiny interval" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0e-200, 1, 0)
    @test only(rule.X) ≈ 5.0e-201 rtol = 1.0e-12
    @test rule(one) ≈ 1.0e-200 rtol = 1.0e-12
end

@testset "Weight rescaling" begin
    b = 2.0e208
    scaled_basis(x, j) = (x / b)^(j - 1)
    w(x) = 1.0e100
    rule = Integrals.GaussTuran(scaled_basis, 0.0, b, 2, 0; w)
    @test all(isfinite, rule.A)
    @test all(a -> a ≈ 1.0e308, rule.A)
    @test rule(x -> 1.0e-308) ≈ 2
    @test_throws "restored quadrature weight is not finite" Integrals.GaussTuran(
        scaled_basis, 0.0, b, 1, 0; w
    )
end

@testset "Feasible nodes" begin
    outside_basis(x, j) = j == 1 ? one(x) : (x - 2) * (x - 4 / 9)
    options = Optim.Options(iterations = 0, show_warnings = false)
    @test_throws ArgumentError Integrals.GaussTuran(
        outside_basis, 0.0, 1.0, 1, 0; X₀ = [2.0], optimization_options = options
    )
    @test_throws ArgumentError Integrals.GaussTuran(
        basis, 0.0, 1.0, 1, 0; X₀ = [NaN], optimization_options = options
    )
    @test_throws ArgumentError Integrals.GaussTuran(
        basis, 0.0, 1.0, 2, 0; ε = 0.1, X₀ = [0.4, 0.45], optimization_options = options
    )

    rule = Integrals.GaussTuran(
        outside_basis, 0.0, 1.0, 1, 0; X₀ = [4 / 9], optimization_options = options
    )
    ext = Base.get_extension(Integrals, :IntegralsGaussTuranExt)
    Optim.minimizer(rule.res)[1] = 2.0
    @test_throws "optimizer returned infeasible nodes" ext.GaussTuranResult(
        rule.res, rule.cache, rule.df
    )
end

@testset "Callback types" begin
    generic_basis(x::Real, j) = j == 1 ? one(x) : x^(j - 1)
    typed_integrand(x::Float64) = x^2
    rule = Integrals.GaussTuran(generic_basis, 0.0, 1.0, 2, 0)
    @test rule(typed_integrand) ≈ 1 / 3
    derivative_rule = Integrals.GaussTuran(generic_basis, 0.0, 1.0, 1, 1)
    @test derivative_rule(x -> x^2) ≈ 1 / 3
end

@testset "Supported derivative order" begin
    premature_callback(x, j) = error("the basis should not be called for an unsupported order")
    @test_throws ArgumentError Integrals.GaussTuran(premature_callback, 0.0, 1.0, 1, 11)
end

@testset "Moment column scaling" begin
    monomial(x, j) = x^(j - 1)
    max_s = Sys.WORD_SIZE == 64 ? 10 : 6
    for (b, s) in ((1.0e-8, 1), (1.0f-3, 1), (1.0, max_s))
        @testset "Upper endpoint $b, s = $s" begin
            rule = Integrals.GaussTuran(monomial, zero(b), b, 1, s)
            for k in 0:(2s + 1)
                @test rule(x -> x^k) ≈ b^(k + 1) / (k + 1)
            end
            if s == max_s
                node = only(rule.X)
                apply_power(k) = rule(x -> (x - node + 1.0e-170)^k)
                @test apply_power(2) ≈ (node^3 + (b - node)^3) / 3
            end
        end
    end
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
        polynomial, Float16(0), Float16(1), 1, 1
    )
end

@testset "Mixed-precision initial nodes" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; X₀ = [0.3f0])
    @test rule.X isa Vector{Float64}
    @test only(rule.X) ≈ 0.5
    @test rule(identity) ≈ 0.5
end

@testset "Iterable initial nodes" begin
    rule = Integrals.GaussTuran(basis, 0.0, 1.0, 1, 0; X₀ = (0.5,))
    @test only(rule.X) ≈ 0.5
    @test rule(identity) ≈ 0.5
end

@testset "Moment integration budget" begin
    oscillatory_basis(x, j) = j == 1 ? one(x) : sin(700x)
    @test_throws "moment 2 integration error" Integrals.GaussTuran(
        oscillatory_basis, 0.0, 1.0, 1, 0;
        integration_kwargs = (; abstol = 0.0, reltol = 1.0e-12, maxiters = 15),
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
