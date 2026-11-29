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
