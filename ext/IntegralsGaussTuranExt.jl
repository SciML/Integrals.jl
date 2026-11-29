
module IntegralsGaussTuranExt
using Integrals
if isdefined(Base, :get_extension)
    using ADTypes: AutoForwardDiff
    using Optim
    using TaylorDiff
    using PreallocationTools
else
    using ..ADTypes: AutoForwardDiff
    using ..Optim
    using ..TaylorDiff
    using ..PreallocationTools
end

########################################################
## Computing Gauss-Turán quadrature rules

# TaylorDiff extracts derivatives using factorials of native integers.
const MAX_GAUSS_TURAN_S = Sys.WORD_SIZE == 64 ? 10 : 6

function DEFAULT_w(x::T)::T where {T}
    one(T)
end

"""
Cached data for the `GaussTuranLoss!` call.
"""
struct GaussTuranCache{T}
    n::Int
    s::Int
    N::Int
    a::T
    b::T
    ε::T
    rhs_upper::Vector{T}
    rhs_lower::Vector{T}
    M_upper_buffer::LazyBufferCache{typeof(identity)}
    M_lower_buffer::LazyBufferCache{typeof(identity)}
    X_buffer::LazyBufferCache{typeof(identity)}
    A_buffer::LazyBufferCache{typeof(identity)}
    function GaussTuranCache(
            n,
            s,
            N,
            a::T,
            b::T,
            ε::T,
            rhs_upper::Vector{T},
            rhs_lower::Vector{T}
    ) where {T}
        new{T}(
            n,
            s,
            N,
            a,
            b,
            ε,
            rhs_upper,
            rhs_lower,
            LazyBufferCache(),
            LazyBufferCache(),
            LazyBufferCache(),
            LazyBufferCache()
        )
    end
end

taylor_derivatives(f, x, ::Val{0}) = (f(x),)

function taylor_derivatives(f, x, order::Val{P}) where {P}
    series = TaylorScalar{P}(derivatives(f, x, one(x), order))
    return (
        TaylorDiff.value(series),
        ntuple(i -> TaylorDiff.extract_derivative(series, Val(i)), order)...
    )
end

"""
Function whose root defines the quadrature rule.
"""
function GaussTuranLoss!(f, ΔX::AbstractVector{T}, cache) where {T}
    (;
        n,
        s,
        N,
        a,
        rhs_upper,
        rhs_lower,
        M_upper_buffer,
        M_lower_buffer,
        A_buffer,
        X_buffer
    ) = cache
    M_upper = M_upper_buffer[ΔX, (N, N)]
    M_lower = M_lower_buffer[ΔX, (n, N)]
    A = A_buffer[ΔX, N]
    X = X_buffer[ΔX, n]

    # Compute X from ΔX
    cumsum!(X, ΔX)
    X .+= a

    # Evaluating f
    order = Val(2s)
    for (i, x) in enumerate(X)
        for j in 1:N
            M_upper[j, i:n:N] .= taylor_derivatives(x -> f(x, j), x, order)
        end
        for j in (N + 1):(N + n)
            M_lower[j - N, i:n:N] .= taylor_derivatives(x -> f(x, j), x, order)
        end
    end

    # Solving for A
    A .= M_upper \ rhs_upper

    # Computing output
    out = zero(eltype(ΔX))
    for i in eachindex(X)
        out_term = -rhs_lower[i]
        for j in eachindex(A)
            out_term += A[j] * M_lower[i, j]
        end
        out += out_term^2
    end
    return out
end

function check_moment_residuals(ΔX, weights, cache::GaussTuranCache{T}) where {T}
    (; n, N, rhs_upper, rhs_lower, M_upper_buffer, M_lower_buffer) = cache
    atol = 64eps(T)
    rtol = sqrt(eps(T))
    for (matrix, moments) in (
        (M_upper_buffer[ΔX, (N, N)], rhs_upper),
        (M_lower_buffer[ΔX, (n, N)], rhs_lower)
    )
        for (value, moment) in zip(matrix * weights, moments)
            residual = abs(value - moment)
            tolerance = max(atol, rtol * abs(moment))
            if !(isfinite(residual) && residual <= tolerance)
                error("GaussTuran construction failed: moment residual $residual must be finite and at most $tolerance")
            end
        end
    end
    return
end

function nodes_are_feasible(nodes, a, b, ε, spacing_ok)
    previous = a
    for x in nodes
        if !(isfinite(x) && a < x < b && spacing_ok(x - previous, ε))
            return false
        end
        previous = x
    end
    return spacing_ok(b - previous, ε)
end

"""
    Callable result object of the Gauss-Turán quadrature rule
    computation algorithm.
"""
struct GaussTuranResult{T, RType, dfType}
    X::Vector{T}
    A::Matrix{T}
    res::RType
    cache::GaussTuranCache
    df::dfType

    function GaussTuranResult(res, cache::GaussTuranCache{T}, df) where {T}
        (; A_buffer, s, n, N, a, b, ε) = cache
        ΔX = Optim.minimizer(res)
        X = cumsum(ΔX) .+ a
        nodes_are_feasible(X, a, b, ε, >=) ||
            error("GaussTuran construction failed: optimizer returned infeasible nodes")
        df.f(ΔX)
        weights = A_buffer[ΔX, N]
        check_moment_residuals(ΔX, weights, cache)
        A = reshape(copy(weights), n, 2s + 1)
        new{T, typeof(res), typeof(df)}(X, A, res, cache, df)
    end
end

"""
    rule(g)

Approximate the weighted integral of `g(x)` using its derivatives through order `2s`.
For `s = 0`, the rule calls `g` directly on the nodes.
"""
function (I::GaussTuranResult{T} where {T})(integrand)
    (; X, A, cache) = I
    (; s) = cache
    out = zero(eltype(X))
    order = Val(2s)
    for (i, x) in enumerate(X)
        derivs = taylor_derivatives(integrand, x, order)
        for (m, deriv) in enumerate(derivs)
            out += A[i, m] * deriv
        end
    end
    out
end

function gauss_turan_options(::Type{T}, options::Optim.Options) where {T}
    return Optim.Options(
        options;
        x_abstol = T(options.x_abstol),
        x_reltol = T(options.x_reltol),
        f_abstol = T(options.f_abstol),
        f_reltol = T(options.f_reltol),
        g_abstol = T(options.g_abstol),
        outer_x_abstol = T(options.outer_x_abstol),
        outer_x_reltol = T(options.outer_x_reltol),
        outer_f_abstol = T(options.outer_f_abstol),
        outer_f_reltol = T(options.outer_f_reltol),
        outer_g_abstol = T(options.outer_g_abstol)
    )
end

"""
    GaussTuran(f, a, b, n, s; w = DEFAULT_w, ε = nothing, X₀ = nothing,
        integration_kwargs = (;), optimization_options = nothing)

Load Optim, ForwardDiff, TaylorDiff, and PreallocationTools to enable this method.

Determine a quadrature rule

I(g) = ∑ₘ∑ᵢ Aₘᵢ * ∂ᵐ⁻¹g(xᵢ)         (m = 1, … 2s + 1, i = 1, …, n)

that approximates the weighted integral ₐ∫ᵇw(x)g(x)dx. Both endpoints must have the same
type `T`, which must be `Float32`, `Float64`, or `BigFloat`.

Method:

The equations

∑ₘ∑ᵢ Aₘᵢ * ∂ᵐ⁻¹fⱼ(xᵢ) = ₐ∫ᵇw(x)fⱼ(x)dx        j = 1, …, 2(s+1)n

define an overdetermined linear system M(X)A = b in the weights Aₘᵢ for a given X = (x₁, x₂, …, xₙ).
Before fitting, divide each equation by a fixed scale estimated from one QuadGK panel
of `abs(w(x) * f(x, j))`. If that estimate is zero, use a panel of `abs(f(x, j))`
instead. Each scale must be positive and finite.
We split the matrix M into a square upper part M_upper of size (2s+1)n x (2s+1)n and a lower part M_lower of size n x (2s+1)n,
and split b analogously. This gives A = M_upper⁻¹ * b_upper. Comparing the remaining
moments M_lower * A to b_lower yields the loss function

loss(X) = ||M_lower * A - b_lower||₂².

Construction requires each normalized moment residual to be finite and no larger
than `max(64eps(T), sqrt(eps(T)) * abs(normalized_moment))`.

We have the constraints that we want X to be ordered and in the interval (a, b). To achieve this, we formulate the loss
in terms of ΔX = (Δx₁, Δx₂, …, Δxₙ) = (x₁ - a, x₂ - x₁, …, xₙ - xₙ₋₁) on which we set the constraints

ε ≤ Δxᵢ ≤ b - a - nε     i = 1, …, n
nε ≤ ∑ΔX ≤ b - a - ε

Here ε is the minimum spacing between nodes and from each endpoint to its nearest
node. The initial spacings must exceed ε so the optimizer starts in the interior.

## Inputs

  - `f`: Basis callback `f(x, j)` returning fⱼ at x. It must support generic real
    inputs, including ForwardDiff duals and TaylorDiff scalars, and preserve their
    derivative information in its arithmetic. For example,
    `f(x::Real, j::Integer) = j == 1 ? one(x) : x^(j - 1)`.
  - `a`: Integration lower bound
  - `b`: Integration upper bound
  - `n`: The number of nodes in the quadrature rule
  - `s`: Integer from 0 through 10 on 64-bit platforms, or through 6 on 32-bit platforms.
    The highest derivative order used in the rule is `2s`.

## Keyword Arguments

  - `w`: the integrand weighting function, must have signature w(x::Number)::Number. Defaults to `w(x) = 1`.
  - `ε`: The minimum spacing between nodes and from the endpoints. Must be positive
    and less than `(b - a) / (n + 1)`. Defaults to `1e-3 * (b - a) / (n + 1)`.
  - `X₀`: The initial guess for the nodes. Defaults to uniformly distributed over (a, b).
  - `integration_kwargs`: Overrides the normalized moment tolerances `abstol = eps(T)`
    and `reltol = sqrt(eps(T))` and QuadGK's approximate evaluation limit
    `maxiters = 10_000` per moment. QuadGK can exceed this limit on its initial panel.
    Construction fails if a normalized moment estimate does not meet the requested tolerances.
  - `optimization_options`: An `Optim.Options` object for finding the nodes. Defaults to
    `Optim.Options(; g_abstol = eps(T))`.
"""
function Integrals.GaussTuran(
        f,
        a::T,
        b::T,
        n,
        s;
        w = DEFAULT_w,
        ε = nothing,
        X₀ = nothing,
        integration_kwargs::NamedTuple = (;),
        optimization_options::Union{Nothing, Optim.Options} = nothing
) where {T <: AbstractFloat}
    T in (Float32, Float64, BigFloat) ||
        throw(ArgumentError("GaussTuran endpoints must be Float32, Float64, or BigFloat"))
    n isa Integer && n > 0 || throw(ArgumentError("n must be a positive integer"))
    s isa Integer && 0 <= s <= MAX_GAUSS_TURAN_S ||
        throw(ArgumentError("s must be an integer between 0 and $MAX_GAUSS_TURAN_S"))
    s = Int(s)
    width = b - a
    isfinite(width) && width > 0 ||
        throw(ArgumentError("GaussTuran requires a finite interval with a < b"))
    ε = T(isnothing(ε) ? 1e-3 * width / (n + 1) : ε)
    0 < ε < width / (n + 1) ||
        throw(ArgumentError("ε must be positive and less than (b - a) / (n + 1)"))

    # Initial guess
    if isnothing(X₀)
        X₀ = collect(range(a, b, length = n + 2)[2:(end - 1)])
    else
        length(X₀) == n || throw(ArgumentError("X₀ must contain $n nodes"))
        X₀ = Vector{T}(X₀)
    end
    nodes_are_feasible(X₀, a, b, ε, >) ||
        throw(ArgumentError("X₀ must contain finite interior nodes with all spacings greater than ε"))
    ΔX₀ = diff(X₀)
    pushfirst!(ΔX₀, X₀[1] - a)

    # Integrate the normalized weighted basis functions.
    settings = merge((; abstol = eps(T), reltol = sqrt(eps(T)), maxiters = 10_000), integration_kwargs)
    (; abstol, reltol, maxiters) = settings
    all(tol -> isfinite(tol) && tol >= 0, (abstol, reltol)) ||
        throw(ArgumentError("moment integration tolerances must be finite and nonnegative"))
    maxiters isa Integer && maxiters > 0 ||
        throw(ArgumentError("the moment integration evaluation limit must be a positive integer"))
    quadrature = QuadGKJL()
    weighted_basis(x, j) = T(w(x) * f(x, j))
    function panel_integral(integrand, j)
        prob = IntegralProblem{false}(integrand, (a, b), j)
        return solve(prob, quadrature; maxiters = 1).u
    end
    N = (2s + 1) * n
    scales = map(1:(N + n)) do j
        scale = panel_integral((x, k) -> abs(weighted_basis(x, k)), j)
        if iszero(scale)
            scale = panel_integral((x, k) -> abs(T(f(x, k))), j)
        end
        isfinite(scale) && scale > 0 ||
            error("GaussTuran construction failed: basis row $j has no positive finite scale")
        return scale
    end
    normalized_basis(x, j) = f(x, j) / scales[j]
    integrand(x, j) = weighted_basis(x, j) / scales[j]
    function integrate(j)
        prob = IntegralProblem{false}(integrand, (a, b), j)
        res = solve(prob, quadrature; settings...)
        tolerance = max(abstol, reltol * abs(res.u))
        if !(isfinite(res.u) && isfinite(res.resid) && res.resid <= tolerance)
            error("GaussTuran construction failed: moment $j integration error $(res.resid) did not meet tolerance $tolerance within the evaluation budget")
        end
        return res.u
    end
    rhs_upper = [integrate(j) for j in 1:N]
    rhs_lower = [integrate(j) for j in (N + 1):(N + n)]

    # Solving constrained non linear problem for ΔX, see
    # https://julianlsolvers.github.io/Optim.jl/stable/examples/generated/ipnewton_basics/

    # The cache for evaluating GaussTuranLoss
    cache = GaussTuranCache(n, s, N, a, b, ε, rhs_upper, rhs_lower)

    # The function whose root defines the quadrature rule
    # Note: the optimization method requires a Hessian,
    # which brings the highest order derivative required to 2s + 2
    func(ΔX) = GaussTuranLoss!(normalized_basis, ΔX, cache)
    df = TwiceDifferentiable(func, ΔX₀; autodiff = AutoForwardDiff())

    # The constraints on ΔX
    ΔX_lb = fill(ε, length(ΔX₀))
    ΔX_ub = fill(width - n * ε, length(ΔX₀))

    # Defining the variable and constraints nε ≤ ∑ΔX ≤ b - a - ε
    sum_variable!(c, ΔX) = (c[1] = sum(ΔX); c)
    sum_jacobian!(J, ΔX) = (J[1, :] .= one(eltype(ΔX)); J)
    sum_hessian!(H, ΔX, λ) = nothing
    sum_lb = [n * ε]
    sum_ub = [width - ε]
    constraints = TwiceDifferentiableConstraints(
        sum_variable!,
        sum_jacobian!,
        sum_hessian!,
        ΔX_lb,
        ΔX_ub,
        sum_lb,
        sum_ub
    )

    # Solve for the quadrature rule by minimizing the loss function
    if isnothing(optimization_options)
        optimization_options = Optim.Options(; g_abstol = eps(T))
    end
    options = gauss_turan_options(T, optimization_options)
    res = Optim.optimize(df, constraints, ΔX₀, IPNewton(), options)

    GaussTuranResult(res, cache, df)
end

end # module IntegralsGaussTuranExt
