# Differential tests: the same factor graph is built on both backends, driven with the same
# observations, and required to agree.
#
# What is asserted, and why it is what it is:
#
#   * Converged posteriors and converged free energy must agree to 1e-12. This is the
#     contract the static backend promises — the same fixed point, bit-for-bit.
#
#   * Per-iteration free-energy *trajectories* are NOT asserted equal. Rocket publishes
#     clamped values and seeds lazily, during its depth-first subscription walk; the static
#     backend publishes them in one `start!` pass. For structured factorizations that leads to
#     a different intra-wave update order and therefore a different transient (measured: up to
#     0.046 on the structured model), converging to the identical value. Chasing Rocket's
#     incidental ordering is explicitly the mistake the previous acceleration attempt made.
#
#   * Rule firing counts must agree within a small band. This is a *work* check, not an
#     ordering check: it exists because a backend that silently skips required updates looks
#     better on both time and allocations while being wrong. The band is there because
#     `DeferredMessage` laziness makes the exact count order-dependent — a message toward an
#     unobserved data variable is forced under one order and not the other.

@testitem "backends: converged posteriors agree bit-for-bit" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    include("../testutilities.jl")
    include("models.jl")

    for (name, builder) in BACKEND_TEST_MODELS
        @testset "$name" begin
            reference = run_model(builder, RocketBackend(); iterations = 50)
            candidate = run_model(
                builder, ReactiveMP.StaticBackend(); iterations = 50
            )

            @test keys(reference.posteriors) == keys(candidate.posteriors)

            for key in keys(reference.posteriors)
                expected = reference.posteriors[key]
                actual = candidate.posteriors[key]
                @test !isnothing(actual)
                @test typeof(actual) === typeof(expected)
                @test isapprox_marginal(actual, expected; atol = 1e-12)
            end
        end
    end
end

@testitem "backends: converged free energy agrees bit-for-bit" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    include("../testutilities.jl")
    include("models.jl")

    for (name, builder) in BACKEND_TEST_MODELS
        @testset "$name" begin
            reference = free_energy_trajectory(
                builder, RocketBackend(); iterations = 60
            )
            candidate = free_energy_trajectory(
                builder, ReactiveMP.StaticBackend(); iterations = 60
            )

            @test length(reference) == length(candidate)
            # The converged value is the contract; the transient is not.
            @test isapprox(reference[end], candidate[end]; atol = 1e-12)
            # Both must actually be converging, otherwise comparing endpoints proves nothing.
            @test abs(reference[end] - reference[end - 1]) < 1e-8
            @test abs(candidate[end] - candidate[end - 1]) < 1e-8
        end
    end
end

@testitem "backends: static backend performs the same amount of work" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    include("../testutilities.jl")
    include("models.jl")

    for (name, builder) in BACKEND_TEST_MODELS
        @testset "$name" begin
            reference = run_model(builder, RocketBackend(); iterations = 10)
            candidate = run_model(
                builder, ReactiveMP.StaticBackend(); iterations = 10
            )

            # A 2% band absorbs `DeferredMessage` laziness jitter while still catching the
            # failure mode that matters: an "optimization" that drops a large fraction of the
            # required message updates. The previous attempt shipped one that halved the work
            # and passed every posterior check.
            @test candidate.firings >
                  0.98 * reference.firings
            @test candidate.firings < 1.02 * reference.firings
        end
    end
end

@testitem "backends: scheduled + pruned static execution matches Rocket" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    include("../testutilities.jl")
    include("models.jl")

    # The scheduled path deletes 45-85% of the recorded gates as dead. That is exactly the
    # shape of change that fooled the previous acceleration attempt — it looked faster on both
    # time and allocations while silently performing half the required updates. So this asserts
    # the answers, not the timings.
    for (name, builder) in BACKEND_TEST_MODELS
        @testset "$name" begin
            reference = run_model(builder, RocketBackend(); iterations = 50)
            candidate = run_model(
                builder,
                ReactiveMP.StaticBackend();
                iterations = 50,
                scheduled = true,
            )

            @test keys(reference.posteriors) == keys(candidate.posteriors)
            for key in keys(reference.posteriors)
                @test !isnothing(candidate.posteriors[key])
                @test isapprox_marginal(
                    candidate.posteriors[key],
                    reference.posteriors[key];
                    atol = 1e-12,
                )
            end
        end
    end
end

@testitem "backends: pruning removes gates but not answers" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    include("../testutilities.jl")
    include("models.jl")

    # Pruning must be a strict reduction that changes nothing observable. Comparing the pruned
    # schedule against the unpruned one isolates the pruning pass from every other difference.
    for (name, builder) in BACKEND_TEST_MODELS
        @testset "$name" begin
            unpruned = run_model_with_schedule(
                builder; iterations = 30, prune = false
            )
            pruned = run_model_with_schedule(
                builder; iterations = 30, prune = true
            )

            @test pruned.summary.gates <= unpruned.summary.gates
            for key in keys(unpruned.posteriors)
                @test isapprox_marginal(
                    pruned.posteriors[key],
                    unpruned.posteriors[key];
                    atol = 1e-12,
                )
            end
        end
    end
end
