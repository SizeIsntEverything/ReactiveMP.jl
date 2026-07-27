# Model builders shared by the backend differential tests and benchmarks.
#
# Everything here is assembled from ReactiveMP's own predefined nodes, so these files have no
# dependency on GraphPPL, RxInfer or any external model. Each builder returns
# `(variables, datavars, data)` where `variables` are the posteriors to compare.
#
# The three shapes are chosen for what they stress, not for coverage:
#
#   1. `gaussian_chain`  — deep sequential propagation and long equality chains.
#   2. `structured_vmp`  — multi-edge clusters, `MarginalMapping`, and the `reset_freshness!`
#                          deadlock hook (regression-guards commit bf32895f).
#   3. `high_degree_hub` — one variable of large degree, driving `EqualityChain`'s
#                          left/right cache.

using ReactiveMP, Rocket, BayesBase, ExponentialFamily, Distributions

const NODE_OPTIONS = ReactiveMP.FactorNodeActivationOptions(
    nothing, nothing, nothing, nothing, nothing, nothing
)

"""
    ModelSpec

What a builder hands back: the latent variables whose posteriors are compared, the data
variables to feed, and the observations to feed them.
"""
struct ModelSpec
    latents  :: Dict{Symbol, Any}
    datavars :: Vector{Any}
    data     :: Vector{Any}
    randoms  :: Vector{Any}
    nodes    :: Vector{Any}
    # Initial marginals, needed wherever a structured factorisation makes two clusters
    # depend on each other. Explicit rather than guessed: seeding the wrong functional form
    # fails deep inside a rule with an unhelpful error.
    inits    :: Vector{Pair{Any, Any}}
end

ModelSpec(latents, datavars, data, randoms, nodes) =
    ModelSpec(latents, datavars, data, randoms, nodes, Pair{Any, Any}[])

"""
    gaussian_chain(backend; length = 8)

A linear Gaussian state-space chain: `x[1] ~ N(0, 1)`, `x[k] ~ N(x[k-1], 1)`, with every
state observed through `y[k] ~ N(x[k], 1)`.

Exercises deep sequential propagation; every interior state has degree 3, so each one builds
an `EqualityChain`.
"""
function gaussian_chain(backend; length = 8)
    n = length
    randoms = Any[]
    nodes = Any[]
    datavars = Any[]
    data = Any[]

    xs = [randomvar(; backend = backend) for _ in 1:n]
    append!(randoms, xs)
    ys = [datavar(; backend = backend) for _ in 1:n]
    append!(datavars, ys)

    zero_ = constvar(0.0; backend = backend)
    one_ = constvar(1.0; backend = backend)

    push!(
        nodes,
        factornode(
            NormalMeanVariance,
            [(:out, xs[1]), (:μ, zero_), (:v, one_)],
            ((1, 2, 3),),
        ),
    )
    for k in 2:n
        push!(
            nodes,
            factornode(
                NormalMeanVariance,
                [(:out, xs[k]), (:μ, xs[k - 1]), (:v, one_)],
                ((1, 2, 3),),
            ),
        )
    end
    for k in 1:n
        push!(
            nodes,
            factornode(
                NormalMeanVariance,
                [(:out, ys[k]), (:μ, xs[k]), (:v, one_)],
                ((1, 2, 3),),
            ),
        )
        push!(data, 0.5 * k)
    end

    latents = Dict{Symbol, Any}(Symbol(:x, k) => xs[k] for k in 1:n)
    return ModelSpec(latents, datavars, data, randoms, nodes)
end

"""
    structured_vmp(backend; length = 6)

A Gaussian with unknown mean *and* unknown precision, where the observation node is
fully factorised as `q(x)q(m)q(τ)` — three clusters, each of which depends on the other two.

This is the shape that deadlocks if the mutual-refresh reset is missing: seeding the graph
with initial marginals implicitly consumes the `PushNew` freshness of every cluster, and
without [`ReactiveMP.reset_freshness!`](@ref) inference cannot advance past the seed. It
regression-guards commit `bf32895f`, "Fix structured VMP deadlock with 3+ mutually-dependent
clusters".
"""
function structured_vmp(backend; length = 6)
    n = length
    randoms = Any[]
    nodes = Any[]
    datavars = Any[]
    data = Any[]

    x = randomvar(; backend = backend)
    m = randomvar(; backend = backend)
    τ = randomvar(; backend = backend)
    push!(randoms, x, m, τ)

    zero_ = constvar(0.0; backend = backend)
    wide_ = constvar(100.0; backend = backend)
    shape_ = constvar(1.0; backend = backend)
    rate_ = constvar(1.0; backend = backend)
    one_ = constvar(1.0; backend = backend)

    push!(
        nodes,
        factornode(
            NormalMeanVariance,
            [(:out, m), (:μ, zero_), (:v, wide_)],
            ((1, 2, 3),),
        ),
    )
    push!(
        nodes,
        factornode(
            GammaShapeRate,
            [(:out, τ), (:α, shape_), (:β, rate_)],
            ((1, 2, 3),),
        ),
    )

    # Three mutually-dependent clusters: q(x)q(m)q(τ).
    push!(
        nodes,
        factornode(
            NormalMeanPrecision,
            [(:out, x), (:μ, m), (:τ, τ)],
            ((1,), (2,), (3,)),
        ),
    )

    ys = [datavar(; backend = backend) for _ in 1:n]
    append!(datavars, ys)
    for k in 1:n
        push!(
            nodes,
            factornode(
                NormalMeanVariance,
                [(:out, ys[k]), (:μ, x), (:v, one_)],
                ((1, 2, 3),),
            ),
        )
        push!(data, 1.0 + 0.25 * k)
    end

    latents = Dict{Symbol, Any}(:x => x, :m => m, :τ => τ)
    inits = Pair{Any, Any}[
        m => NormalMeanVariance(0.0, 100.0), τ => GammaShapeRate(1.0, 1.0)
    ]
    return ModelSpec(latents, datavars, data, randoms, nodes, inits)
end

"""
    high_degree_hub(backend; degree = 64)

One latent mean observed `degree` times. The hub variable's `EqualityChain` has to produce
`degree` cavity messages, each the product of all inbound messages but one, which is the
shape whose shared-frontier behaviour defeated the previous acceleration attempt.
"""
function high_degree_hub(backend; degree = 64)
    randoms = Any[]
    nodes = Any[]
    datavars = Any[]
    data = Any[]

    x = randomvar(; backend = backend)
    push!(randoms, x)

    zero_ = constvar(0.0; backend = backend)
    one_ = constvar(1.0; backend = backend)

    push!(
        nodes,
        factornode(
            NormalMeanVariance, [(:out, x), (:μ, zero_), (:v, one_)], ((1, 2, 3),)
        ),
    )

    for k in 1:degree
        y = datavar(; backend = backend)
        push!(datavars, y)
        push!(
            nodes,
            factornode(
                NormalMeanVariance,
                [(:out, y), (:μ, x), (:v, one_)],
                ((1, 2, 3),),
            ),
        )
        push!(data, sin(k))
    end

    return ModelSpec(Dict{Symbol, Any}(:x => x), datavars, data, randoms, nodes)
end

"""
    mv_hub(backend; degree = 64, dim = 32)

The multivariate analogue of [`high_degree_hub`](@ref): one latent `dim`-dimensional mean
observed `degree` times through `MvNormalMeanCovariance`.

Exists to separate two things the univariate models conflate. There, a gate carries ~80ns of
pointer-chasing, so any parallel or vectorised execution is dominated by overhead. Here each
rule does `dim`-dimensional matrix algebra, so the work per gate grows with `dim` and the
overhead ratio changes completely.
"""
function mv_hub(backend; degree = 64, dim = 32)
    randoms = Any[]
    nodes = Any[]
    datavars = Any[]
    data = Any[]

    x = randomvar(; backend = backend)
    push!(randoms, x)

    mean0 = constvar(zeros(dim); backend = backend)
    cov0 = constvar(diageye(dim); backend = backend)
    covy = constvar(diageye(dim); backend = backend)

    push!(
        nodes,
        factornode(
            MvNormalMeanCovariance,
            [(:out, x), (:μ, mean0), (:Σ, cov0)],
            ((1, 2, 3),),
        ),
    )

    for k in 1:degree
        y = datavar(; backend = backend)
        push!(datavars, y)
        push!(
            nodes,
            factornode(
                MvNormalMeanCovariance,
                [(:out, y), (:μ, x), (:Σ, covy)],
                ((1, 2, 3),),
            ),
        )
        push!(data, fill(sin(k), dim))
    end

    return ModelSpec(Dict{Symbol, Any}(:x => x), datavars, data, randoms, nodes)
end

const BACKEND_TEST_MODELS = [
    "linear gaussian chain" => (backend) -> gaussian_chain(backend),
    "structured VMP q(out, mu)q(tau)" => (backend) -> structured_vmp(backend),
    "high degree hub" => (backend) -> high_degree_hub(backend; degree = 16),
    "multivariate hub" => (backend) -> mv_hub(backend; degree = 8, dim = 8),
]

"""
    RuleFiringCounter

Counts `@rule` invocations via the callback machinery in `src/callbacks.jl`. Two backends
that agree on posteriors but disagree here are not equivalent: one of them is skipping work.
"""
mutable struct RuleFiringCounter
    count :: Int
    trace :: Vector{Tuple{Any, Any}}
end

RuleFiringCounter() = RuleFiringCounter(0, Tuple{Any, Any}[])

function counting_callbacks(counter::RuleFiringCounter)
    return (
        after_message_rule_call = function (event)
            mapping = event.mapping
            counter.count += 1
            push!(
                counter.trace,
                (
                    ReactiveMP.message_mapping_fform(mapping),
                    mapping.vtag,
                ),
            )
            return nothing
        end,
    )
end

"""
    run_model(builder, backend; iterations = 1)

Build, activate, drive and read back one model. Returns the requested posteriors plus the
number of rule firings observed.
"""
function run_model(builder, backend; iterations = 1, scheduled = false)
    counter = RuleFiringCounter()
    spec = builder(backend)

    options = ReactiveMP.FactorNodeActivationOptions(
        nothing, nothing, nothing, nothing, nothing, counting_callbacks(counter)
    )

    for variable in spec.randoms
        ReactiveMP.activate!(
            variable, ReactiveMP.RandomVariableActivationOptions()
        )
    end
    for variable in spec.datavars
        ReactiveMP.activate!(
            variable, ReactiveMP.DataVariableActivationOptions()
        )
    end
    for node in spec.nodes
        ReactiveMP.activate!(node, options)
    end

    # Structured factorisations need a seed to break the circular cluster dependency.
    for (variable, initial) in spec.inits
        ReactiveMP.set_initial_marginal!(variable, initial)
    end

    results = Dict{Symbol, Any}()
    handles = Dict{Symbol, Any}()
    for (key, variable) in spec.latents
        handles[key] = Ref{Any}(nothing)
        local slot = handles[key]
        subscribe!(
            ReactiveMP.get_stream_of_marginals(variable),
            (marginal) -> (slot[] = marginal; nothing),
        )
    end

    __start_backend!(backend)

    if scheduled
        # Compile after subscribing: liveness is defined relative to what has been asked for,
        # so a subscription added later would not be accounted for.
        for (variable, value) in zip(spec.datavars, spec.data)
            ReactiveMP.new_observation!(variable, value)
        end
        ReactiveMP.record_schedule!(backend) do
            for (variable, value) in zip(spec.datavars, spec.data)
                ReactiveMP.new_observation!(variable, value)
            end
        end
        ReactiveMP.derive_schedule!(backend)
    end

    for _ in 1:iterations
        for (variable, value) in zip(spec.datavars, spec.data)
            ReactiveMP.new_observation!(variable, value)
        end
        scheduled && ReactiveMP.run_iteration!(backend)
    end

    for (key, slot) in handles
        results[key] = slot[]
    end

    return (
        posteriors = results, firings = counter.count, trace = counter.trace
    )
end

__start_backend!(::RocketBackend) = nothing
__start_backend!(backend) = ReactiveMP.start!(backend)

"""
    isapprox_marginal(left, right; atol)

Compare two marginals by their data, tolerant of the numerically-equivalent Gaussian
parameterisations ReactiveMP moves between.
"""
function isapprox_marginal(left, right; atol = 1e-12)
    isnothing(left) && return isnothing(right)
    isnothing(right) && return false
    l = ReactiveMP.getdata(left)
    r = ReactiveMP.getdata(right)
    return isapprox_data(l, r; atol = atol)
end

isapprox_data(l::PointMass, r::PointMass; atol) =
    isapprox(mean(l), mean(r); atol = atol)

function isapprox_data(l, r; atol)
    return isapprox(mean(l), mean(r); atol = atol) &&
           isapprox(var(l), var(r); atol = atol)
end

"""
    free_energy_trajectory(builder, backend; iterations)

The Bethe free energy after each sweep. Only the finite part is summed: the per-term
`CountingReal` infinity counters come from `PointMass` entropies on observed edges and cancel
in the BFE, so carrying them would make every entry `Inf`.
"""
function free_energy_trajectory(builder, backend; iterations = 60)
    spec = builder(backend)
    options = ReactiveMP.FactorNodeActivationOptions(
        nothing, nothing, nothing, nothing, nothing, nothing
    )
    for variable in spec.randoms
        ReactiveMP.activate!(
            variable, ReactiveMP.RandomVariableActivationOptions()
        )
    end
    for variable in spec.datavars
        ReactiveMP.activate!(
            variable, ReactiveMP.DataVariableActivationOptions()
        )
    end
    for node in spec.nodes
        ReactiveMP.activate!(node, options)
    end
    for (variable, initial) in spec.inits
        ReactiveMP.set_initial_marginal!(variable, initial)
    end

    CT = ReactiveMP.CountingReal{Float64}
    terms = Any[]
    for node in spec.nodes
        push!(
            terms,
            ReactiveMP.score(
                CT, ReactiveMP.FactorBoundFreeEnergy(), node, nothing, nothing
            ),
        )
    end
    for variable in spec.randoms
        push!(
            terms,
            ReactiveMP.score(
                CT, ReactiveMP.VariableBoundEntropy(), variable, nothing
            ),
        )
    end

    accumulator = zeros(Float64, Base.length(terms))
    for (index, term) in enumerate(terms)
        local slot = index
        subscribe!(term, (value) -> (accumulator[slot] = value.value; nothing))
    end

    __start_backend!(backend)

    trajectory = Float64[]
    for _ in 1:iterations
        for (variable, value) in zip(spec.datavars, spec.data)
            ReactiveMP.new_observation!(variable, value)
        end
        push!(trajectory, sum(accumulator))
    end
    return trajectory
end

"""
    run_model_with_schedule(builder; iterations, prune)

Build on the static backend, compile a schedule with or without liveness pruning, and run.
Returns the posteriors and the schedule summary so a test can assert that pruning shrank the
schedule without changing any answer.
"""
function run_model_with_schedule(builder; iterations = 30, prune = true)
    backend = ReactiveMP.StaticBackend()
    spec = builder(backend)
    options = ReactiveMP.FactorNodeActivationOptions(
        nothing, nothing, nothing, nothing, nothing, nothing
    )
    for variable in spec.randoms
        ReactiveMP.activate!(
            variable, ReactiveMP.RandomVariableActivationOptions()
        )
    end
    for variable in spec.datavars
        ReactiveMP.activate!(
            variable, ReactiveMP.DataVariableActivationOptions()
        )
    end
    for node in spec.nodes
        ReactiveMP.activate!(node, options)
    end
    for (variable, initial) in spec.inits
        ReactiveMP.set_initial_marginal!(variable, initial)
    end

    handles = Dict{Symbol, Any}()
    for (key, variable) in spec.latents
        handles[key] = Ref{Any}(nothing)
        local slot = handles[key]
        subscribe!(
            ReactiveMP.get_stream_of_marginals(variable),
            (marginal) -> (slot[] = marginal; nothing),
        )
    end

    ReactiveMP.start!(backend)
    __drive!(spec)
    ReactiveMP.record_schedule!(backend) do
        __drive!(spec)
    end
    ReactiveMP.derive_schedule!(backend; prune = prune)

    for _ in 1:iterations
        __drive!(spec)
        ReactiveMP.run_iteration!(backend)
    end

    return (
        posteriors = Dict(k => v[] for (k, v) in handles),
        summary = ReactiveMP.schedule_summary(backend),
    )
end

function __drive!(spec::ModelSpec)
    for (variable, value) in zip(spec.datavars, spec.data)
        ReactiveMP.new_observation!(variable, value)
    end
    return nothing
end
