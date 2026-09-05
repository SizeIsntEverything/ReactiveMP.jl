export AbstractMessage, Message, DeferredMessage
export getdata, is_clamped, is_initial, as_message

using Distributions
using Rocket

import Rocket: getrecent
import Base: ==, *, +, ndims, precision, length, size, show
import BayesBase: prod

"""
An abstract supertype for all concrete message types.
"""
abstract type AbstractMessage end

"""
    Message(data, is_clamped, is_initial[, annotations])

An implementation of a message in variational message passing framework.

# Arguments
- `data::D`: message always holds some data object associated with it, which is usually a probability distribution, but can also be an arbitrary function
- `is_clamped::Bool`, specifies if this message was the result of constant computations (e.g. clamped constants)
- `is_initial::Bool`, specifies if this message was used for initialization
- `annotations::AnnotationDict`: optional annotation dictionary carrying extra metadata (e.g. log-scale, input arguments). Defaults to an empty `AnnotationDict()`.

# Example

```jldoctest
julia> distribution = Gamma(10.0, 2.0)
Distributions.Gamma{Float64}(α=10.0, θ=2.0)

julia> message = Message(distribution, false, true)
Message(Distributions.Gamma{Float64}(α=10.0, θ=2.0))

julia> mean(message)
20.0

julia> getdata(message)
Distributions.Gamma{Float64}(α=10.0, θ=2.0)

julia> is_clamped(message)
false

julia> is_initial(message)
true

```

# Equality

`==` compares `data`, `is_clamped` and `is_initial`, but **not** `annotations`. Two messages
carrying the same distribution are equal even when their annotations differ — including
`:logscale`, which underpins free-energy bookkeeping:

```jldoctest
julia> using ReactiveMP, BayesBase, ExponentialFamily

julia> a = Message(NormalMeanVariance(0.0, 1.0), false, false);

julia> b = Message(NormalMeanVariance(0.0, 1.0), false, false);

julia> ReactiveMP.annotate!(ReactiveMP.getannotations(b), :logscale, 42.0);

julia> a == b
true

julia> ReactiveMP.getannotations(a) == ReactiveMP.getannotations(b)
false

```

This is intentional: annotations are out-of-band metadata about *how* a message was computed,
not part of the belief the message represents. Compare `getannotations` explicitly when you
need annotation-sensitive equality.
"""
mutable struct Message{D} <: AbstractMessage    # `mutable` structure here appears to be more performance
    const data        :: D                      # in `RxInfer` benchmarks
    const is_clamped  :: Bool                   # could be revised at some point though
    const is_initial  :: Bool
    const annotations :: AnnotationDict
end

Message(data, is_clamped::Bool, is_initial::Bool) =
    Message(data, is_clamped, is_initial, AnnotationDict())

"""
    as_message(::AbstractMessage)

A function that converts an abstract message to an instance of `Message`.
"""
function as_message end

as_message(message::Message) = message

"""
    getdata(message::Message)    

Returns `data` associated with the `message`.
"""
getdata(message::Message) = message.data

"""
    is_clamped(message::Message)

Checks if `message` is clamped or not.
"""
is_clamped(message::Message) = message.is_clamped

"""
    is_initial(message::Message)

Checks if `message` is initial or not.
"""
is_initial(message::Message) = message.is_initial

"""
    getannotations(message::Message)

Returns the [`AnnotationDict`](@ref) associated with the `message`.
"""
getannotations(message::Message) = message.annotations

typeofdata(message::Message) = typeof(getdata(message))

getdata(messages::NTuple{N, <:Message}) where {N} = map(getdata, messages)
getdata(messages::AbstractArray{<:Message})       = map(getdata, messages)

function show(io::IO, message::Message)
    print(io, "Message(", getdata(message), ")")
    ann = getannotations(message)
    if !isempty(ann)
        print(io, " with ", ann)
    end
end

# We need this dummy method as Julia is not smart enough to 
# do that automatically if `data` is mutable
function Base.:(==)(left::Message, right::Message)
    return left.is_clamped == right.is_clamped &&
           left.is_initial == right.is_initial &&
           left.data == right.data
end

"""
    MessageProductContext(kwargs...)

The structure that defines the context for the product of **two** messages within ReactiveMP.
The product is executed with the [`ReactiveMP.compute_product_of_messages`](@ref) function and 
uses the `BayesBase.prod` under the hood. See BayesBase product API documentation for detailed description.

The following `kwargs` are supported:
- `prod_constraint`: defines the first argument for the `BayesBase.prod` function (default is `BayesBase.GenericProd`)
- `form_constraint`: defines the form constraint to be applied on the result of computation, default is [`ReactiveMP.UnspecifiedFormConstraint`](@ref)
- `form_constraint_check_strategy`: defines the strategy to check the specified form constraint, either [`ReactiveMP.FormConstraintCheckLast`](@ref) or [`ReactiveMP.FormConstraintCheckEach`](@ref), default is [`ReactiveMP.FormConstraintCheckLast`](@ref)
    + [`ReactiveMP.FormConstraintCheckLast`](@ref) will only call [`ReactiveMP.constrain_form`](@ref) at the end of the `[ReactiveMP.compute_product_of_messages]`
    + [`ReactiveMP.FormConstraintCheckEach`](@ref) will call [`ReactiveMP.constrain_form`](@ref) at each of the [`ReactiveMP.compute_product_of_two_messages`](@ref)
- `fold_strategy`: defines the strategy (or simply speaking the direction) of the messages product for [`ReactiveMP.compute_product_of_messages`](@ref), default is [`MessagesProductFromLeftToRight`](@ref). Can be a custom function that accepts a `variable`, `context` and collection of `messages` and does arbitrary order, but still needs to call the [`ReactiveMP.compute_product_of_two_messages`](@ref) under the hood (unless you do some experimental stuff). By the way it is called __fold__ to reflect the computer science term with "left-fold" or "right-fold" (and we use the builtin Julia `foldl` and `foldr` functions for that).
- `callbacks`: callbacks handler, see [`ReactiveMP.invoke_callback`](@ref) for more details.

See also: [`ReactiveMP.compute_product_of_messages`](@ref), [`ReactiveMP.compute_product_of_two_messages`]
"""
Base.@kwdef struct MessageProductContext{C, F, S, L, N, A}
    prod_constraint::C = BayesBase.GenericProd()
    form_constraint::F = UnspecifiedFormConstraint()
    form_constraint_check_strategy::S = FormConstraintCheckLast()
    fold_strategy::L = MessagesProductFromLeftToRight()
    annotations::N = nothing
    callbacks::A = nothing
end

function Base.show(io::IO, ctx::MessageProductContext)
    print(io, "MessageProductContext(strategy=")
    show(io, ctx.form_constraint_check_strategy)
    print(io, ", fold=")
    show(io, ctx.fold_strategy)
    if !get(io, :compact, false)
        print(io, ", form_constraint=")
        show(io, ctx.form_constraint)
        print(io, ", prod_constraint=")
        show(io, ctx.prod_constraint)
    end
    print(io, ")")
    return nothing
end

"""
    compute_product_of_two_messages(variable::AbstractVariable, context::MessageProductContext, left::Message, right::Message)

Computes the product of two messages `left` and `right` for a given `variable` using the provided `context`.
Returns a new message with the result of the multiplication (not necessarily normalized).
Applies `context.form_constraint` if `context.form_constraint_check_strategy` is set to [`ReactiveMP.FormConstraintCheckEach`](@ref).

The `variable` argument identifies which variable this product is being computed for, which is useful for callbacks (see [`ReactiveMP.BeforeProductOfTwoMessagesEvent`](@ref)).

## `is_clamped` and `is_initial`

The [`ReactiveMP.Message`](@ref) carries the `is_clamped` and `is_initial` flags.
The rules for the product are the following:
- If both messages are clamped, the result is clamped, OR
- If both messages are either clamped or initial, the result is initial, OR
- The result is neither clamped nor initial

See: [`ReactiveMP.MessageProductContext`](@ref), [`ReactiveMP.compute_product_of_messages`](@ref)
"""
function compute_product_of_two_messages(
    variable::AbstractVariable,
    context::MessageProductContext,
    left::Message,
    right::Message,
)
    callbacks = context.callbacks
    before_product_event = Val(:before_product_of_two_messages)
    after_product_event = Val(:after_product_of_two_messages)
    span_id = generate_span_id(
        callbacks, before_product_event, after_product_event
    )
    if is_callback_interested(callbacks, before_product_event)
        invoke_callback(
            callbacks,
            BeforeProductOfTwoMessagesEvent(
                variable, context, left, right, span_id
            ),
        )
    end

    # We propagate clamped message, in case if both are clamped
    is_prod_clamped = is_clamped(left) && is_clamped(right)
    # We propagate initial message, in case if both are initial or left is initial and right is clameped or vice-versa
    is_prod_initial =
        !is_prod_clamped &&
        (is_clamped_or_initial(left)) &&
        (is_clamped_or_initial(right))

    # process distributions
    left_dist  = getdata(left)
    right_dist = getdata(right)
    new_dist   = prod(context.prod_constraint, left_dist, right_dist)

    if context.form_constraint_check_strategy === FormConstraintCheckEach()
        before_form_event = Val(:before_form_constraint_applied)
        after_form_event = Val(:after_form_constraint_applied)
        form_span_id = generate_span_id(
            callbacks, before_form_event, after_form_event
        )
        if is_callback_interested(callbacks, before_form_event)
            invoke_callback(
                callbacks,
                BeforeFormConstraintAppliedEvent(
                    variable,
                    context,
                    FormConstraintCheckEach(),
                    new_dist,
                    form_span_id,
                ),
            )
        end
        unconstrained_dist = new_dist
        new_dist = constrain_form(context.form_constraint, new_dist)
        if is_callback_interested(callbacks, after_form_event)
            invoke_callback(
                callbacks,
                AfterFormConstraintAppliedEvent(
                    variable,
                    context,
                    FormConstraintCheckEach(),
                    unconstrained_dist,
                    new_dist,
                    form_span_id,
                ),
            )
        end
    end

    # process annotations
    left_ann  = getannotations(left)
    right_ann = getannotations(right)
    new_ann   = post_product_annotations!(context.annotations, left_ann, right_ann, new_dist, left_dist, right_dist)
    result    = Message(new_dist, is_prod_clamped, is_prod_initial, new_ann)

    if is_callback_interested(callbacks, after_product_event)
        invoke_callback(
            callbacks,
            AfterProductOfTwoMessagesEvent(
                variable, context, left, right, result, new_ann, span_id
            ),
        )
    end

    return result
end

# Sometimes we call the product on the `DeferredMessage` that need to be casted to a `Message`
function compute_product_of_two_messages(
    variable::AbstractVariable, context::MessageProductContext, left, right
)
    return compute_product_of_two_messages(
        variable, context, as_message(left), as_message(right)
    )
end

"""
    compute_product_of_messages(variable::AbstractVariable, context::MessageProductContext, messages)

Computes the product of a **collection** of messages for a given `variable` (as opposed to [`ReactiveMP.compute_product_of_two_messages`](@ref), which handles exactly **two** messages). Uses `context.fold_strategy` to determine the order in which [`ReactiveMP.compute_product_of_two_messages`](@ref) is called. By default this is [`ReactiveMP.MessagesProductFromLeftToRight`](@ref), but can be set to an arbitrary function that accepts `variable`, `context` and `messages` and which **must** call [`ReactiveMP.compute_product_of_two_messages`](@ref) under the hood.

See also: [`ReactiveMP.compute_product_of_two_messages`](@ref), [`ReactiveMP.MessagesProductFromLeftToRight`](@ref)
"""
function compute_product_of_messages(
    variable::AbstractVariable, context::MessageProductContext, messages
)
    callbacks = context.callbacks
    before_product_event = Val(:before_product_of_messages)
    after_product_event = Val(:after_product_of_messages)
    span_id = generate_span_id(
        callbacks, before_product_event, after_product_event
    )
    if is_callback_interested(callbacks, before_product_event)
        invoke_callback(
            callbacks,
            BeforeProductOfMessagesEvent(variable, context, messages, span_id),
        )
    end

    result = as_message(
        compute_product_of_messages(
            context.fold_strategy, variable, context, messages
        ),
    )

    if context.form_constraint_check_strategy === FormConstraintCheckLast()
        dist = getdata(result)
        before_form_event = Val(:before_form_constraint_applied)
        after_form_event = Val(:after_form_constraint_applied)
        form_span_id = generate_span_id(
            callbacks, before_form_event, after_form_event
        )
        if is_callback_interested(callbacks, before_form_event)
            invoke_callback(
                callbacks,
                BeforeFormConstraintAppliedEvent(
                    variable,
                    context,
                    FormConstraintCheckLast(),
                    dist,
                    form_span_id,
                ),
            )
        end
        constrained_dist = constrain_form(context.form_constraint, dist)
        if is_callback_interested(callbacks, after_form_event)
            invoke_callback(
                callbacks,
                AfterFormConstraintAppliedEvent(
                    variable,
                    context,
                    FormConstraintCheckLast(),
                    dist,
                    constrained_dist,
                    form_span_id,
                ),
            )
        end
        result = Message(
            constrained_dist,
            is_clamped(result),
            is_initial(result),
            getannotations(result),
        )
    end

    if is_callback_interested(callbacks, after_product_event)
        invoke_callback(
            callbacks,
            AfterProductOfMessagesEvent(
                variable, context, messages, result, span_id
            ),
        )
    end

    return result
end

"""
    MessagesProductFromLeftToRight()

The default fold strategy for [`ReactiveMP.MessageProductContext`](@ref). Computes the product of messages from left to right using `foldl` within [`ReactiveMP.compute_product_of_messages`](@ref).
"""
struct MessagesProductFromLeftToRight end

function compute_product_of_messages(
    ::MessagesProductFromLeftToRight,
    variable::AbstractVariable,
    context::MessageProductContext,
    messages,
)
    return foldl(
        (left, right) ->
            compute_product_of_two_messages(variable, context, left, right),
        messages,
    )
end

"""
    MessagesProductFromRightToLeft()

Alternative fold strategy for [`ReactiveMP.MessageProductContext`](@ref). Computes the product of messages from right to left using `foldr` within [`ReactiveMP.compute_product_of_messages`](@ref).
"""
struct MessagesProductFromRightToLeft end

function compute_product_of_messages(
    ::MessagesProductFromRightToLeft,
    variable::AbstractVariable,
    context::MessageProductContext,
    messages,
)
    return foldr(
        (left, right) ->
            compute_product_of_two_messages(variable, context, left, right),
        messages,
    )
end

"""
    compute_product_of_messages(f::Function, variable::AbstractVariable, context::MessageProductContext, messages)

Custom fold strategy for [`ReactiveMP.compute_product_of_messages`](@ref). When `context.fold_strategy` is set to a `Function`,
it will be called with `variable`, `context` and `messages` as arguments. The function must call
[`ReactiveMP.compute_product_of_two_messages`](@ref) under the hood to compute the pairwise products.
"""
function compute_product_of_messages(
    f::Function,
    variable::AbstractVariable,
    context::MessageProductContext,
    messages,
)
    return f(variable, context, messages)
end

"""
    ReactiveMP.ParallelMessageProduct(; minsize = 32, nchunks = Threads.nthreads())

A [`ReactiveMP.MessageProductContext`](@ref) fold strategy that multiplies a variable's
inbound messages with a chunked parallel reduction instead of a sequential fold.

Set it as `fold_strategy` in the product context used for marginal computation:

```julia
context = ReactiveMP.MessageProductContext(;
    fold_strategy = ReactiveMP.ParallelMessageProduct()
)
options = ReactiveMP.RandomVariableActivationOptions(
    nothing, ReactiveMP.MessageProductContext(), context
)
```

# When this helps, and when it does not

The product of a degree-`N` variable's messages is where the time goes for high-degree
variables: it both forces every inbound [`ReactiveMP.DeferredMessage`](@ref) (running the
`@rule`) and multiplies the results. Measured on a `MvNormalMeanCovariance` hub of degree 256
with 6 threads, against the sequential fold:

| message dimension | speedup | parallel efficiency |
|---|---|---|
| 16 | 1.22x | 20% |
| 32 | 1.91x | 32% |
| 64 | 4.36x | 73% |
| 128 | 4.30x | 72% |

Scaling tracks arithmetic intensity: a product is `O(d^3)` compute over `O(d^2)` data, so
compute-per-byte grows with `d`. Below `d ~ 32` the threads contend for memory bandwidth and
there is little to gain; for univariate messages it can be *slower* than the sequential fold
(measured 0.91x), which is why `minsize` exists and why this is opt-in.

# Correctness

Exponential-family products add natural parameters, so the fold is associative and a balanced
reduction is a legal reordering. Floating-point addition is not associative, so results differ
from the sequential fold by reassociation error — measured at ~1e-18 absolute, the same fixed
point but not bit-identical.

This is only valid when the product really is associative. It requires `prod_constraint` to be
associative (the default `BayesBase.GenericProd` is) and the form constraint to be applied once
at the end (`FormConstraintCheckLast`, the default). A per-step form constraint or a custom
non-associative `prod` would be silently reordered, so the constructor rejects nothing and the
responsibility sits with the caller.

See also: [`ReactiveMP.MessagesProductFromLeftToRight`](@ref)
"""
Base.@kwdef struct ParallelMessageProduct{C}
    minsize   :: Int = 32
    nchunks   :: Int = Threads.nthreads()
    # Reduction pays off only when a single product is expensive enough to cover the fork/join,
    # and that depends on the message *dimension*, which is not known until the first message
    # arrives. So the decision is made from the runtime message rather than from a hand-set
    # count: `minwork` is a lower bound on `length(message)`, which for a Gaussian tracks
    # dimension and hence the O(d^3) cost of a product.
    #
    # Measured on 6 threads, degree 256: 1.22x at d=16, 1.91x at d=32, 4.36x at d=64. And for
    # a *low-degree univariate* variable the parallel path is a net loss (0.88x end to end), so
    # defaulting this to 16 keeps such models on the sequential fold automatically.
    minwork   :: Int = 16
    fallback  :: C   = MessagesProductFromLeftToRight()
end

function compute_product_of_messages(
    strategy::ParallelMessageProduct,
    variable::AbstractVariable,
    context::MessageProductContext,
    messages,
)
    n = length(messages)
    isone(n) && return @inbounds messages[begin]

    if n < strategy.minsize ||
        strategy.nchunks < 2 ||
        Threads.nthreads() < 2 ||
        !__associative_product(context) ||
        !__worth_parallel_product(strategy, @inbounds messages[begin])
        return compute_product_of_messages(
            strategy.fallback, variable, context, messages
        )
    end

    nchunks = min(strategy.nchunks, n)
    partials = Vector{Any}(undef, nchunks)
    indices = eachindex(messages)
    first_index = first(indices) - 1

    Threads.@sync for chunk in 1:nchunks
        Threads.@spawn begin
            lo = first_index + div((chunk - 1) * n, nchunks) + 1
            hi = first_index + div(chunk * n, nchunks)
            accumulator = @inbounds messages[lo]
            @inbounds for index in (lo + 1):hi
                accumulator = compute_product_of_two_messages(
                    variable, context, accumulator, messages[index]
                )
            end
            @inbounds partials[chunk] = accumulator
        end
    end

    return compute_product_of_messages(
        strategy.fallback, variable, context, partials
    )
end

# A reduction reorders the fold, so it is only legal when the fold is associative. Rather than
# trusting the caller to know that, the preconditions are checked against the context and the
# strategy silently delegates to `fallback` when they do not hold:
#
#   * `prod_constraint` must be associative. `BayesBase.GenericProd` is; an arbitrary custom
#     constraint is assumed not to be.
#   * the form constraint must be applied once at the end. `FormConstraintCheckEach` applies it
#     after every pairwise product, which a different fold order would do in a different place.
#
# Without this check a non-associative custom `prod` would be silently reordered and produce a
# wrong answer, which is the one thing that must not happen quietly.
@inline __associative_product(context::MessageProductContext) =
    context.prod_constraint isa BayesBase.GenericProd &&
    context.form_constraint_check_strategy isa FormConstraintCheckLast

# Cheap proxy for "is one product expensive enough to be worth distributing": the variate
# dimension, which is what drives the O(d^3) cost of a Gaussian product.
# Forcing the first message here is not wasted work: `as_message` caches into the
# `DeferredMessage`, and the fold that follows reuses that cache. One rule evaluation buys the
# dimension, which the count of messages cannot tell us.
@inline __worth_parallel_product(strategy::ParallelMessageProduct, message) =
    __message_width(getdata(as_message(message))) >= strategy.minwork

# Dispatched on variate form rather than probing for `length`: this runs on every product, so it
# must be type-stable and allocation-free.
@inline __message_width(data) =
    __message_width(BayesBase.variate_form(typeof(data)), data)
@inline __message_width(::Type{Univariate}, data) = 1
@inline __message_width(::Type{Multivariate}, data) = length(data)
@inline __message_width(::Type{Matrixvariate}, data) = prod(size(data))
# Anything whose variate form is unknown (or a `missing`/`nothing` payload) is treated as cheap,
# which keeps such messages on the sequential fold.
@inline __message_width(::Any, data) = 1
@inline __message_width(::Missing) = 1
@inline __message_width(::Nothing) = 1

Distributions.pdf(message::Message, x)    = Distributions.pdf(getdata(message), x)
Distributions.logpdf(message::Message, x) = Distributions.logpdf(getdata(message), x)

MacroHelpers.@proxy_methods Message getdata [
    BayesBase.mean,
    BayesBase.median,
    BayesBase.mode,
    BayesBase.shape,
    BayesBase.scale,
    BayesBase.rate,
    BayesBase.var,
    BayesBase.std,
    BayesBase.cov,
    BayesBase.invcov,
    BayesBase.logdetcov,
    BayesBase.entropy,
    BayesBase.params,
    BayesBase.mean_cov,
    BayesBase.mean_var,
    BayesBase.mean_invcov,
    BayesBase.mean_precision,
    BayesBase.weightedmean_cov,
    BayesBase.weightedmean_var,
    BayesBase.weightedmean_invcov,
    BayesBase.weightedmean_precision,
    BayesBase.probvec,
    BayesBase.weightedmean,
    Base.precision,
    Base.length,
    Base.ndims,
    Base.size,
]

# Eltype is special here, because it should be only defined on types
# Otherwise it causes invalidations and slower compile times
Base.eltype(::Type{<:Message{D}}) where {D} = Base.eltype(D)

Distributions.mean(fn::Function, message::Message) = mean(fn, getdata(message))

## Deferred Message

"""
A special type of a message, for which the actual message is not computed immediately, but is computed later on demand (potentially never).
To compute and get the actual message, one needs to call the `as_message` method.
"""
mutable struct DeferredMessage{R, S, F} <: AbstractMessage
    const messages  :: R
    const marginals :: S
    const mappingFn :: F
    cache           :: Union{Nothing, Message}
end

DeferredMessage(messages::R, marginals::S, mappingFn::F) where {R, S, F} =
    DeferredMessage(messages, marginals, mappingFn, nothing)

function Base.show(io::IO, message::DeferredMessage)
    cache = getcache(message)
    if isnothing(cache)
        print(
            io, "DeferredMessage([ use `as_message` to compute the message ])"
        )
    else
        print(io, "DeferredMessage(", getdata(cache), ")")
    end
end

getcache(message::DeferredMessage) = message.cache
setcache!(message::DeferredMessage, cache::Message) = message.cache = cache

function as_message(message::DeferredMessage)::Message
    return as_message(message, getcache(message))
end

function as_message(message::DeferredMessage, cache::Message)::Message
    return cache
end

function as_message(message::DeferredMessage, cache::Nothing)::Message
    return as_message(
        message,
        cache,
        getrecent(message.messages),
        getrecent(message.marginals),
    )
end

function as_message(
    message::DeferredMessage, cache::Nothing, messages, marginals
)::Message
    computed = message.mappingFn(messages, marginals)
    setcache!(message, computed)
    return computed
end

dropproxytype(::Type{<:Message{T}}) where {T} = T

## Message observable

"""
    ReactiveMP.MessageObservable{M <: AbstractMessage}

A lazy, connectable reactive stream for message values of type `M <: AbstractMessage`, used as the per-connection message stream of every variable in the factor graph.

Internally combines two Rocket.jl primitives:
- a `RecentSubject{M}` that caches the most recently emitted value, so `Rocket.getrecent` always returns the latest message and late subscribers receive it immediately
- a `LazyObservable{M}` that is the actual subscription target — initially unconnected, and wired to an upstream source during graph activation via `ReactiveMP.connect!`

`connect!(observable, source)` sets the lazy stream to `source |> multicast(subject) |> ref_count()`: all subscribers share one upstream subscription, and every emission is forwarded through the cached subject. Before the upstream is connected, [`ReactiveMP.set_initial_message!`](@ref) can push an initial message directly into the subject to seed the graph before inference begins.

Each variable-to-node connection owns one `MessageObservable`. For [`ReactiveMP.RandomVariable`](@ref) and [`ReactiveMP.DataVariable`](@ref) these are allocated on demand by `ReactiveMP.create_new_stream_of_inbound_messages!`; for [`ReactiveMP.ConstVariable`](@ref) a single shared instance is created at construction time.

See also: [`ReactiveMP.MarginalObservable`](@ref), [`ReactiveMP.set_initial_message!`](@ref)
"""
struct MessageObservable{M <: AbstractMessage} <: Subscribable{M}
    subject :: Rocket.RecentSubjectInstance{M, Subject{M, AsapScheduler, AsapScheduler}}
    stream  :: LazyObservable{M}
end

MessageObservable(::Type{M} = AbstractMessage) where {M} =
    MessageObservable{M}(RecentSubject(M), lazy(M))

Rocket.getrecent(observable::MessageObservable) =
    Rocket.getrecent(observable.subject)

@inline Rocket.on_subscribe!(observable::MessageObservable, actor) =
    subscribe!(observable.stream, actor)

@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.Actor{<:AbstractMessage})           = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.NextActor{<:AbstractMessage})       = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.ErrorActor{<:AbstractMessage})      = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.CompletionActor{<:AbstractMessage}) = Rocket.on_subscribe!(observable.stream, actor)

@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.Subject{<:AbstractMessage})                 = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.BehaviorSubjectInstance{<:AbstractMessage}) = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.PendingSubjectInstance{<:AbstractMessage})  = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.RecentSubjectInstance{<:AbstractMessage})   = Rocket.on_subscribe!(observable.stream, actor)
@inline Rocket.subscribe!(observable::MessageObservable, actor::Rocket.ReplaySubjectInstance{<:AbstractMessage})   = Rocket.on_subscribe!(observable.stream, actor)

function connect!(message::MessageObservable, source)
    set!(message.stream, source |> multicast(message.subject) |> ref_count())
    return nothing
end

function set_initial_message!(message::MessageObservable, value)
    next!(message.subject, Message(value, false, true))
    return nothing
end

## Message Mapping structure
## https://github.com/JuliaLang/julia/issues/42559
## Explanation: Julia cannot fully infer type of the lambda callback function in activate! method in node.jl file
## We create a lambda-like callable structure to improve type inference and make it more stable
## However it is not fully inferrable due to dynamic tags and variable constraints, but still better than just a raw lambda callback
"""
    MessageMapping

A callable structure representing a deferred computation of a message in the
variational message passing framework. It stores all contextual information
necessary to compute a message later, such as variable tags, constraints,
annotations, and the associated factor node.

`MessageMapping` replaces the original lambda-based implementation to improve
type stability and inference. When invoked as a function, it computes an
outgoing `Message` from given input messages and marginals using the appropriate
`@rule`.

See also: [`Message`](@ref), [`DeferredMessage`](@ref)
"""
struct MessageMapping{F, T, C, N, M, A, X, R, K, E}
    vtag            :: T
    vconstraint     :: C
    msgs_names      :: N
    marginals_names :: M
    meta            :: A
    annotations     :: X
    factornode      :: R
    rulefallback    :: K
    callbacks       :: E
end

message_mapping_fform(::MessageMapping{F}) where {F} = F
message_mapping_fform(::MessageMapping{F}) where {F <: Function} = F.instance

function Base.show(io::IO, mapping::MessageMapping)
    print(io, "MessageMapping(")
    print(io, message_mapping_fform(mapping))
    print(io, ", ", repr(mapping.vtag))
    if mapping.msgs_names !== nothing
        print(io, ", msgs=", collect(unval(mapping.msgs_names)))
    end
    if mapping.marginals_names !== nothing
        print(io, ", marginals=", collect(unval(mapping.marginals_names)))
    end
    if !get(io, :compact, false)
        if mapping.vconstraint !== nothing
            print(io, ", vconstraint=", mapping.vconstraint)
        end
        if mapping.meta !== nothing
            print(io, ", meta=", mapping.meta)
        end
    end
    print(io, ")")
    return nothing
end

function MessageMapping(
    ::Type{F},
    vtag::T,
    vconstraint::C,
    msgs_names::N,
    marginals_names::M,
    meta::A,
    annotations::X,
    factornode::R,
    rulefallback::K,
    callbacks::E,
) where {F, T, C, N, M, A, X, R, K, E}
    return MessageMapping{F, T, C, N, M, A, X, R, K, E}(
        vtag,
        vconstraint,
        msgs_names,
        marginals_names,
        meta,
        annotations,
        factornode,
        rulefallback,
        callbacks,
    )
end

function MessageMapping(
    ::F,
    vtag::T,
    vconstraint::C,
    msgs_names::N,
    marginals_names::M,
    meta::A,
    annotations::X,
    factornode::R,
    rulefallback::K,
    callbacks::E,
) where {F <: Function, T, C, N, M, A, X, R, K, E}
    return MessageMapping{F, T, C, N, M, A, X, R, K, E}(
        vtag,
        vconstraint,
        msgs_names,
        marginals_names,
        meta,
        annotations,
        factornode,
        rulefallback,
        callbacks,
    )
end

function (mapping::MessageMapping)(messages, marginals)
    # Message is clamped if all of the inputs are clamped
    is_message_clamped =
        __check_all(is_clamped, messages) && __check_all(is_clamped, marginals)

    # Message is initial if it is not clamped and all of the inputs are either clamped or initial
    is_message_initial =
        !is_message_clamped && (
            __check_all(is_clamped_or_initial, messages) &&
            __check_all(is_clamped_or_initial, marginals)
        )

    callbacks = mapping.callbacks
    before_rule_event = Val(:before_message_rule_call)
    after_rule_event = Val(:after_message_rule_call)
    span_id = generate_span_id(callbacks, before_rule_event, after_rule_event)
    if is_callback_interested(callbacks, before_rule_event)
        invoke_callback(
            callbacks,
            BeforeMessageRuleCallEvent(mapping, messages, marginals, span_id),
        )
    end

    annotations = AnnotationDict()

    # Run annotation processors before the rule has been executed
    if !isnothing(mapping.annotations)
        for p in mapping.annotations
            pre_rule_annotations!(p, annotations, mapping, messages, marginals)
        end
    end

    result =
        if !isnothing(messages) &&
            any(ismissing, TupleTools.flatten(getdata.(messages)))
            missing
        elseif !isnothing(marginals) &&
            any(ismissing, TupleTools.flatten(getdata.(marginals)))
            missing
        else
            ruleargs = (
                message_mapping_fform(mapping),
                mapping.vtag,
                mapping.vconstraint,
                mapping.msgs_names,
                messages,
                mapping.marginals_names,
                marginals,
                mapping.meta,
                annotations,
                mapping.factornode,
            )
            ruleoutput = rule(ruleargs...)
            # if `@rule` is not defined, the default behaviour is to return
            # the `RuleMethodError` object
            if ruleoutput isa RuleMethodError
                if !isnothing(mapping.rulefallback)
                    mapping.rulefallback(ruleargs...)
                else
                    throw(ruleoutput)
                end
            else
                ruleoutput
            end
        end

    # Run annotation processors after the rule has been executed
    # Skip them entirely when the rule was short-circuited to `missing`: no rule ran, so
    # post-rule processors (e.g. `LogScaleAnnotations`, which `error()`s when `:logscale`
    # was never set and inputs are not all `PointMass`) must not run on a deferred message.
    if !isnothing(mapping.annotations) && result !== missing
        for p in mapping.annotations
            post_rule_annotations!(
                p, annotations, mapping, messages, marginals, result
            )
        end
    end

    if is_callback_interested(callbacks, after_rule_event)
        invoke_callback(
            callbacks,
            AfterMessageRuleCallEvent(
                mapping, messages, marginals, result, annotations, span_id
            ),
        )
    end

    return Message(result, is_message_clamped, is_message_initial, annotations)
end
