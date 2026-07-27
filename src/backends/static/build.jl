# `StaticBackend` methods for the narrow waist declared in `backends/backend.jl`.
#
# Every one of these *records* a piece of the graph instead of building an observable.
# Because `activate!` calls only these, an unmodified `activate!` emits the whole program
# for any model — predefined nodes, delta layouts, mixtures, custom functional
# dependencies, third-party `@node`s — with no model-specific code anywhere.

## Cells

message_stream(backend::StaticBackend, ::Type{M} = AbstractMessage) where {M} =
    Cell(getprogram(backend), M)

marginal_stream(backend::StaticBackend) =
    Cell(getprogram(backend), Marginal)

message_stream_type(::StaticBackend, ::Type{M}) where {M} = Cell{M}
marginal_stream_type(::StaticBackend) = Cell{Marginal}

# An observation slot: a cell with no producer, written by `emit!`.
function source_stream(backend::StaticBackend, ::Type{T}) where {T}
    program = getprogram(backend)
    cell = Cell(program, T)
    push!(program.ingress, cell.id)
    return cell
end

# Writing an observation. In push mode this starts the propagation wave; once a schedule has
# been compiled the schedule drives propagation instead, so the value is only stored. The
# branch costs one load per observation, not per edge.
function emit!(cell::Cell, value)
    if isempty(getprogram(cell).runs)
        write!(cell, value)
    else
        __publish!(cell, value)
    end
    return nothing
end

# A lazy cell is just a cell whose producer arrives later; `set_lazy_stream!` is the same
# aliasing operation as `connect_stream!`.
lazy_stream(backend::StaticBackend, ::Type{T}) where {T} =
    Cell(getprogram(backend), T)

set_lazy_stream!(backend::StaticBackend, target::Cell, source) =
    connect_stream!(backend, target, source)

"""
    connect_stream!(::StaticBackend, target::Cell, source::Cell)

Wire `target` to be fed by whatever feeds `source`.

Rather than inserting a forwarding gate — which would cost one extra gate per edge in the
graph — this *redirects the producer*: the gate that was writing into `source` is told to
write into `target` instead, and `source`'s consumers are moved over. `source` is always a
freshly built stream at this point (the tail of the combinator chain just assembled by
`activate!`), so nothing else can be holding a stale reference to it.

When `source` has no producer at all it is a constant from
[`ReactiveMP.stream_of`](@ref); its value is copied across directly.
"""
function connect_stream!(backend::StaticBackend, target::Cell, source::Cell)
    program = getprogram(backend)
    producer = source.producer

    if isnothing(producer)
        # `source` is a constant (or a dead end from `stream_never`). Take over its value
        # and, crucially, its constant-ness: downstream gates must see `target` as a
        # finished input, or they would wait forever for a write that never comes.
        if !isnothing(source.value)
            target.value = source.value
            __mark_constant!(program, target)
            __unmark_constant!(program, source)
        end
    else
        producer.out = target
        target.producer = producer
        target.pull = source.pull
        # A value already on `source` is a seeded initial message/marginal.
        if !isnothing(source.value) && isnothing(target.value)
            target.value = source.value
        end
    end

    # Consumers and actors registered against `source` must now watch `target`.
    if !isempty(source.consumers)
        append!(target.consumers, source.consumers)
        append!(target.positions, source.positions)
        empty!(source.consumers)
        empty!(source.positions)
    end
    if !isempty(source.actors)
        append!(target.actors, source.actors)
        empty!(source.actors)
    end

    return nothing
end

# `identity` passes the source group through unchanged. The `ManyOf` constructor does too,
# but `ManyOf` is defined later (`nodes/interfaces.jl`), so that method is added there.
__carries_sources(::typeof(identity)) = true
__carries_sources(_) = false

function __mark_constant!(program::StaticProgram, cell::Cell)
    cell.id in program.constants || push!(program.constants, cell.id)
    return nothing
end

function __unmark_constant!(program::StaticProgram, cell::Cell)
    index = findfirst(==(cell.id), program.constants)
    isnothing(index) || deleteat!(program.constants, index)
    return nothing
end

## Seeding
#
# Seeds are written straight into the cell. On the Rocket backend the equivalent pushes into
# the cached subject *before* the upstream is connected; here the cell already exists, so the
# value simply sits there until a real update replaces it.
#
# Deliberately not routed through `write!`: seeding happens during activation, before the
# graph is started, and must not trigger a propagation wave.

function set_initial_marginal!(cell::Cell, value)
    cell.value = Marginal(value, false, true)
    __register_seed!(cell)
    return nothing
end

function set_initial_message!(cell::Cell, value)
    cell.value = Message(value, false, true)
    __register_seed!(cell)
    return nothing
end

# A seed must be *published*, not merely stored: on the Rocket backend the cached subject
# replays it to every consumer as the graph is subscribed, and the dependent clusters need it
# to start turning. `start!` does the publishing, so `set_initial_*!` only records that there
# is something to publish.
function __register_seed!(cell::Cell)
    program = getprogram(cell)
    cell.id in program.seeded || push!(program.seeded, cell.id)
    return nothing
end

## Constants and dead ends

function stream_of(backend::StaticBackend, value)
    program = getprogram(backend)
    cell = Cell(program, typeof(value))
    cell.value = value
    push!(program.constants, cell.id)
    return cell
end

# `never` is a cell nothing ever writes to; it stays `nothing` forever.
stream_never(backend::StaticBackend, ::Type{T}) where {T} =
    Cell(getprogram(backend), T)

## Multi-input gates

__gate_out(backend::StaticBackend, ::Type{T}) where {T} =
    Cell(getprogram(backend), T)

function combine_latest(
    backend::StaticBackend, sources, strategy = PushEach()
)
    tuple_of_sources = Tuple(sources)
    # A concrete output type, not `Any`: the join publishes a tuple of its inputs' values, and
    # letting the cell know that keeps the tuple unboxed.
    R = Tuple{map(__value_type, tuple_of_sources)...}
    return __combine_values(
        backend, tuple_of_sources, strategy, R, identity, nothing
    )
end

# One gate instead of a join followed by a map — see `combine_latest_map` in backend.jl.
combine_latest_map(
    backend::StaticBackend, sources, strategy, ::Type{R}, mappingFn::F
) where {R, F} = __combine_values(
    backend, Tuple(sources), strategy, R, mappingFn, nothing
)

# What a cell publishes. A source-carrying cell publishes its group of cells, so its declared
# element type is already the right answer; anything else publishes values of its own type.
__value_type(::Cell{T}) where {T} = T

function __combine_values(
    backend::StaticBackend,
    sources::Tuple,
    strategy,
    ::Type{R},
    mapfn::F,
    callback::C,
) where {R, F, C}
    program = getprogram(backend)
    n = length(sources)
    out = __gate_out(backend, R)
    status = freshness(n)
    gate = CombineValuesGate{
        typeof(sources), typeof(strategy), typeof(status), F, C, R
    }(
        sources,
        strategy,
        status,
        mapfn,
        callback,
        out,
        __nextgateid(program),
    )
    out.producer = gate
    return (__register!(program, gate, sources); out)
end

combine_latest_updates(backend::StaticBackend, sources) =
    combine_latest_updates(backend, sources, PushEach())

function combine_latest_updates(backend::StaticBackend, sources, strategy)
    tuple_of_sources = Tuple(sources)
    # `identity` means the gate republishes its own source tuple, so that *is* the type.
    return __combine_sources(
        backend,
        tuple_of_sources,
        strategy,
        typeof(tuple_of_sources),
        identity,
        nothing,
    )
end

combine_latest_updates(
    backend::StaticBackend,
    sources,
    strategy,
    ::Type{R},
    mapfn,
    callback,
) where {R} =
    __combine_sources(backend, Tuple(sources), strategy, R, mapfn, callback)

function __combine_sources(
    backend::StaticBackend,
    sources::Tuple,
    strategy,
    ::Type{R},
    mapfn::F,
    callback::C,
) where {R, F, C}
    program = getprogram(backend)
    n = length(sources)
    out = __gate_out(backend, R)
    # Without a mapping function the gate carries its sources, so reading its output has to
    # descend one more level. With a mapping function (a rule) the output is a real value.
    out.pull = __carries_sources(mapfn)
    status = freshness(n)
    gate = CombineSourcesGate{
        typeof(sources), typeof(strategy), typeof(status), F, C, R
    }(
        sources,
        strategy,
        status,
        mapfn,
        callback,
        out,
        __nextgateid(program),
    )
    out.producer = gate
    return (__register!(program, gate, sources); out)
end

function collect_latest(
    backend::StaticBackend,
    ::Type{T},
    ::Type{R},
    sources,
    mapfn::F,
    callback::C = nothing,
) where {T, R, F, C}
    program = getprogram(backend)
    collection = collect(sources)
    n = length(collection)
    storage = Vector{Union{Nothing, T}}(nothing, n)
    out = __gate_out(backend, R)
    status = freshness(n)
    gate = CollectValuesGate{
        typeof(collection), typeof(storage), typeof(status), F, C, R
    }(
        collection,
        storage,
        status,
        mapfn,
        callback,
        out,
        __nextgateid(program),
    )
    out.producer = gate
    return (__register!(program, gate, collection); out)
end

collect_latest_values(backend::StaticBackend, sources) = collect_latest(
    backend, Any, Any, sources, copy
)

## Single-input gates

function stream_map(
    backend::StaticBackend, source::Cell, ::Type{R}, mapfn::F
) where {R, F}
    program = getprogram(backend)
    out = __gate_out(backend, R)
    gate = MapGate{typeof(source), F, R}(
        source, mapfn, out, __nextgateid(program)
    )
    out.producer = gate
    return (__register!(program, gate, (source,)); out)
end

stream_map_to(backend::StaticBackend, source::Cell, value) =
    stream_map(backend, source, typeof(value), _ -> value)

function stream_filter(
    backend::StaticBackend, source::Cell{T}, predicate::F
) where {T, F}
    program = getprogram(backend)
    out = __gate_out(backend, T)
    gate = FilterGate{typeof(source), F, T}(
        source, predicate, out, __nextgateid(program)
    )
    out.producer = gate
    return (__register!(program, gate, (source,)); out)
end

function stream_tap(
    backend::StaticBackend, source::Cell{T}, callback::F
) where {T, F}
    program = getprogram(backend)
    out = __gate_out(backend, T)
    gate = TapGate{typeof(source), F, T}(
        source, callback, out, __nextgateid(program)
    )
    out.producer = gate
    return (__register!(program, gate, (source,)); out)
end

# Cells are shared mutable slots, so every consumer already observes the same cached
# value. There is nothing to multicast.
stream_share_recent(::StaticBackend, source::Cell) = source

## Subscription

"""
    stream_subscribe!(::StaticBackend, cell, actor)

Attach `actor` to `cell` and return a handle understood by `unsubscribe!`.

Accepts the same actor shapes as the Rocket backend — an `Actor` subtype, a bare function,
or a `lambda(...)` — so RxInfer and user code observe posteriors from a static graph
exactly as they do from a reactive one.
"""
function stream_subscribe!(_, cell::Cell, actor)
    push!(cell.actors, actor)
    # Late subscribers see the cached value immediately, matching `RecentSubject`.
    value = cell.value
    isnothing(value) || __deliver!(actor, value)
    return StaticSubscription(cell, actor)
end

# `subscribe!` is the name RxInfer and user code use, so cells answer to it directly.
# The three methods mirror the ways Rocket lets a subscriber be expressed: an actor
# instance, a bare function, and an actor *factory* (which is what `lambda(...)` and a
# plain function both go through inside Rocket).
Rocket.subscribe!(cell::Cell, actor::Rocket.AbstractActor) =
    stream_subscribe!(nothing, cell, actor)

Rocket.subscribe!(cell::Cell, fn::F) where {F <: Function} =
    stream_subscribe!(nothing, cell, fn)

Rocket.subscribe!(
    cell::Cell{T}, factory::F
) where {T, F <: Rocket.AbstractActorFactory} =
    stream_subscribe!(nothing, cell, Rocket.create_actor(T, factory))

"""
    ReactiveMP.StaticSubscription

The teardown handle returned by [`ReactiveMP.stream_subscribe!`](@ref) on the static
backend. Subtypes `Rocket.Teardown` so it can be stored in RxInfer's
`Vector{Teardown}` fields and disposed with `unsubscribe!`.
"""
struct StaticSubscription{C, A} <: Rocket.Teardown
    cell  :: C
    actor :: A
end

Rocket.as_teardown(::Type{<:StaticSubscription}) =
    Rocket.UnsubscribableTeardownLogic()

function Rocket.on_unsubscribe!(subscription::StaticSubscription)
    actors = subscription.cell.actors
    index = findfirst(===(subscription.actor), actors)
    isnothing(index) || deleteat!(actors, index)
    return nothing
end

# Delivering to an actor. Mirrors Rocket's actor protocol so the four storage actors
# (`keep`, `circularkeep`, `storage`, `buffer`), RxInfer's `ScoreActor` and
# `MarginalHasBeenUpdated`, bare lambdas and `lambda(...)` all work untouched.
@inline __deliver!(actor::Rocket.AbstractActor, value) =
    Rocket.on_next!(actor, value)
@inline __deliver!(actor::F, value) where {F <: Function} = actor(value)
@inline __deliver!(actor, value) = Rocket.next!(actor, value)
