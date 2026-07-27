export RocketBackend

"""
    ReactiveMP.AbstractInferenceBackend

Abstract supertype for **inference backends** — the execution substrate that carries
messages and marginals between factor nodes and variables.

A backend is a token passed to every stream-constructing operation performed during
graph construction and [`ReactiveMP.activate!`](@ref). ReactiveMP itself never names a
concrete streaming library: it calls the ~17 generic functions declared in this file,
and the backend decides what a "stream" actually is.

Two backends ship with ReactiveMP:

- [`ReactiveMP.RocketBackend`](@ref) — the default. Builds a live Rocket.jl observable
  network, exactly as ReactiveMP has always done.
- [`ReactiveMP.StaticBackend`](@ref) — builds a flat, integer-indexed static program
  with no Rocket machinery at all.

The backend is chosen **per whole graph**, never per region. A single factor graph is
always owned end to end by one backend; there is no mixed execution and no fallback
boundary between them.

See also: [`ReactiveMP.RocketBackend`](@ref), [`ReactiveMP.default_backend`](@ref)
"""
abstract type AbstractInferenceBackend end

"""
    ReactiveMP.RocketBackend()

The default [`ReactiveMP.AbstractInferenceBackend`](@ref). Every stream primitive maps
onto its Rocket.jl equivalent, so a graph built with this backend behaves exactly as
ReactiveMP did before backends existed.

See also: [`ReactiveMP.AbstractInferenceBackend`](@ref)
"""
struct RocketBackend <: AbstractInferenceBackend end

"""
    ReactiveMP.default_backend()

The backend used when none is specified. Returns [`ReactiveMP.RocketBackend`](@ref).
"""
default_backend() = RocketBackend()

# ---------------------------------------------------------------------------------
# The narrow waist.
#
# These are the *only* stream operations the rest of ReactiveMP is allowed to use.
# Every backend implements all of them; nothing else in `src/` touches a streaming
# primitive directly. Adding a backend means adding one method per function below.
# ---------------------------------------------------------------------------------

"""
    message_stream(backend, ::Type{M} = AbstractMessage)

Allocate a new, unconnected per-connection message stream carrying values of type `M`.
The result is wired to a producer later via [`ReactiveMP.connect_stream!`](@ref).
"""
function message_stream end

"""
    marginal_stream(backend)

Allocate a new, unconnected marginal stream. Wired to a producer later via
[`ReactiveMP.connect_stream!`](@ref).
"""
function marginal_stream end

"""
    message_stream_type(backend, ::Type{M})
    marginal_stream_type(backend)

The concrete types returned by [`ReactiveMP.message_stream`](@ref) and
[`ReactiveMP.marginal_stream`](@ref). Variables need these to give their stream
collections concrete element types instead of storing them behind an abstract type.
"""
function message_stream_type end
function marginal_stream_type end

"""
    source_stream(backend, ::Type{T})

Allocate a *writable* stream of `T` — one with no upstream producer, fed instead by
explicit [`ReactiveMP.emit!`](@ref) calls. This is how observations enter the graph;
see [`ReactiveMP.DataVariable`](@ref) and [`ReactiveMP.new_observation!`](@ref).
"""
function source_stream end

"""
    emit!(stream, value)

Push `value` into a stream created by [`ReactiveMP.source_stream`](@ref), propagating it
to every consumer. Dispatches on the stream type, so no backend token is needed.
"""
function emit! end

"""
    lazy_stream(backend, ::Type{T})

Allocate a forward-declared stream of `T` whose producer is supplied afterwards with
[`ReactiveMP.set_lazy_stream!`](@ref). Needed where the wiring is cyclic and a
consumer must be named before its producer exists — see [`ReactiveMP.EqualityChain`](@ref).
"""
function lazy_stream end

"""
    set_lazy_stream!(backend, lazy, source)

Supply the producer for a stream previously created by [`ReactiveMP.lazy_stream`](@ref).
"""
function set_lazy_stream! end

"""
    connect_stream!(backend, target, source)

Wire `target` (from [`ReactiveMP.message_stream`](@ref) or
[`ReactiveMP.marginal_stream`](@ref)) to be fed by `source`. Every emission of `source`
becomes an emission of `target`, and `target` caches the most recent one.
"""
function connect_stream! end

"""
    stream_getrecent(stream)
    stream_getrecent(backend, stream)

The most recent value carried by `stream`, or `nothing` if it has not produced one yet.
This is the pull side of the protocol and is what makes
[`ReactiveMP.DeferredMessage`](@ref) lazy.

The single-argument form dispatches on the stream type alone, which is enough because
stream types are backend-specific. It also distributes over `Tuple`s, `ManyOf`s and
`nothing`, so it can be applied directly to a collected dependency group.
"""
function stream_getrecent end

stream_getrecent(::Nothing) = nothing
stream_getrecent(streams::Tuple) = map(stream_getrecent, streams)

"""
    stream_of(backend, value)

A stream that carries exactly `value`, forever, to every consumer.
"""
function stream_of end

"""
    stream_never(backend, ::Type{T})

A stream of `T` that never produces anything. Used for the outbound message of a
degree-1 [`ReactiveMP.RandomVariable`](@ref), which has no siblings to multiply.
"""
function stream_never end

"""
    combine_latest(backend, sources, strategy)

Join `sources` into a stream of tuples of their latest values. `strategy` is a Rocket
update strategy — in practice `PushNew()`, meaning "produce only once every source has
produced something new since the last time".
"""
function combine_latest end

"""
    combine_latest_updates(backend, sources, strategy = PushEach())
    combine_latest_updates(backend, sources, strategy, ::Type{R}, mappingFn, callbackFn)

Like [`ReactiveMP.combine_latest`](@ref), but carries the *source streams themselves*
rather than their values, so consumers can pull with
[`ReactiveMP.stream_getrecent`](@ref) only when a value is actually needed. The
six-argument form additionally applies `mappingFn` inline and invokes `callbackFn`
after each emission.

`callbackFn` receives `(gate, value)` and may call
[`ReactiveMP.reset_freshness!`](@ref) on the gate. This is the hook that prevents the
structured-VMP deadlock; see [`ReactiveMP.reset_freshness!`](@ref).
"""
function combine_latest_updates end

"""
    collect_latest(backend, ::Type{T}, ::Type{R}, sources, mappingFn, callbackFn = nothing)

The vector-sized analogue of [`ReactiveMP.combine_latest_updates`](@ref), for a
variable's `Vector` of inbound message streams rather than a `Tuple`.
"""
function collect_latest end

"""
    combine_latest_map(backend, sources, strategy, ::Type{R}, mappingFn)

[`ReactiveMP.combine_latest`](@ref) with `mappingFn` applied in the same step.

Exists purely to avoid materialising the intermediate tuple. Expressed as
`combine_latest(...)` followed by [`ReactiveMP.stream_map`](@ref), the join publishes a
`Tuple` that the map immediately consumes and discards — one extra slot, one extra
notification and one heap allocation per firing, on the hottest path there is (every outbound
message of every node interface).
"""
function combine_latest_map end

"""
    collect_latest_values(backend, sources)

Collect a collection of streams into a single stream carrying the vector of their latest
*values* (rather than the sources themselves, as
[`ReactiveMP.collect_latest`](@ref) does).
"""
function collect_latest_values end

"""
    stream_map(backend, stream, ::Type{R}, mappingFn)

Apply `mappingFn` to every value of `stream`, producing a stream of `R`. Unlike
`Rocket.map`, `mappingFn` may be any callable, not only a `Function` — ReactiveMP
relies on this for [`ReactiveMP.MessageMapping`](@ref) and friends.
"""
function stream_map end

"""
    stream_map_to(backend, stream, value)

Replace every value of `stream` with `value`. Used to turn a stream into a bare
notification, as in [`ReactiveMP.EqualityChain`](@ref)'s left/right legs.
"""
function stream_map_to end

"""
    stream_filter(backend, stream, predicate)

Drop values of `stream` for which `predicate` is `false`.
"""
function stream_filter end

"""
    stream_tap(backend, stream, callback)

Invoke `callback` as a side effect on every value of `stream`, passing values through
unchanged.
"""
function stream_tap end

"""
    stream_share_recent(backend, stream)

Ensure `stream` is computed once and shared by all consumers, caching its most recent
value. On backends whose streams are already shared mutable cells this is the identity.
"""
function stream_share_recent end

"""
    reset_freshness!(gate)

Mark every input of `gate` as fresh again, so the gate will fire as soon as *any* one of
them updates rather than waiting for all of them.

This exists because of a real deadlock. Under the `PushNew()` rule a gate fires only
once every input has updated since its last firing. Seeding the graph with initial
messages implicitly produces initial marginals, which consumes that freshness; a
sibling that has only ever emitted a provisional `is_initial` value then permanently
retires the mutual-refresh requirement and inference cannot proceed. Calling this from
the gate's callback whenever the produced value `is_initial` un-consumes the inputs.

See commit `bf32895f`, "Fix structured VMP deadlock with 3+ mutually-dependent
clusters", and `ReactiveMP.__reset_vstatus_of_sources`.
"""
function reset_freshness! end

"""
    stream_subscribe!(backend, stream, actor)

Attach `actor` to `stream` and return a handle that can be passed to `unsubscribe!`.
"""
function stream_subscribe! end
