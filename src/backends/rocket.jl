# `RocketBackend` methods for the narrow waist declared in `backends/backend.jl`.
#
# Each one is a direct delegation to the Rocket.jl call ReactiveMP used to make inline,
# so a graph built on this backend is behaviourally identical to pre-backend ReactiveMP.
# This file is included after `message.jl`/`marginal.jl` because it mentions
# `MessageObservable` and `MarginalObservable`.

message_stream(::RocketBackend, ::Type{M} = AbstractMessage) where {M} =
    MessageObservable(M)

marginal_stream(::RocketBackend) = MarginalObservable()

message_stream_type(::RocketBackend, ::Type{M}) where {M} = MessageObservable{M}
marginal_stream_type(::RocketBackend) = MarginalObservable

source_stream(::RocketBackend, ::Type{T}) where {T} = RecentSubject(T)
emit!(stream::Rocket.RecentSubjectInstance, value) = next!(stream, value)

lazy_stream(::RocketBackend, ::Type{T}) where {T} = lazy(T)
set_lazy_stream!(::RocketBackend, stream, source) = set!(stream, source)

connect_stream!(::RocketBackend, target, source) = connect!(target, source)

stream_getrecent(::RocketBackend, stream) = Rocket.getrecent(stream)

# The single-argument pull, for callers that hold a stream but not a backend
# (`DeferredMessage`, `MarginalMapping`, the `is_initial` reset hooks). Rocket's observable
# hierarchy has several unrelated roots — `Subscribable`, `ScheduledSubscribable`,
# `AbstractSubject`, plus operator proxies — so this is a generic fallback rather than a list
# of them. Backends with their own stream types (see `Cell`) take precedence.
stream_getrecent(stream) = Rocket.getrecent(stream)

stream_of(::RocketBackend, value) = of(value)
stream_never(::RocketBackend, ::Type{T}) where {T} = never(T)

combine_latest(::RocketBackend, sources) = combineLatest(sources)
combine_latest(::RocketBackend, sources, strategy) =
    combineLatest(sources, strategy)

combine_latest_updates(::RocketBackend, sources) = combineLatestUpdates(sources)
combine_latest_updates(::RocketBackend, sources, strategy) =
    combineLatestUpdates(sources, strategy)
combine_latest_updates(
    ::RocketBackend, sources, strategy, ::Type{R}, mappingFn, callbackFn
) where {R} =
    combineLatestUpdates(sources, strategy, R, mappingFn, callbackFn)

collect_latest(
    ::RocketBackend, ::Type{T}, ::Type{R}, sources, mappingFn
) where {T, R} = collectLatest(T, R, sources, mappingFn)
collect_latest(
    ::RocketBackend, ::Type{T}, ::Type{R}, sources, mappingFn, callbackFn
) where {T, R} = collectLatest(T, R, sources, mappingFn, callbackFn)

collect_latest_values(::RocketBackend, sources) = collectLatest(sources)

# Rocket has no fused form, so this is the unfused pipeline. Behaviour is identical either
# way; only the static backend can actually collapse the two steps.
combine_latest_map(
    backend::RocketBackend, sources, strategy, ::Type{R}, mappingFn::F
) where {R, F} = stream_map(
    backend, combine_latest(backend, sources, strategy), R, mappingFn
)

# `Rocket.map` only accepts `F <: Function`, but ReactiveMP maps callable structs
# (`MessageMapping`, `MarginalMapping`, `ChainOutboundMapping`) to keep the rule
# invocation inferrable. Constructing the operator directly accepts both.
stream_map(::RocketBackend, stream, ::Type{R}, mappingFn::F) where {R, F} =
    stream |> Rocket.MapOperator{R, F}(mappingFn)

stream_map_to(::RocketBackend, stream, value) = stream |> map_to(value)

stream_filter(::RocketBackend, stream, predicate) =
    stream |> filter(predicate)

stream_tap(::RocketBackend, stream, callback::C) where {C} =
    stream |> Rocket.TapOperator{C}(callback)

stream_share_recent(::RocketBackend, stream) = stream |> share_recent()

reset_freshness!(gate) = Rocket.fill_vstatus!(gate, true)

stream_subscribe!(::RocketBackend, stream, actor) = subscribe!(stream, actor)
