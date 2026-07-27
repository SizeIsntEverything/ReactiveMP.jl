# Gate types for the static backend.
#
# Each gate mirrors exactly one Rocket combinator ReactiveMP uses. The three multi-input
# gates differ only in *what they pass to the mapping function*, which is the one
# distinction that matters for correctness:
#
#   CombineValuesGate   (combineLatest)         -> a tuple of the inputs' VALUES
#   CombineSourcesGate  (combineLatestUpdates)  -> the tuple of the input CELLS themselves
#   CollectValuesGate   (collectLatest)         -> a vector of the inputs' VALUES
#
# `CombineSourcesGate` is why `DeferredMessage` can stay lazy: the gate fires cheaply with
# the cells, and the rule only runs when someone forces the message and pulls the values.
#
# The single-input gates (map / map_to / filter / tap) fire on every arrival and need no
# freshness bookkeeping, matching Rocket's per-emission operators.

abstract type AbstractGate end

getid(gate::AbstractGate) = gate.id

"""
    ReactiveMP.reset_freshness!(gate::AbstractGate)

Marks every input of a static gate fresh again. See the generic docstring in
`backends/backend.jl` for why this is needed.
"""
reset_freshness!(gate::AbstractGate) = fill_values!(gate.status)

function __register!(program::StaticProgram, gate::AbstractGate, sources)
    push!(program.gates, gate)
    for (index, source) in enumerate(sources)
        push!(source.consumers, gate)
        push!(source.positions, index)
    end
    return gate
end

__nextgateid(program::StaticProgram) = Int32(length(program.gates) + 1)

# Firing-order recording. Off during normal execution; one `Bool` test on the gate's program.
@inline function __record_firing!(gate::AbstractGate)
    program = getprogram(gate.out)
    if program.recording
        push!(program.recorded, gate.id)
    end
    return nothing
end

## Multi-input gates

for (Name, doc) in (
    (:CombineValuesGate, "fires `mapfn` with a tuple of its inputs' values"),
    (:CombineSourcesGate, "fires `mapfn` with the tuple of its input cells"),
)
    @eval begin
        """
            ReactiveMP.$($Name)

        A static gate that $($doc).
        """
        mutable struct $Name{S, G, U, F, C, T} <: AbstractGate
            sources  :: S
            strategy :: G
            status   :: U
            mapfn    :: F
            callback :: C
            out      :: Cell{T}
            id       :: Int32
        end
    end
end

"""
    ReactiveMP.CollectValuesGate

A static gate over a *collection* (rather than tuple) of inputs, firing `mapfn` with a
vector of their values. The analogue of `Rocket.collectLatest`, which is always `PushNew`.
"""
mutable struct CollectValuesGate{S, V, U, F, C, T} <: AbstractGate
    sources  :: S
    storage  :: V
    status   :: U
    mapfn    :: F
    callback :: C
    out      :: Cell{T}
    id       :: Int32
end

## Single-input gates

"""
    ReactiveMP.MapGate

Applies `mapfn` to every value of its single input. Also covers `map_to`, whose mapping
function ignores its argument.
"""
mutable struct MapGate{S, F, T} <: AbstractGate
    source :: S
    mapfn  :: F
    out    :: Cell{T}
    id     :: Int32
end

"""
    ReactiveMP.FilterGate

Passes through only those values of its single input for which `predicate` holds.
"""
mutable struct FilterGate{S, F, T} <: AbstractGate
    source    :: S
    predicate :: F
    out       :: Cell{T}
    id        :: Int32
end

"""
    ReactiveMP.TapGate

Invokes `callback` on every value of its single input as a side effect, passing the value
through unchanged. Used by [`ReactiveMP.EqualityChain`](@ref) for cache invalidation.
"""
mutable struct TapGate{S, F, T} <: AbstractGate
    source   :: S
    callback :: F
    out      :: Cell{T}
    id       :: Int32
end

# Reading a cell inside a gate is *not* the same operation as `stream_getrecent`.
#
# A gate consumes what its input last **emitted**, exactly as Rocket's `combineLatest`
# stores whatever was `next!`ed into it. `stream_getrecent` is the deeper *pull*: applied to
# a source-carrying cell it descends into the sources and returns their values. Conflating
# the two hands rules a tuple of cells where they expect messages — or worse, silently pulls
# values that have not been published yet.
@inline __emitted(cell::Cell) = cell.value

## Propagation
#
# `write!` is the single place a value enters a cell. Delivery is synchronous and
# depth-first, which reproduces Rocket's `AsapScheduler` ordering. Unlike Rocket there is
# no scheduler indirection and no per-emission subscription object, so `LimitStackScheduler`
# has nothing to guard: recursion depth here is bounded by graph depth, not by the number
# of subscribe/next layers Rocket stacks per edge.

@inline function write!(cell::Cell, value)
    cell.value = value
    cell.emitted = true
    consumers = cell.consumers
    positions = cell.positions
    @inbounds for index in eachindex(consumers)
        offer!(consumers[index], positions[index])
    end
    actors = cell.actors
    if !isempty(actors)
        for actor in actors
            __deliver!(actor, value)
        end
    end
    return nothing
end

"""
    ReactiveMP.offer!(gate, position)

Notify `gate` that its input at `position` has a new value, firing the gate if its rule is
now satisfied. This is the static backend's equivalent of Rocket's `next_received!`.
"""
function offer! end

@inline function offer!(gate::CombineValuesGate, position::Int)
    status = gate.status
    mark_value!(status, position)
    if all_values(status) && !all_completed(status)
        __record_firing!(gate)
        __push_update!(status, gate.strategy)
        value = gate.mapfn(map(__emitted, gate.sources))
        write!(gate.out, value)
        __invoke_gate_callback(gate, value)
    end
    return nothing
end

@inline function offer!(gate::CombineSourcesGate, position::Int)
    status = gate.status
    mark_value!(status, position)
    if all_values(status) && !all_completed(status)
        __record_firing!(gate)
        __push_update!(status, gate.strategy)
        value = gate.mapfn(gate.sources)
        write!(gate.out, value)
        __invoke_gate_callback(gate, value)
    end
    return nothing
end

@inline function offer!(gate::CollectValuesGate, position::Int)
    status = gate.status
    @inbounds gate.storage[position] = __emitted(gate.sources[position])
    mark_value!(status, position)
    if all_values(status) && !all_completed(status)
        __record_firing!(gate)
        consume_values!(status)
        value = gate.mapfn(gate.storage)
        write!(gate.out, value)
        __invoke_gate_callback(gate, value)
    end
    return nothing
end

@inline function offer!(gate::MapGate, ::Int)
    __record_firing!(gate)
    write!(gate.out, gate.mapfn(__emitted(gate.source)))
    return nothing
end

@inline function offer!(gate::FilterGate, ::Int)
    __record_firing!(gate)
    value = __emitted(gate.source)
    if gate.predicate(value)
        write!(gate.out, value)
    end
    return nothing
end

@inline function offer!(gate::TapGate, ::Int)
    __record_firing!(gate)
    value = __emitted(gate.source)
    gate.callback(value)
    write!(gate.out, value)
    return nothing
end

@inline __invoke_gate_callback(gate, value) =
    __invoke_gate_callback(gate, gate.callback, value)
@inline __invoke_gate_callback(gate, ::Nothing, value) = nothing
@inline __invoke_gate_callback(gate, callback, value) = callback(gate, value)

## Completion
#
# A constant edge does not merely emit once, it *finishes*. Rocket records that in
# `cstatus`, and `PushNew`'s `vstatus .= cstatus` then leaves a finished input permanently
# fresh. Reproducing this is what keeps a gate reading `(constant, live_edge)` firing on
# every update of the live edge instead of exactly once, and it is why `ConstVariable`
# messages behave the same on both backends.

@inline function complete!(cell::Cell)
    cell.completed = true
    consumers = cell.consumers
    positions = cell.positions
    emitted = cell.emitted
    @inbounds for index in eachindex(consumers)
        __complete_input!(consumers[index], positions[index], emitted)
    end
    return nothing
end

# Single-input gates have no status arrays; completion of their source completes them.
@inline __complete_input!(
    gate::Union{MapGate, FilterGate, TapGate}, ::Int, ::Bool
) = complete!(gate.out)

@inline function __complete_input!(gate, position::Int, emitted::Bool)
    status = gate.status
    mark_completed!(status, position)
    # Only an input that actually published something counts as fresh. An edge that finished
    # empty (a `never`, or a chain of gates that never fired) must leave its slot unfilled,
    # or the gate would fire against a missing value.
    if emitted
        mark_value!(status, position)
    end
    if all_completed(status)
        complete!(gate.out)
    end
    return nothing
end

"""
    ReactiveMP.start!(backend::StaticBackend)

Bring a fully activated static graph to life.

Rocket emits a constant observable's value at *subscription* time; the static backend has
no subscription step, so this pass plays the same role: it writes every clamped constant
into the graph and then marks it finished. Call it once, after `activate!` has run on every
node and variable and before the first observation is supplied. Calling it twice is a
no-op.

Values are pushed before any completion is recorded, matching Rocket's `next!`-then-
`complete!` order — a gate whose inputs are all constants therefore fires exactly once.
"""
function start!(backend::StaticBackend)
    program = getprogram(backend)
    program.started && return backend
    program.started = true
    constants = program.constants
    @inbounds for id in constants
        cell = program.cells[id]::Cell
        # Written unconditionally: `stream_of(backend, nothing)` is a real emission of
        # `nothing`, so a `value === nothing` test would silently skip it.
        write!(cell, cell.value)
    end
    @inbounds for id in constants
        complete!(program.cells[id]::Cell)
    end
    # Seeds are published after the constants, so an initial belief overwrites nothing that a
    # clamped edge established. Unlike constants they are *not* completed: a seed is a
    # provisional value that real message updates are expected to replace.
    @inbounds for id in program.seeded
        cell = program.cells[id]::Cell
        write!(cell, cell.value)
    end
    return backend
end
