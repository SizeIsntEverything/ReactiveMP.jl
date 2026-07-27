# Scheduled execution: the static backend's fast path.
#
# Push mode (`gates.jl`) is the reference semantics, and it is slow for a structural reason.
# A flat program is type-erased, so every edge costs a dynamic `offer!` dispatch through
# `Cell.consumers::Vector{Any}`, where Rocket specializes each pipeline at compile time.
# Measured on the three benchmark models, push mode runs 4-25x slower than Rocket; making the
# freshness checks O(1) and unboxing the consumer list together recovered only ~7%, which
# confirms the cost is dispatch rather than bookkeeping.
#
# The schedule removes it in two steps:
#
#   1. The firing *order* is fixed, so no consumer traversal and no freshness bookkeeping is
#      needed at run time. `write!`'s recursion disappears; a gate just computes and stores.
#
#   2. Consecutive gates of the same concrete type are grouped into a `TypedRun{G}`, whose
#      inner loop is monomorphic. The dynamic dispatch drops from once per gate to once per
#      run — which is the "fuse whole repeated tiles rather than scalar operations" conclusion
#      of the previous attempt's postmortem, obtained from the schedule instead of from a
#      region-discovery compiler.

"""
    ReactiveMP.TypedRun{G}

A maximal stretch of consecutively-firing gates that all share the concrete type `G`. Holding
them in a `Vector{G}` rather than a `Vector{Any}` is the whole point: the inner loop resolves
`fire!` statically.
"""
struct TypedRun{G}
    gates::Vector{G}
end

Base.length(run::TypedRun) = length(run.gates)

"""
    ReactiveMP.fire!(gate)

Compute a gate's value and store it, unconditionally.

The freshness checks of [`ReactiveMP.offer!`](@ref) are deliberately absent: the schedule
already encodes *when* each gate fires, so re-deriving it per firing would be pure overhead.
For the same reason the `is_initial` reset callbacks are skipped — they exist only to steer
freshness, and there is no freshness left to steer.
"""
function fire! end

@inline function fire!(gate::CombineValuesGate)
    __publish!(gate.out, gate.mapfn(map(__emitted, gate.sources)))
    return nothing
end

@inline function fire!(gate::CombineSourcesGate)
    __publish!(gate.out, gate.mapfn(gate.sources))
    return nothing
end

@inline function fire!(gate::CollectValuesGate)
    sources = gate.sources
    storage = gate.storage
    @inbounds for index in eachindex(sources)
        storage[index] = __emitted(sources[index])
    end
    __publish!(gate.out, gate.mapfn(storage))
    return nothing
end

@inline function fire!(gate::MapGate)
    __publish!(gate.out, gate.mapfn(__emitted(gate.source)))
    return nothing
end

@inline function fire!(gate::FilterGate)
    # A filter is the one gate whose firing genuinely depends on the value, so the predicate
    # has to be re-evaluated. Its downstream gates are in the schedule regardless; they simply
    # recompute from an unchanged input, exactly as they would under Rocket when the filter
    # swallows an emission.
    value = __emitted(gate.source)
    gate.predicate(value) && __publish!(gate.out, value)
    return nothing
end

@inline function fire!(gate::TapGate)
    value = __emitted(gate.source)
    gate.callback(value)
    __publish!(gate.out, value)
    return nothing
end

# Storing a value without propagating: the schedule drives propagation, so a firing only has
# to make its result visible and notify external subscribers.
@inline function __publish!(cell::Cell, value)
    __store!(cell, value)
    actors = cell.actors
    if !isempty(actors)
        for actor in actors
            __deliver!(actor, value)
        end
    end
    return nothing
end

@inline function __store!(cell::Cell, value)
    cell.value = value
    cell.emitted = true
    return nothing
end

"""
    ReactiveMP.fire_nodeliver!(gate)

[`ReactiveMP.fire!`](@ref) without actor delivery, for use inside a parallel region. The
caller is responsible for replaying delivery serially.
"""
@inline fire_nodeliver!(gate::CombineValuesGate) =
    __store!(gate.out, gate.mapfn(map(__emitted, gate.sources)))
@inline fire_nodeliver!(gate::CombineSourcesGate) =
    __store!(gate.out, gate.mapfn(gate.sources))
@inline fire_nodeliver!(gate::MapGate) =
    __store!(gate.out, gate.mapfn(__emitted(gate.source)))
@inline function fire_nodeliver!(gate::CollectValuesGate)
    sources = gate.sources
    storage = gate.storage
    @inbounds for index in eachindex(sources)
        storage[index] = __emitted(sources[index])
    end
    __store!(gate.out, gate.mapfn(storage))
    return nothing
end

"""
    ReactiveMP.derive_schedule!(backend::StaticBackend)

Determine the firing order of one inference iteration and compile it into monomorphic runs.

The order is obtained by observing a single push-mode wave over the already-started graph, so
it is the push-mode order by construction rather than by re-derivation — which is the part the
previous attempt got wrong, reconstructing an order from numeric traces and landing just
inside its error budget.

Returns the backend. Idempotent.
"""
function derive_schedule!(backend::StaticBackend; prune::Bool = true)
    program = getprogram(backend)
    isempty(program.schedule) || return backend
    program.started || throw(
        ArgumentError(
            "`derive_schedule!` requires a started graph; call `ReactiveMP.start!` first.",
        ),
    )
    isempty(program.recorded) && throw(
        ArgumentError(
            "No firing order has been recorded yet. Run one wave with `ReactiveMP.record_schedule!` active before calling `derive_schedule!`.",
        ),
    )

    order = prune ? __live_subset(program) : copy(program.recorded)
    append!(program.schedule, order)
    program.runs = __compile_runs(program)
    return backend
end

"""
    ReactiveMP.live_gates(program)

The set of gate ids whose output is (transitively) read by something outside the graph.

Liveness roots are the cells carrying external subscribers — the posteriors, predictions and
free-energy terms someone actually asked for. Walking their producers backwards gives every
computation that contributes to an answer; everything else in the recorded firing order is
work whose result is discarded.

Measured on the benchmark models, 45-85% of scheduled gates are dead. Rocket cannot avoid
them: `DeferredMessage` spares the *rule call*, but the gate still fires, allocates and
notifies its consumers. A static program can simply not schedule them.
"""
function live_gates(program::StaticProgram)
    live = Set{Int32}()
    visited = Set{Int32}()
    frontier = Int32[]

    for cell in program.cells
        c = cell::Cell
        if !isempty(c.actors)
            push!(frontier, c.id)
            push!(visited, c.id)
        end
    end

    while !isempty(frontier)
        cell = program.cells[pop!(frontier)]::Cell
        producer = cell.producer
        isnothing(producer) && continue
        push!(live, producer.id)
        for source in gate_sources(producer)
            if !(source.id in visited)
                push!(visited, source.id)
                push!(frontier, source.id)
            end
        end
    end

    return live
end

function __live_subset(program::StaticProgram)
    live = live_gates(program)
    return Int32[id for id in program.recorded if id in live]
end

"""
    ReactiveMP.record_schedule!(f, backend::StaticBackend)

Run `f()` with firing-order recording enabled, then return the recorded order.

Recording is a debug/compile-time facility, not part of the hot path: `offer!` consults a
single `Bool` on the program, and the branch is only taken while compiling.
"""
function record_schedule!(f, backend::StaticBackend)
    program = getprogram(backend)
    empty!(program.recorded)
    program.recording = true
    try
        f()
    finally
        program.recording = false
    end
    return program.recorded
end

"""
    ReactiveMP.gate_sources(gate)

The input cells of a gate, uniformly as a tuple, whatever its arity.
"""
@inline gate_sources(gate::Union{CombineValuesGate, CombineSourcesGate}) =
    gate.sources
@inline gate_sources(gate::CollectValuesGate) = gate.sources
@inline gate_sources(gate::Union{MapGate, FilterGate, TapGate}) = (gate.source,)

# Group the schedule by *dependency level*, then by concrete type within each level.
#
# Grouping gates that are merely adjacent in firing order is useless: the order is depth-first,
# so consecutive gates almost always have different types (measured mean run length 1.0). But
# gates at the same level have no dependency path between them within an iteration, so they may
# be executed in any order — which lets every same-type gate in a level collapse into one
# monomorphic run. For a plate of N identical observation nodes that is one run of N instead of
# N runs of 1.
#
# Levels are computed in a single forward pass over the schedule, which is sound because each
# gate fires exactly once per iteration and the recorded order is by construction topological.
function __compile_runs(program::StaticProgram)
    schedule = program.schedule
    isempty(schedule) && return Vector{Any}()

    gates = program.gates
    levels = zeros(Int32, length(gates))
    assigned = falses(length(gates))

    maxlevel = 0
    for id in schedule
        gate = gates[id]
        level = 1
        for source in gate_sources(gate)
            producer = source.producer
            isnothing(producer) && continue
            pid = producer.id
            # Only producers that already fired *this* iteration constrain us. A value left
            # over from the previous iteration is simply available.
            if checkbounds(Bool, assigned, pid) && assigned[pid]
                level = max(level, Int(levels[pid]) + 1)
            end
        end
        levels[id] = level
        assigned[id] = true
        maxlevel = max(maxlevel, level)
    end

    # Bucket by (level, concrete type), preserving level order.
    runs = Vector{Any}()
    buckets = Dict{DataType, Vector{Any}}()
    for level in 1:maxlevel
        empty!(buckets)
        for id in schedule
            levels[id] == level || continue
            gate = gates[id]
            push!(get!(buckets, typeof(gate), Vector{Any}()), gate)
        end
        for (_, bucket) in buckets
            push!(runs, __as_typed_run(bucket))
        end
    end
    return runs
end

function __as_typed_run(bucket::Vector{Any})
    G = typeof(bucket[1])
    return TypedRun{G}(collect(G, bucket))
end

## Parallel execution
#
# MEASURED RESULT: threading does not help, and hurts. On 6 threads versus 1, the levels-based
# parallel path ran at 0.61-0.87x of serial across every benchmark model, with both a per-index
# `Threads.@threads` and a chunked `@spawn` partition:
#
#     hub d=1024        162 us serial -> 203 us threaded    (0.80x)
#     hub d=4096        777 us serial -> 894 us threaded     (0.87x)
#     structured n=256   43 us serial ->  71 us threaded     (0.61x)
#     chain n=1024     3014 us serial -> 3680 us threaded    (0.82x)
#
# The parallelism is genuinely there — 100% of a plate model's gates sit in provably independent
# wide levels — but the granularity is wrong. A gate carries ~80ns of pointer-chasing work, so
# fork/join costs more than it distributes, and six threads contend for memory bandwidth rather
# than adding throughput. The previous acceleration attempt reached the same conclusion with a
# far more optimized executor: 0.630s on one thread, 0.613s on six.
#
# Threading only becomes worth revisiting once a unit of work is much larger than a single
# boxed-cell update — i.e. after the value plane is typed and gates operate on arrays. Kept here
# opt-in (`threaded = false` by default) because the level analysis and `is_parallel_safe` trait
# are the reusable parts.
#
# A level is a set of gates with no dependency path between them *within* an iteration, and
# every cell has exactly one producer, so gates in one level never write the same slot. That
# makes a level data-race free by construction — which is the one structural advantage the
# static program has over Rocket, whose propagation is a recursive cascade with no notion of
# which operations are independent.
#
# "By construction" only covers the dataflow, though. Two things still have to be excluded:
#
#   * gates whose mapping function touches state shared with other gates. `ChainOutboundMapping`
#     and `ChainInvalidationCallback` both mutate the `EqualityChain`'s cache bitvectors, which
#     are shared across the whole chain.
#   * actor delivery. Publishing to an external subscriber runs arbitrary user code, so it is
#     hoisted out of the parallel region and replayed serially afterwards.

"""
    ReactiveMP.is_parallel_safe(gate)

Whether a gate may be fired concurrently with its level-mates.

Conservative: `false` unless the gate's mapping function is known not to touch shared state.
A wrong `true` here is a data race, so new gate kinds and new mapping functions default to
serial until someone establishes otherwise.
"""
is_parallel_safe(::AbstractGate) = false
is_parallel_safe(gate::CombineValuesGate) = __pure_mapping(gate.mapfn)
is_parallel_safe(gate::CombineSourcesGate) = __pure_mapping(gate.mapfn)
is_parallel_safe(gate::CollectValuesGate) = __pure_mapping(gate.mapfn)
is_parallel_safe(gate::MapGate) = __pure_mapping(gate.mapfn)

# `TapGate` exists only for its side effect, so it is never safe.
is_parallel_safe(::TapGate) = false

__pure_mapping(::typeof(identity)) = true
__pure_mapping(::MessageMapping) = true
__pure_mapping(::MarginalMapping) = true
__pure_mapping(_) = false

"""
    ReactiveMP.run_iteration!(backend::StaticBackend)

Execute one inference iteration over the compiled schedule.

Observations must be written to the ingress cells first — see
[`ReactiveMP.new_observation!`](@ref) — and posteriors read from the marginal cells afterwards.
"""
function run_iteration!(
    backend::StaticBackend; threaded::Bool = false, minwidth::Int = 64
)
    program = getprogram(backend)
    runs = program.runs
    isempty(runs) && throw(
        ArgumentError(
            "No compiled schedule; call `ReactiveMP.derive_schedule!` first.",
        ),
    )
    if threaded && Threads.nthreads() > 1
        for run in runs
            __execute_run_threaded!(run, minwidth)
        end
    else
        for run in runs
            __execute_run!(run)
        end
    end
    return nothing
end

# Narrow or unsafe runs fall back to serial. `minwidth` exists because a level has to be wide
# enough for the work to cover the fork/join cost.
@inline function __execute_run_threaded!(run::TypedRun{G}, minwidth::Int) where {G}
    gates = run.gates
    if length(gates) < minwidth || !is_parallel_safe(first(gates))
        return __execute_run!(run)
    end
    # Contiguous chunks, one task per thread rather than one per gate: at ~80ns of work per
    # gate, per-index task creation costs more than the work it distributes.
    nchunks = min(Threads.nthreads(), length(gates))
    Threads.@sync for chunk in 1:nchunks
        Threads.@spawn begin
            lo = div((chunk - 1) * length(gates), nchunks) + 1
            hi = div(chunk * length(gates), nchunks)
            @inbounds for index in lo:hi
                fire_nodeliver!(gates[index])
            end
        end
    end
    # Actor delivery replayed serially: it runs user code and must not race.
    @inbounds for index in eachindex(gates)
        __deliver_pending!(gates[index].out)
    end
    return nothing
end

@inline function __deliver_pending!(cell::Cell)
    actors = cell.actors
    isempty(actors) && return nothing
    value = cell.value
    for actor in actors
        __deliver!(actor, value)
    end
    return nothing
end

# The one dynamic dispatch per run. Everything inside is statically resolved.
@inline function __execute_run!(run::TypedRun{G}) where {G}
    gates = run.gates
    @inbounds for index in eachindex(gates)
        fire!(gates[index])
    end
    return nothing
end

"""
    ReactiveMP.schedule_summary(backend::StaticBackend)

How well the schedule fused: the number of gates, the number of monomorphic runs, and the mean
run length. A mean near 1 means the model's gate types alternate and the typed-run grouping is
buying nothing — worth knowing before trusting a benchmark.
"""
function schedule_summary(backend::StaticBackend)
    program = getprogram(backend)
    ngates = length(program.schedule)
    nruns = length(program.runs)
    return (
        gates = ngates,
        runs = nruns,
        mean_run_length = iszero(nruns) ? 0.0 : ngates / nruns,
        recorded = length(program.recorded),
        pruned = length(program.recorded) - ngates,
    )
end
