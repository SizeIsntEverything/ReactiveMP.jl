export StaticBackend

# ---------------------------------------------------------------------------------
# The static backend represents a factor graph as a flat, integer-indexed dataflow
# program instead of a tree of Rocket observables.
#
# There are exactly two runtime objects:
#
#   * `Cell`  — a mutable slot holding the most recent value of one edge. Because a cell
#               is a shared mutable object, fan-out and caching are free: there is no
#               need for `multicast`, `ref_count`, `share_recent` or a subject per edge.
#
#   * `Gate`  — one deferred computation. A gate watches N cells, and fires when its
#               firing rule is satisfied, writing into exactly one output cell.
#
# Both carry an integer `id` into the program's tables, which is what makes a derived
# firing schedule (see `abstract.jl`) expressible as a plain `Vector{Int32}`.
# ---------------------------------------------------------------------------------

"""
    ReactiveMP.StaticProgram

The flat representation of one factor graph, accumulated during
[`ReactiveMP.activate!`](@ref) by the [`ReactiveMP.StaticBackend`](@ref) methods of the
stream constructors.

Fields:
- `cells` — every [`ReactiveMP.Cell`](@ref) in the graph, indexed by its `id`
- `gates` — every gate, indexed by its `id`
- `ingress` — ids of the cells that observations are written into (data variables)
- `constants` — ids of clamped cells, published once by [`ReactiveMP.start!`](@ref)
- `seeded` — ids of cells carrying an initial message or marginal, also published by
  [`ReactiveMP.start!`](@ref)
- `schedule` — the derived firing order, one inference iteration long, and `runs` the same
  order compiled into monomorphic [`ReactiveMP.TypedRun`](@ref)s. Both empty until
  [`ReactiveMP.derive_schedule!`](@ref) runs; while empty, execution uses freshness-driven
  push mode.
- `recorded` / `recording` — scratch space for observing a wave's firing order. `recording` is
  consulted by `offer!`, so it is a plain `Bool` rather than anything cleverer.

The program is built once and never mutated during inference; only cell *values* change.
"""
mutable struct StaticProgram
    cells     :: Vector{Any}
    gates     :: Vector{Any}
    ingress   :: Vector{Int32}
    constants :: Vector{Int32}
    seeded    :: Vector{Int32}
    schedule  :: Vector{Int32}
    recorded  :: Vector{Int32}
    runs      :: Vector{Any}
    started   :: Bool
    recording :: Bool
end

StaticProgram() = StaticProgram(
    Vector{Any}(),
    Vector{Any}(),
    Int32[],
    Int32[],
    Int32[],
    Int32[],
    Int32[],
    Vector{Any}(),
    false,
    false,
)

"""
    ReactiveMP.StaticBackend()

An [`ReactiveMP.AbstractInferenceBackend`](@ref) that compiles a factor graph into a
[`ReactiveMP.StaticProgram`](@ref) and executes message passing over flat arrays, with no
Rocket.jl machinery involved.

Pass it when constructing variables; every variable and node of one graph must share the
same backend instance, because they all contribute to the same program:

```julia
backend = ReactiveMP.StaticBackend()
x = randomvar(; backend = backend)
y = datavar(; backend = backend)
```

See also: [`ReactiveMP.RocketBackend`](@ref), [`ReactiveMP.StaticProgram`](@ref)
"""
struct StaticBackend{P} <: AbstractInferenceBackend
    program::P
end

StaticBackend() = StaticBackend(StaticProgram())

getprogram(backend::StaticBackend) = backend.program

Base.show(io::IO, backend::StaticBackend) = print(
    io,
    "StaticBackend(",
    length(getprogram(backend).cells),
    " cells, ",
    length(getprogram(backend).gates),
    " gates)",
)

## Cells

"""
    ReactiveMP.Cell{T}

A mutable slot holding the most recent value of one graph edge, for the
[`ReactiveMP.StaticBackend`](@ref).

`value` is `nothing` until the edge first produces something, which is exactly the
convention `Rocket.getrecent` uses, so [`ReactiveMP.DeferredMessage`](@ref) and the
`is_initial` reset hooks work against cells unchanged.

`consumers` lists the gates that read this cell and `positions` the input slot each one
reads it on — two parallel vectors rather than a `Vector{Tuple{Any, Int}}`, because
`Tuple{Any, Int}` is not `isbits` and would box on every element access. Profiling put that
boxing at ~15% of the wave. `producer` is the gate that writes into it, or `nothing` for a
constant (`ReactiveMP.stream_of`) or an observation slot.

`actors` holds external subscribers attached through
[`ReactiveMP.stream_subscribe!`](@ref) — this is how RxInfer and user code observe
posteriors.

`completed` marks a cell that will never change again — a clamped constant from
[`ReactiveMP.stream_of`](@ref). This flag is load-bearing rather than cosmetic: under the
`PushNew` rule a completed input counts as permanently fresh (Rocket implements the same
thing by copying `cstatus` into `vstatus`), so a gate reading one constant and one live
edge fires on every update of the live edge rather than exactly once.

`pull` marks a cell whose value is a *group of other cells* rather than a value — the
output of a `combineLatestUpdates`-style gate, which carries its sources so that
[`ReactiveMP.DeferredMessage`](@ref) can decide later whether the rule is worth running at
all. Reading such a cell must descend one more level, which is exactly what
`Rocket.getrecent` does for a `CombineLatestUpdatesObservable` (it is defined as
`getrecent(observable.sources)`). Getting this wrong is silent and nasty: the rule would
receive cells where it expects messages.

`emitted` records whether this cell has ever published anything. It is separate from
`value !== nothing` because `stream_of(backend, nothing)` publishes a genuine `nothing`.
Completion consults it: an edge that finishes *without* ever emitting must not leave its
consumers thinking they have a fresh value, which is Rocket's `if ustatus[index]` guard in
`complete_received!`. Skipping that check makes gates fire against empty inputs.
"""
mutable struct Cell{T}
    value     :: Union{Nothing, T}
    consumers :: Vector{Any}
    positions :: Vector{Int}
    actors    :: Vector{Any}
    producer  :: Any
    program   :: StaticProgram
    id        :: Int32
    completed :: Bool
    pull      :: Bool
    emitted   :: Bool
end

function Cell(program::StaticProgram, ::Type{T}) where {T}
    cell = Cell{T}(
        nothing,
        Vector{Any}(),
        Vector{Int}(),
        Vector{Any}(),
        nothing,
        program,
        Int32(length(program.cells) + 1),
        false,
        false,
        false,
    )
    push!(program.cells, cell)
    return cell
end

getprogram(cell::Cell) = cell.program

Base.show(io::IO, cell::Cell{T}) where {T} =
    print(io, "Cell{", T, "}(#", cell.id, ", ", cell.value, ")")

# The pull side of the protocol. `Cell` deliberately mirrors `Rocket.getrecent`'s
# `nothing`-means-unset convention.
@inline stream_getrecent(cell::Cell) =
    cell.pull ? stream_getrecent(cell.value) : cell.value
@inline stream_getrecent(::StaticBackend, cell::Cell) = stream_getrecent(cell)

# `stream_getrecent(::ManyOf)` lives in `nodes/interfaces.jl`, where `ManyOf` is defined.

# `Rocket.getrecent` is part of ReactiveMP's public read surface (`@autoupdates` in
# RxInfer calls it), so cells answer to it as well. No Rocket machinery is involved;
# only the name is shared.
Rocket.getrecent(cell::Cell) = stream_getrecent(cell)

## Firing strategies

# Only two of Rocket's update strategies are reachable from ReactiveMP. `PushEach` fires
# on every input arrival; `PushNew` fires only once every input has arrived since the
# last firing, which is what implements the message-passing schedule.
@inline __push_update!(status, ::PushEach) = nothing
@inline __push_update!(status, ::PushNew) = consume_values!(status)

## `reset_freshness!` for static gates lives in `gates.jl`, where `AbstractGate` is defined.
