# Freshness bookkeeping for static gates.
#
# Every input arrival asks the same two questions: "are all inputs fresh?" and "are all
# inputs completed?". Answering them by scanning a `BitVector` is O(arity) per arrival and
# dominates the wave for high-degree variables, so both answers are kept O(1).
#
# Rocket solves this by picking a storage width per arity (`UInt8UpdatesStatus` and friends);
# the same idea here, with two cases:
#
#   * `MaskStatus`  — arity <= 64. Two `UInt64` words; "all fresh" is one integer compare.
#   * `CountStatus` — wider. `BitVector`s plus maintained population counts, so the check
#                     stays O(1) even for a variable of degree 1000.

abstract type AbstractFreshness end

mutable struct MaskStatus <: AbstractFreshness
    values    :: UInt64
    completed :: UInt64
    mask      :: UInt64
end

mutable struct CountStatus <: AbstractFreshness
    values     :: BitVector
    completed  :: BitVector
    nvalues    :: Int
    ncompleted :: Int
    size       :: Int
end

"""
    ReactiveMP.freshness(n)

Build the freshness tracker for a gate of arity `n`, choosing a representation whose
"all inputs ready" test is O(1).
"""
function freshness(n::Int)
    if n <= 64
        mask = n == 64 ? typemax(UInt64) : (UInt64(1) << n) - UInt64(1)
        return MaskStatus(UInt64(0), UInt64(0), mask)
    end
    return CountStatus(falses(n), falses(n), 0, 0, n)
end

@inline function mark_value!(status::MaskStatus, position::Int)
    status.values |= (UInt64(1) << (position - 1))
    return nothing
end

@inline function mark_value!(status::CountStatus, position::Int)
    @inbounds if !status.values[position]
        status.values[position] = true
        status.nvalues += 1
    end
    return nothing
end

@inline function mark_completed!(status::MaskStatus, position::Int)
    status.completed |= (UInt64(1) << (position - 1))
    return nothing
end

@inline function mark_completed!(status::CountStatus, position::Int)
    @inbounds if !status.completed[position]
        status.completed[position] = true
        status.ncompleted += 1
    end
    return nothing
end

@inline all_values(status::MaskStatus) = status.values == status.mask
@inline all_values(status::CountStatus) = status.nvalues == status.size

@inline all_completed(status::MaskStatus) = status.completed == status.mask
@inline all_completed(status::CountStatus) = status.ncompleted == status.size

# `PushNew`: consume the freshness of every input that has not completed. A completed input
# stays fresh forever, which is what keeps a gate fed by one constant and one live edge firing
# on every update of the live edge.
@inline function consume_values!(status::MaskStatus)
    status.values = status.completed
    return nothing
end

@inline function consume_values!(status::CountStatus)
    copyto!(status.values, status.completed)
    status.nvalues = status.ncompleted
    return nothing
end

# `reset_freshness!`'s primitive: mark everything fresh again.
@inline function fill_values!(status::MaskStatus)
    status.values = status.mask
    return nothing
end

@inline function fill_values!(status::CountStatus)
    fill!(status.values, true)
    status.nvalues = status.size
    return nothing
end
