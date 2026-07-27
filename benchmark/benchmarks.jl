using BenchmarkTools

const SUITE = BenchmarkGroup()

include("rules/rules.jl")
include("callbacks/callback_interest.jl")

add_rules_benchmarks(SUITE)
add_callback_interest_benchmarks(SUITE)
