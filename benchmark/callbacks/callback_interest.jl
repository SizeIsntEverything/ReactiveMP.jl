using BenchmarkTools
using ReactiveMP

import ReactiveMP: MessageMapping, merge_callbacks

struct CallbackInterestBenchmarkNode end

@node CallbackInterestBenchmarkNode Stochastic [out, in]

@rule CallbackInterestBenchmarkNode(:out, Marginalisation) (m_in::Int,) =
    m_in + 1

function callback_interest_mapping(callbacks)
    return MessageMapping(
        CallbackInterestBenchmarkNode,
        Val(:out),
        Marginalisation(),
        Val((:in,)),
        nothing,
        nothing,
        (),
        CallbackInterestBenchmarkNode(),
        nothing,
        callbacks,
    )
end

function add_callback_interest_benchmarks(suite)
    suite["Callbacks"] = BenchmarkGroup(["Callbacks"])
    suite["Callbacks"]["Message rule"] = BenchmarkGroup([
        "Callbacks", "Message rule"
    ])

    messages = (Message(1, false, false),)
    marginals = nothing
    after_iteration_only = (after_iteration = (event) -> nothing,)
    callbacks = (
        "none" => nothing,
        "target after_iteration only" => after_iteration_only,
        "target merged after_iteration only" =>
            merge_callbacks(nothing, after_iteration_only),
        "observed after_message_rule_call" => (
            after_message_rule_call = (event) -> nothing,
        ),
    )

    for (name, callback) in callbacks
        mapping = callback_interest_mapping(callback)
        suite["Callbacks"]["Message rule"][name] =
            @benchmarkable $mapping($messages, $marginals)
    end
end
