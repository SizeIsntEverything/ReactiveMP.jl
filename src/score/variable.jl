export VariableBoundEntropy

struct VariableBoundEntropy end

function score(
    ::Type{T},
    ::VariableBoundEntropy,
    variable::RandomVariable,
    stream_postprocessors,
) where {T <: CountingReal}
    mapping = let d = degree(variable)
        (marginal) -> begin
            # The entropy of point masses is not finite
            # In this case we treat them as clamped variables, such that we should multiply
            # their influence on `d` instead of `d - 1`
            scaling = !ispointmass(marginal) ? (d - 1) : d
            entropy = convert(T, score(DifferentialEntropy(), marginal))
            return scaling * entropy
        end
    end
    backend = getbackend(variable)
    stream_of_scores = stream_map(
        backend,
        skip_initial(backend, get_stream_of_marginals(variable)),
        T,
        mapping,
    )
    stream_of_scores = postprocess_stream_of_scores(
        stream_postprocessors, stream_of_scores
    )
    return stream_of_scores
end
