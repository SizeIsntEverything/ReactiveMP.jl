@testitem "ParallelMessageProduct: agrees with the sequential fold" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions, LinearAlgebra, Random

    import ReactiveMP:
        ParallelMessageProduct,
        MessagesProductFromLeftToRight,
        MessageProductContext,
        compute_product_of_messages,
        randomvar

    variable = randomvar()

    # A reduction is only a legal reordering when the product is associative, which for
    # exponential families it is (natural parameters add). Float addition is not associative,
    # so the two orders differ by reassociation error rather than being bit-identical.
    for (dim, n) in ((1, 64), (8, 64), (16, 128))
        rng = MersenneTwister(42)
        messages = map(1:n) do _
            data = if dim == 1
                NormalWeightedMeanPrecision(randn(rng), 1.0 + abs(randn(rng)))
            else
                A = randn(rng, dim, dim)
                MvNormalWeightedMeanPrecision(randn(rng, dim), A * A' + dim * I)
            end
            Message(data, false, false)
        end

        serial = compute_product_of_messages(
            MessagesProductFromLeftToRight(),
            variable,
            MessageProductContext(),
            messages,
        )
        parallel = compute_product_of_messages(
            ParallelMessageProduct(; minsize = 8, nchunks = 4),
            variable,
            MessageProductContext(),
            messages,
        )

        @test isapprox(
            mean(ReactiveMP.getdata(serial)),
            mean(ReactiveMP.getdata(parallel));
            atol = 1e-10,
        )
        @test isapprox(
            cov(ReactiveMP.getdata(serial)),
            cov(ReactiveMP.getdata(parallel));
            atol = 1e-10,
        )
    end
end

@testitem "ParallelMessageProduct: falls back below minsize and without threads" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions, Random

    import ReactiveMP:
        ParallelMessageProduct,
        MessagesProductFromLeftToRight,
        MessageProductContext,
        compute_product_of_messages,
        randomvar

    variable = randomvar()
    rng = MersenneTwister(7)
    messages = [
        Message(
            NormalWeightedMeanPrecision(randn(rng), 1.0 + abs(randn(rng))),
            false,
            false,
        ) for _ in 1:16
    ]

    serial = compute_product_of_messages(
        MessagesProductFromLeftToRight(),
        variable,
        MessageProductContext(),
        messages,
    )

    # Below `minsize`, and with a single chunk, the strategy must delegate to the sequential
    # fold — and then the result is bit-identical, not merely close.
    for strategy in (
        ParallelMessageProduct(; minsize = 1024, nchunks = 8),
        ParallelMessageProduct(; minsize = 1, nchunks = 1),
    )
        got = compute_product_of_messages(
            strategy, variable, MessageProductContext(), messages
        )
        @test ReactiveMP.getdata(got) == ReactiveMP.getdata(serial)
    end
end

@testitem "ParallelMessageProduct: single message is returned unchanged" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions

    import ReactiveMP:
        ParallelMessageProduct,
        MessageProductContext,
        compute_product_of_messages,
        randomvar

    variable = randomvar()
    messages = [Message(NormalWeightedMeanPrecision(1.0, 2.0), false, false)]
    got = compute_product_of_messages(
        ParallelMessageProduct(; minsize = 1, nchunks = 4),
        variable,
        MessageProductContext(),
        messages,
    )
    @test got === messages[1]
end

@testitem "ParallelMessageProduct: refuses to reorder a non-associative product" begin
    using Rocket, BayesBase, ExponentialFamily, Distributions, LinearAlgebra, Random

    import ReactiveMP:
        ParallelMessageProduct,
        MessagesProductFromLeftToRight,
        MessageProductContext,
        FormConstraintCheckEach,
        FormConstraintCheckLast,
        compute_product_of_messages,
        __associative_product,
        randomvar

    # A reduction reorders the fold. If the fold is not associative that is silently wrong, so the
    # strategy must detect the unsafe context itself rather than trusting the caller.
    @test __associative_product(MessageProductContext())
    @test !__associative_product(
        MessageProductContext(;
            form_constraint_check_strategy = FormConstraintCheckEach()
        ),
    )

    struct NotAssociativeProd end
    @test !__associative_product(
        MessageProductContext(; prod_constraint = NotAssociativeProd()),
    )

    # And in an unsafe context the result must equal the sequential fold *exactly*, proving the
    # parallel path was not taken at all.
    rng = MersenneTwister(11)
    variable = randomvar()
    messages = map(1:64) do _
        A = randn(rng, 16, 16)
        Message(
            MvNormalWeightedMeanPrecision(randn(rng, 16), A * A' + 16I),
            false,
            false,
        )
    end

    unsafe = MessageProductContext(;
        form_constraint_check_strategy = FormConstraintCheckEach()
    )
    sequential = compute_product_of_messages(
        MessagesProductFromLeftToRight(), variable, unsafe, messages
    )
    attempted = compute_product_of_messages(
        ParallelMessageProduct(; minsize = 1, minwork = 1, nchunks = 4),
        variable,
        unsafe,
        messages,
    )
    @test ReactiveMP.getdata(attempted) == ReactiveMP.getdata(sequential)
end
