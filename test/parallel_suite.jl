using ParallelTestRunner
using Colmat
using SHA, Serialization

const TEST_GROUPS = (
    "blas_and_dense_lapacke",
    "structured_lapack",
    "orthogonal_and_factorizations",
    "eigen_schur_and_conformance",
)

mktempdir() do directory
    testsuite = Dict(group => quote
        ABIEvidence.include_traced(@__MODULE__, $(joinpath(@__DIR__, "groups", group * ".jl")))
        # A group can define CBLAS evidence bindings while being included.
        data = Base.invokelatest(ABIEvidence.fragment)
        Serialization.serialize($(joinpath(directory, group)), data)
    end for group in TEST_GROUPS)

    args = ParallelTestRunner.parse_args(ARGS)
    ParallelTestRunner.filter_tests!(testsuite, args)
    ParallelTestRunner.runtests(
        Colmat, args;
        testsuite,
        init_worker_code=quote
            using LinearAlgebra
            const COLMAT_TEST_FALLBACK = (
                BLAS.lbt_get_forward("drotm_", :ilp64),
                BLAS.lbt_get_forward("dggsvd3_", :ilp64),
            )
        end,
        init_code=quote
            using Serialization
            include($(joinpath(@__DIR__, "suite_setup.jl")))
            include($(joinpath(@__DIR__, "abi_execution_evidence.jl")))
        end,
        max_default_jobs=length(TEST_GROUPS),
    )

    # A filtered developer run exercises only the selected test groups.
    if length(testsuite) == length(TEST_GROUPS)
        library_sha256 = bytes2hex(sha256(read(Colmat.backend_library())))
        cblas_sites = Set{Tuple}()
        cblas_targets = Set{String}()
        for group in TEST_GROUPS
            data = Serialization.deserialize(joinpath(directory, group))
            ABIEvidence.merge_fragment!(data, library_sha256)
            union!(cblas_sites, data.cblas_sites)
            union!(cblas_targets, data.cblas_targets)
        end
        include("lapacke_execution_checks.jl")
        ABIEvidence.finalize(; cblas_sites, cblas_targets)
    end
end
