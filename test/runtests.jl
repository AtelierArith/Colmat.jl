using Test

include("abi_execution_evidence.jl")

if get(ENV, "COLMAT_TEST_SERIAL", "false") == "true"
    ABIEvidence.include_traced(Main, joinpath(@__DIR__, "suite.jl"))
    ABIEvidence.finalize()
else
    include("parallel_suite.jl")
end
