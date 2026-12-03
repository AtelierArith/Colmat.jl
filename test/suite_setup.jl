using Test, LinearAlgebra, Random, Libdl

# A worker can run more than one group. Use the forwards captured before
# Colmat was loaded in that process.
const fallback_rotm, fallback_lapack = if isdefined(Main, :COLMAT_TEST_FALLBACK)
    Main.COLMAT_TEST_FALLBACK
else
    (BLAS.lbt_get_forward("drotm_", :ilp64), BLAS.lbt_get_forward("dggsvd3_", :ilp64))
end
using Colmat
if isdefined(Main, :COLMAT_TEST_FALLBACK)
    Colmat.load_backend()
    BLAS.set_num_threads(1)
end
