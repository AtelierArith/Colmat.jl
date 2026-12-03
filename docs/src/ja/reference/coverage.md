# BLAS の対応範囲

Julia の API を実際に呼び出した結果と LBT の転送先については、
[ルーチン対応表と実行の検証記録](evidence.md)を参照してください。
ルーチンごとの計算経路や互換層の診断は[英語版の対応範囲](../../en/reference/coverage.md)にあります。

## 要素型と整数 ABI

| Julia の要素型 | BLAS の接頭辞 |
|---|---|
| `Float32` | `s` |
| `Float64` | `d` |
| `ComplexF32` | `c` |
| `ComplexF64` | `z` |

同じ共有ライブラリが LP64（32 ビット整数）と ILP64（64 ビット整数）の両方を提供します。
たとえば LP64 の Fortran シンボルは `dgemm_`、ILP64 は `dgemm_64_` です。
呼び出すシンボルによって整数 ABI が決まります。
Julia の `LinearAlgebra` は `LinearAlgebra.BlasInt` に対応する ABI を使います。
整数の幅と行列要素の精度は独立です。

## BLAS ルーチンの例

以下は `deps/rust/src/abi.rs` が提供する主なルーチンです。

| レベル | ルーチン | 対応する型 |
|---|---|---|
| 1 | `copy`, `swap`, `scal`, `axpy`, `axpby`, `iamax`, `rot`, `rotg` | 4 型すべて |
| 1 | `dot` | 実数 2 型 |
| 1 | `dotu`, `dotc` | 複素数 2 型 |
| 1 | `nrm2`, `asum` | 4 型すべて。戻り値は対応する実数型 |
| 1 | `csscal`, `zdscal`, `csrot`, `zdrot` | 実数係数と複素数配列 |
| 1 | `amax`, `amin`, `max`, `min`, `sum` | 実数 2 型 |
| 1 | `iamin` | 4 型すべて。複素数は abs1、Fortran の添字は 1 始まり |
| 2 | `gemv`, `symv`, `syr`, `syr2`, `trmv`, `trsv` | 4 型すべて |
| 2 | `ger` | 実数 2 型 |
| 2 | `geru`, `gerc`, `hemv`, `her`, `her2` | 複素数 2 型 |
| 3 | `gemm`, `gemmt`, `gemmtr`, `symm`, `syrk`, `syr2k`, `trmm`, `trsm` | 4 型すべて |
| 3 | `gemm3m`, `hemm`, `herk`, `her2k` | 複素数 2 型 |

CBLAS の互換層は行優先・列優先の格納形式、`Cint` の列挙値、複素係数のポインター、
0 始まりの `size_t` 添字を処理します。CBLAS の GEMM3M は実数 GEMM を 3 回使い、一時領域を確保します。
途中の和でオーバーフローや精度の低下が起きることがあります。
Fortran の GEMM3M は通常の複素 GEMM を使います。

LBT に登録するシンボルは、Fortran、CBLAS、LAPACKE を合わせて各整数 ABI で 3,116 個です。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> cfg = BLAS.get_config();

julia> libs = filter(l -> realpath(l.libname) == realpath(Colmat.backend_library()), cfg.loaded_libs);

julia> Set(l.interface for l in libs) == Set([:lp64, :ilp64])
true

julia> all(length(BLAS.lbt_forwarded_funcs(cfg, l)) == 3116 for l in libs)
true
```

帯・パック格納のルーチンなどを含む全シンボルの登録状況は、
[ルーチン対応表と実行の検証記録](evidence.md)から参照できます。
Colmat が登録しないルーチンは、同じ整数 ABI に転送先が設定済みであれば、そのバックエンドを使います。

## LAPACK と一時領域

LU、Cholesky、SVD、QR、一般・自己随伴や一般化の固有値分解、Schur 分解のルーチンを提供します。
一部のドライバーはオプションに応じて既存のバックエンドに処理を委譲します。
例については[バックエンドとフォールバック](../manual/backend.md)を参照してください。

GEMM は Julia のバッファーを借用して colmat-rs の行列積を実行します。
GEMV は一時ベクトルに計算し、結果を出力先にコピーします。
他のルーチンは格納形式の展開やワークスペースのために一時領域を確保する場合があります。
