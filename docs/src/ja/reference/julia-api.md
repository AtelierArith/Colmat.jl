# LinearAlgebra API 対応表

このページは、`LinearAlgebra` の呼び出しがどの BLAS・LAPACK ルーチンを使い、`using Colmat` の後に
そのルーチンをどのライブラリが担当するかを一覧にします。目的別の説明は
[線型代数ユーザー向けガイド](../manual/linear-algebra.md)にあります。

## 表の読み方

- **対象。** Julia 1.13 と、それに付属する LAPACK 3.12 のインターフェースについての対応です。
  引数は `Matrix`・`Vector`（およびストライド付きのビュー）で、要素型は `Float32`、`Float64`、
  `ComplexF32`、`ComplexF64` です。その他の配列型や要素型は、関数によって、Julia の汎用コードを使うか、
  先に変換されます。この表には含めていません。
- **ルーチン。** 型の接頭辞を除いた名前で示します。`sy`・`he` と `or`・`un` は、実数版と複素数版です。
  ここに挙げていない補助ルーチンを呼ぶこともあります。
- **担当。** 「Colmat」は、Colmat がそのシンボルを両方の整数インターフェースについて登録していることを
  表します。「元」は、Colmat が登録しておらず、以前から担当していたライブラリ（標準の環境では OpenBLAS）に
  呼び出しが届くことを表します。「Julia」は、BLAS・LAPACK のルーチンを呼ばないことを表します。
- **注記。** † を付けたルーチンは Colmat が登録していますが、特定のオプションを元のバックエンドに
  委譲します。ここに挙げた呼び出しは、特に断らない限りネイティブのオプションを使います。
  [バックエンドとフォールバック](../manual/backend.md)を参照してください。

担当の列は `BLAS.lbt_find_backing_library` で再現できます。このページの末尾の doctest が、
ここに挙げたシンボルを確認しています。主要な呼び出しについて別途実測した結果は、
[Julia API の実測対応表](../../reference/support-matrix.md)にあります。

## 行列とベクトルの積

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `A * B`、`mul!(C, A, B)`、`mul!(C, A, B, α, β)`（`A'`・`transpose(A)` を含む場合も）  | `gemm` | Colmat |
| `A * A'`、`A' * A`、`A * transpose(A)` | `syrk`、`herk` | Colmat |
| `Symmetric(A) * B`、`B * Hermitian(A)` | `symm`。複素エルミートは `hemm` | Colmat |
| `A * x`、`A' * x`、`mul!(y, A, x)` | `gemv` | Colmat |
| `Symmetric(A) * x`、`Hermitian(A) * x` | `symv`。複素エルミートは `hemv` | Colmat |
| `UpperTriangular(A) * x`、`LowerTriangular(A) * B`、三角行列を掛ける `lmul!`・`rmul!` | `trmv`、`trmm` | Colmat |
| 2×2・3×3 の積 | — | Julia |
| `dot(x, y)` | `dot`（実数）、`dotc`（複素数） | Colmat |
| `BLAS.dotu(x, y)` | `dotu` | Colmat |
| 要素数 32 以上の `norm(x)` | `nrm2` | Colmat |
| 要素数 32 以上の実ベクトルの `norm(x, 1)` | `asum` | Colmat |
| それより短いベクトルの `norm(x)`・`norm(x, 1)`、複素ベクトルの `norm(x, 1)` | — | Julia |
| `BLAS.axpy!`、`BLAS.axpby!`、`BLAS.scal!`、`BLAS.blascopy!`、`BLAS.iamax`、`BLAS.rot!` | `axpy`、`axpby`、`scal`、`copy`、`iamax`、`rot` | Colmat |
| `BLAS.ger!`、`BLAS.syr!`、`BLAS.her!` | `ger`・`gerc`、`syr`、`her` | Colmat |
| `BLAS.gbmv!`、`BLAS.sbmv!`、`BLAS.hbmv!`、`BLAS.spmv!`、`BLAS.hpmv!` | 帯・パック格納の積 | Colmat |

## 三角行列の求解と逆行列

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `UpperTriangular(A) \ x`、`LowerTriangular(A) \ B`、三角行列による `ldiv!` | `trtrs` | Colmat |
| `B / UpperTriangular(A)`, 三角行列による `rdiv!` | `trsm` | Colmat |
| `inv(UpperTriangular(A))` | `trtrs`（単位行列を右辺とする求解） | Colmat |
| `LinearAlgebra.inv!(UpperTriangular(A))` | `trtri` | Colmat |
| `BLAS.trsv!`、`BLAS.trsm!` | `trsv`、`trsm` | Colmat |
| `cond(UpperTriangular(A), 1)`、`cond(UpperTriangular(A), Inf)` | `trcon` | 元 |

## 一般の連立一次方程式

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `lu(A)`、`lu!(A)` | `getrf` | Colmat |
| `lu(A) \ b`、`ldiv!(lu(A), b)`、転置・随伴の求解 | `getrs` | Colmat |
| 正方の一般行列 `A` に対する `A \ b` | `getrf`、`getrs` | Colmat |
| `inv(A)` | `getrf`、`getri` | Colmat |
| `det(A)`、`logdet(A)`、`logabsdet(A)` | `getrf` | Colmat |
| `cond(A, 1)`、`cond(A, Inf)` | `inv` 経由で `getrf`、`getri` | Colmat |
| `LAPACK.gesv!` | `gesv` | Colmat |
| `LAPACK.gecon!` | `gecon` | 元 |
| `LAPACK.gesvx!` | `gesvx` | 元 |
| `gerfs` の直接呼び出し（Julia にラッパーはありません） | `gerfs` | 元 |
| `lu(Tridiagonal(...))`、`Tridiagonal(...) \ b` | — | Julia |
| `LAPACK.gtsv!`、`LAPACK.gttrf!`、`LAPACK.gttrs!` | `gtsv`、`gttrf`、`gttrs` | Colmat |
| `LAPACK.gbtrf!`、`LAPACK.gbtrs!` | `gbtrf`、`gbtrs` | Colmat |

## 対称・エルミートな連立一次方程式

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `cholesky(A)`、`cholesky(Hermitian(A))`、`cholesky!` | `potrf` | Colmat |
| `cholesky(A) \ b` | `potrs` | Colmat |
| `inv(cholesky(A))` | `potri` | Colmat |
| `cholesky(A, RowMaximum())` | `pstrf` | Colmat |
| `isposdef(A)` | `A` がエルミートであることを確認した後、`potrf` | Colmat |
| 実数の `A` に対する `bunchkaufman(Symmetric(A))`、`bunchkaufman(Hermitian(A))` | `sytrf`（実数）、`hetrf` | Colmat |
| 同じ型に対する `bunchkaufman(A, true)`（rook ピボット選択） | `sytrf_rook`（実数）、`hetrf_rook` | Colmat |
| 実数の `A` に対する `Symmetric(A) \ b`、`Hermitian(A) \ b` | `sytrf`・`hetrf`、`sytrs`・`hetrs` | Colmat |
| 同じ型に対する `inv(bunchkaufman(...))` | `sytri`・`hetri` | Colmat |
| 複素対称の `A` に対する `bunchkaufman(Symmetric(A))`、`Symmetric(A) \ b` | `csytrf`、`zsytrf`、`csytrs`、`zsytrs` | 元 |
| `LAPACK.pttrf!`、`LAPACK.pttrs!`、`LAPACK.ptsv!` | `pttrf`、`pttrs`、`ptsv` | Colmat |
| `pocon`、`sycon`、`hecon` の直接呼び出し（Julia にラッパーはありません） | `pocon`、`sycon`、`hecon` | 元 |

## 直交分解と最小二乗問題

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `qr(A)`、`qr!(A)` | `geqrt` | Colmat |
| `Q = qr(A).Q` に対する `Q * B`、`Q' * B`、`Matrix(Q)` | `gemqrt` | Colmat |
| `qr(A, ColumnNorm())` | `geqp3` | Colmat |
| ピボット付き分解の `Q` に対する `Q * B`、`Q' * B` | `ormqr`、`unmqr` | Colmat |
| `lq(A)` と、その `Q` との積 | `gelqf`、`ormlq`・`unmlq` | Colmat |
| 正方でない `A` に対する `A \ b`、`qr(A, ColumnNorm()) \ b` | `geqp3`、`ormqr`・`unmqr`、`trtrs`。ランクの推定に `laic1`。推定したランクが列数より小さい場合は `tzrzf`、`ormrz`・`unmrz` も | Colmat。ただし `laic1` は元 |
| 正方または縦長の `A` に対する `qr(A) \ b` | `geqrt`、`gemqrt`、三角行列の求解 | Colmat |
| `LAPACK.geqrf!`、`LAPACK.orgqr!`、`LAPACK.ormqr!`、`LAPACK.gerqf!`、`LAPACK.geqlf!` | 同名のルーチン | Colmat |
| `LAPACK.gels!`、`LAPACK.gelsd!`、`LAPACK.gelsy!` | `gels`、`gelsd`、`gelsy` | Colmat |
| `LAPACK.gglse!` | `gglse` | Colmat |

## 特異値

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `svd(A)`、`svd(A; full=true)`、`svd!(A)` | `gesdd` | Colmat |
| `svdvals(A)`、`svdvals!(A)` | `gesdd`（特異値のみ） | Colmat |
| `svd(A; alg=LinearAlgebra.QRIteration())` | `gesvd` | Colmat |
| 行数・列数がともに 2 以上の行列の `opnorm(A)`・`cond(A)`、`rank(A)`、`pinv(A)`、`nullspace(A)` | `svdvals`・`svd` 経由で `gesdd` | Colmat |
| 実数要素の `svd(Bidiagonal(...))`、`svdvals(Bidiagonal(...))` | `bdsdc` † | Colmat |
| `svd(A, B)`、`svdvals(A, B)` | `ggsvd3` | 元 |
| `gesvdx` の直接呼び出し（Julia にラッパーはありません） | `gesvdx` † | Colmat |
| `gesvj`、`gejsv` の直接呼び出し | `gesvj`、`gejsv` | 元 |

## 固有値と固有ベクトル

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| 一般行列 `A` の `eigen(A)`、`eigvals(A)`、`eigvecs(A)` | `geevx` †（`sense='N'`） | Colmat |
| `eigen(A; permute=false, scale=false)` | `geevx` †（指定した平衡化） | Colmat |
| `LAPACK.geev!` | `geev` | Colmat |
| `eigen(Symmetric(A))`、`eigen(Hermitian(A))` と、それらの `eigvals`、`eigvecs` | `syevr`、`heevr` † | Colmat |
| `eigen(Hermitian(A), il:iu)`、`eigen(Hermitian(A), vl, vu)`、範囲を指定した `eigvals` | `syevr`、`heevr` † | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.DivideAndConquer())` | `syevd`、`heevd` | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.QRIteration())` | `syev`、`heev` | Colmat |
| `eigmax(Symmetric(A))`、`eigmin(Hermitian(A))` | `syevr`、`heevr` †（要素 1 つの添字の範囲を指定） | Colmat |
| 一般行列の `eigen(A, B)`、`eigvals(A, B)` | `ggev3` | Colmat |
| `eigen(Symmetric(A), Symmetric(B))`、`eigen(Hermitian(A), Hermitian(B))` | `sygvd`、`hegvd` † | Colmat |
| `eigen(SymTridiagonal(d, e))`（添字や値の範囲を指定した場合も） | `stegr` | Colmat |
| `eigvals(SymTridiagonal(d, e))` | `stev` | Colmat |
| `eigvals(SymTridiagonal(d, e), il:iu)` | `stegr` | Colmat |
| `eigvecs(SymTridiagonal(d, e), values)` | `stein` | 元 |
| `LAPACK.stebz!` | `stebz` | 元 |

ラッパーのない行列でも、実対称または複素エルミートであれば、`eigen(A)` は自己随伴の行の経路を使います。
`eigen(A, B)` は、`A` が対称またはエルミートで `B` が正定値のときにそうします。

## Schur 分解、Hessenberg 分解、行列関数

| Julia の呼び出し | ルーチン | 担当 |
|---|---|---|
| `schur(A)`、`schur!(A)` | `gees` | Colmat |
| `schur(A, B)` | `gges3` | Colmat |
| `ordschur(F, select)` | `trsen` †（`job='N'`） | Colmat |
| `ordschur(F::GeneralizedSchur, select)` | `tgsen` †（`ijob=0`） | Colmat |
| `hessenberg(A)` | `gehrd` | Colmat |
| `hessenberg(Symmetric(A))`、`hessenberg(Hermitian(A))` | `sytrd`、`hetrd` | Colmat |
| `eigvecs(UpperTriangular(A))` | `trevc` † | Colmat |
| 一般行列 `A` の `exp(A)` | `gebal`、`gesv`、行列積 | Colmat |
| 一般行列 `A` の `sqrt(A)`、`log(A)` | `gees` の後、Julia の三角行列用アルゴリズム。平方根の計算で `trsyl` を呼ぶことがあります | `gees` は Colmat、`trsyl` は元 |
| 一般行列 `A` の、非整数の実数 `p` に対する `A^p` | `gees` の後、`p` の小数部分が 0.5 なら `sqrt`、それ以外は Julia の三角行列のべき乗アルゴリズム。どちらも平方根の計算で `trsyl` を呼ぶことがあります | `gees` は Colmat、`trsyl` は元 |
| 整数 `n` に対する `A^n` | 行列積（`gemm`）の繰り返し。負の `n` では `inv` も | Colmat |
| `sylvester(A, B, C)`、`lyap(A, C)` | `gees`、`trsyl` | `gees` は Colmat、`trsyl` は元 |
| 三角関数・双曲線関数の行列関数 | `exp`、`schur`、`eigen` を組み合わせて計算 | それぞれの関数と同じ |

エルミート行列を入力とする `exp`、`sqrt`、`log` は、代わりに自己随伴の固有値分解を使います。
対角行列の入力は要素ごとに処理します。

## 対応の確認

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> function runs_in_colmat(symbol)
           provider = BLAS.lbt_find_backing_library(symbol, interface)
           provider !== nothing && realpath(provider.libname) == realpath(Colmat.backend_library())
       end;

julia> colmat = split("gemm syrk symm gemv symv trmv trmm trsv trsm trtri trtrs getrf getrs getri gesv gtsv gttrf gttrs gbtrf gbtrs potrf potrs potri pstrf pttrf pttrs ptsv geqrt gemqrt geqp3 gelqf tzrzf geqrf gerqf geqlf gels gelsd gelsy gglse gesdd gesvd gesvdx geevx geev ggev3 stegr gees gges3 trsen tgsen gehrd trevc gebal");

julia> all(runs_in_colmat(prefix * name * "_") for name in colmat, prefix in "sdcz")
true

julia> real_only = split("dot nrm2 asum ormqr ormlq ormrz syevr syevd syev sygvd sytrd sytrf sytrs sytri sytrf_rook stev bdsdc");

julia> all(runs_in_colmat(prefix * name * "_") for name in real_only, prefix in "sd")
true

julia> complex_only = split("dotc dotu herk hemm hemv unmqr unmlq unmrz heevr heevd heev hegvd hetrd hetrf hetrs hetri hetrf_rook");

julia> all(runs_in_colmat(prefix * name * "_") for name in complex_only, prefix in "cz")
true

julia> previous = split("trcon gecon gesvx gerfs pocon sycon laic1 ggsvd3 gesvj gejsv stein trsyl");

julia> any(runs_in_colmat(prefix * name * "_") for name in previous, prefix in "sdcz")
false

julia> any(runs_in_colmat(symbol) for symbol in ("csytrf_", "zsytrf_", "csytrs_", "zsytrs_", "dstebz_", "checon_"))
false
```
