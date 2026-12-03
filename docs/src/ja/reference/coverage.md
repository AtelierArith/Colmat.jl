# BLAS・LAPACK の対応範囲

このページは、Colmat が提供するルーチン群と、その計算方法をまとめます。これは要約です。
シンボルごとの正確な状況は、自動生成される[ルーチン対応表](evidence.md)にあります。
Julia の呼び出しとルーチンの対応は、[LinearAlgebra API 対応表](julia-api.md)にあります。

## 要素型と整数インターフェース

| Julia の要素型 | BLAS の接頭辞 |
|---|---|
| `Float32` | `s` |
| `Float64` | `d` |
| `ComplexF32` | `c` |
| `ComplexF64` | `z` |

1 つの共有ライブラリが、LP64（32 ビット整数）と ILP64（64 ビット整数）の両方を提供します。
倍精度の GEMM の場合、LP64 の Fortran シンボルは `dgemm_`、ILP64 のシンボルは `dgemm_64_` です。
どちらのインターフェースを使うかは、呼び出し元が使うシンボルで決まります。`LinearAlgebra` は
`LinearAlgebra.BlasInt` に合うほうを使います。整数引数の幅は、要素の精度とは無関係です。

## 登録するシンボルの数

Colmat は、Fortran BLAS・LAPACK、CBLAS、LAPACKE を合わせて、整数インターフェースごとに 3,116 個の
LBT シンボルを登録します。Julia 1.13 の LBT が公開するシンボルは 5,146 個なので、
残りは以前の転送先のままです。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> cfg = BLAS.get_config();

julia> libs = filter(l -> realpath(l.libname) == realpath(Colmat.backend_library()), cfg.loaded_libs);

julia> Set(l.interface for l in libs) == Set([:lp64, :ilp64])
true

julia> all(length(BLAS.lbt_forwarded_funcs(cfg, l)) == 3116 for l in libs)
true

julia> length(cfg.exported_symbols)
5146
```

シンボルそのものを一覧するには、次のようにします。

```julia
cfg = BLAS.get_config()
lib = first(l for l in cfg.loaded_libs if realpath(l.libname) == realpath(Colmat.backend_library()))
BLAS.lbt_forwarded_funcs(cfg, lib)
```

## Fortran BLAS

「4 つの型すべて」は、上の表の 4 つの型を指します。

| レベル | ルーチン群 | 型 |
|---|---|---|
| 1 | `copy`、`swap`、`scal`、`axpy`、`axpby`、`iamax`、`rot`、`rotg` | 4 つの型すべて |
| 1 | `dot` | 2 つの実数型 |
| 1 | `dotu`、`dotc` | 2 つの複素数型 |
| 1 | `nrm2`、`asum` | 4 つの型すべて。対応する実数型を返します |
| 1 | `csscal`、`zdscal`、`csrot`、`zdrot` | 複素数の配列と実数の係数 |
| 1 | `amax`、`amin`、`max`、`min`、`sum` | 2 つの実数型 |
| 1 | `iamin` | 4 つの型すべて。複素数は `abs1` で比較し、添字は 1 始まりです |
| 2 | `gemv`、`symv`、`syr`、`syr2`、`trmv`、`trsv` | 4 つの型すべて |
| 2 | `ger` | 2 つの実数型 |
| 2 | `geru`、`gerc`、`hemv`、`her`、`her2` | 2 つの複素数型 |
| 2 | 帯・パック格納: `gbmv`、`sbmv`、`spmv`、`tbmv`、`tbsv`、`tpmv`、`tpsv`、`spr`、`spr2` | 4 つの型すべて |
| 2 | 帯・パック格納のエルミート: `hbmv`、`hpmv`、`hpr`、`hpr2` | 2 つの複素数型 |
| 3 | `gemm`、`gemmt`、`gemmtr`、`symm`、`syrk`、`syr2k`、`trmm`、`trsm` | 4 つの型すべて |
| 3 | `gemm3m`、`hemm`、`herk`、`her2k` | 2 つの複素数型 |

`iamax` のシンボルは `isamax_`、`idamax_`、`icamax_`、`izamax_` です。複素数のノルムと絶対値の和は
`scnrm2_`、`dznrm2_`、`scasum_`、`dzasum_` です。

登録していないものには、修正 Givens 回転の `rotm`・`rotmg` や、混合精度の内積 `dsdot`・`sdsdot` などが
あります。

## CBLAS

Colmat は、整数インターフェースごとに 178 個の CBLAS エントリーポイントを登録します。
アダプターは、行優先・列優先のレイアウト、`Cint` の列挙値の引数、ポインターで渡される複素数の係数、
0 始まりの `size_t` の添字の結果を変換し、Fortran のエントリーと同じ計算を使います。
LBT が公開する CBLAS の拡張を、すべて提供しているわけではありません。

CBLAS の `gemm3m` は、3 回の実数 GEMM を組み合わせて計算し、一時領域を確保します。
途中の和がオーバーフローしたり、精度を失ったりすることがあります。最適化した 3M カーネルではなく、
高速化も主張しません。Fortran の `gemm3m` のエントリーは、通常の複素 GEMM を実行します。

## LAPACK

両方の整数インターフェースについて提供する LAPACK ルーチンには、次のルーチン群が含まれます。
特に断らない限り、それぞれ 4 つの型すべてについて存在します。実数の `sy`・`or` と複素数の `he`・`un` の
名前は、1 つのルーチン群として数えています。

| 分野 | ルーチン群 |
|---|---|
| LU 分解 | `getrf`、`getrf2`、`getf2`、`getrs`、`getri`、`gesv`、`getc2`、`gesc2` |
| Cholesky 分解 | `potrf`、`potrf2`、`potf2`、`potrs`、`potri`、`posv`、`pstrf`、`pstf2`、`lauum` |
| 対称不定値 | `sytrf`、`sytrs`、`sytri`、`sysv`（実数）、`hetrf`、`hetrs`、`hetri`、`hesv`、および `_rook` の変種 |
| QR・LQ・RQ・QL 分解 | `geqrf`、`geqr2`、`geqrt`、`geqrt2`、`geqrt3`、`gemqrt`、`geqp3`、`gelqf`、`gerqf`、`geqlf`、`orgqr`・`ungqr`、`ormqr`・`unmqr`、`orglq`・`unglq`、`ormlq`・`unmlq`、`tzrzf`、`ormrz`・`unmrz`、`geqr`、`gemqr`、`gelq` |
| 最小二乗問題 | `gels`、`gelsy`、`gelss`、`gelsd`、`getsls`、`gglse`、`ggglm`、`ggqrf`、`ggrqf` |
| SVD | `gesdd`、`gesvd`、`gesvdx`、`gesvdq`、`gebrd`、`orgbr`・`ungbr`、`bdsqr`、`bdsdc`（実数） |
| 一般の固有値問題 | `geev`、`geevx`、`gebal`、`gebak`、`gehrd`、`orghr`・`unghr`、`ormhr`・`unmhr`、`hseqr`、`lahqr`、`trevc`、`trevc3` |
| Schur 形 | `gees`、`geesx`、`trexc`、`trsen` |
| 自己随伴の固有値問題 | `syev`・`heev`、`syevd`・`heevd`、`syevr`・`heevr`、`syevx`・`heevx`、`sytrd`・`hetrd`、`orgtr`・`ungtr`、`ormtr`・`unmtr` |
| 三重対角の固有値問題 | `steqr`、`sterf`、`stedc`、`stemr`、`stegr`、`stev`、`stevd`、`stevr`、`stevx`、`pteqr` |
| 一般化固有値問題 | `ggev`、`ggev3`、`gegv`、`ggevx`、`gges`、`gges3`、`ggesx`、`gghrd`、`gghd3`、`hgeqz`、`tgevc`、`tgexc`、`tgsen`、`sygv`・`hegv`、`sygvd`・`hegvd`、`sygvx`・`hegvx` |
| 帯・パック格納・三重対角の連立一次方程式 | `gbtrf`、`gbtrs`、`gbsv`、`pbtrf`、`pbtrs`、`pptrf`、`ppsv`、`sptrf`（実数）、`hptrf`、`gtsv`、`gttrf`、`gttrs`、`ptsv`、`pttrf`、`pttrs`、`tbtrs`、`tptrs`、`tptri` |
| 三角行列 | `trtri`、`trtrs` |
| 補助ルーチン | `lacpy`、`laset`、`laswp`、`lascl`、`lange`、`lansy`、`lanhe`、`lantr`、`lapmt`、`lapmr`、`larf`、`larfb`、`larfg`、`larft`、`larfx`、`lartg`、`lasr`、`geequ`、`poequ`、`gbequ`、`pbequ`、`trttf`、`tfttr` |

これらのうちいくつかは、特定のオプションを元のバックエンドに委譲します。一覧は
[バックエンドとフォールバック](../manual/backend.md#Colmat-の内部から委譲するオプション)の表にあります。

登録して**いない** LAPACK ルーチンの例を挙げます。条件数の推定（`gecon`、`pocon`、`sycon`、`trcon` など）、
反復改良とエキスパート向けのソルバー（`gerfs`、`gesvx`、`posvx` など）、複素対称不定値の分解
（`csytrf`、`zsytrf` など）、Bunch–Kaufman 分解の `_rk`・`_aa` の変種、`trsyl`、`gesvj`、`gejsv`、
`ggsvd3`、`stebz`、`stein`、`hsein`、`trsna`、`tgsna`、`tgsyl`、`ggbal`、`ggbak`、および
`lamch`・`ilaenv` などの環境問い合わせルーチンです。

## LAPACKE

LAPACKE のエントリーは、ルーチン対応表に記録されたルーチン群について存在します。それぞれ、
高水準の関数と `_work` の変種があります。行列のレイアウトと `lapack_int` の引数を変換し、
上記の Fortran のエントリーを呼びます。あるルーチン群を Fortran の形式で提供していても、
LAPACKE の形式で提供しているとは限りません。逆も同様です。

## 計算経路と一時領域

| 演算 | 現在の経路 |
|---|---|
| GEMM | Julia のバッファーを借用し、colmat の行列積を実行します |
| GEMV | colmat の行列積を実行し、結果を一時ベクトルから出力へコピーします |
| SYMM・HEMM・TRMM | 構造を持つ入力を一時領域に展開し、行列積を実行します |
| SYRK・SYR2K・HERK・HER2K | 一時行列で積を計算し、指定された三角部分を書き戻します |
| ベクトル演算、SYMV・HEMV、GER・SYR・HER | Rust の互換レイヤーのループで計算します |
| TRSV・TRSM | Rust の互換レイヤーで三角行列の求解を行います。右側の TRSM は係数行列を一時的に展開します |
| GETRF・POTRF | Julia のバッファーを借用し、その場で分解します |
| GETRS・GETRI・POTRS・POTRI | 分解の因子を借用し、求解または逆行列の結果だけを書き戻します |
| GESDD・GESVD | 入力を借用して読み、特異値と特異ベクトルを出力に書き込みます |
| GEEV・GEEVX・SYEV・HEEV の系統 | 入力を借用して固有値分解を計算します。平衡化と Schur 形の構成も、呼び出し元のバッファーで行います |
| GGEV・GGHRD の系統 | 入力を借用し、Schur 形と Hessenberg 形を呼び出し元のバッファーに書き戻します |
| HSEQR・GEES・HGEQZ・GGES の系統 | 入力の Hessenberg 行列または三角行列を借用し、スケーリングとブロック変換をその場で行います。Q・Z は出力領域に書き込みます |
| TREXC・LAEXC・TRSEN・GEESX | Schur ブロックの移動と既存の GEES を使い、ブロックの添字、選択の順序、Q の更新、拒否された場合の途中の状態を変換します。条件数と分離度の推定には、保存済みの ILP64 の LAPACK を使います |
| TREVC・TREVC3 | Schur 固有ベクトルの補助処理、反転した転置・随伴形から求める左固有ベクトル、列の選択、逆変換を組み合わせます。ネイティブの計算が拒否した場合は、保存済みの LAPACK を使います |
| TGEXC・TGEX2・TGSEN・GGESX | 保存した因子から QZ の並べ替えと固有値の取り出しを行います。条件数と分離度の推定には、保存済みの ILP64 の LAPACK を使います。内部の行列と整数変換用の領域を確保します |
| 帯・パック格納の三重対角化と、Q の生成・適用 | ネイティブの三重対角化と、パック格納の鏡映変換の適用を組み合わせます |
| 帯・パック格納の一般化自己随伴ドライバー | 帯・パック格納を自前の行列に展開し、Cholesky 分解、合同変換、完全な固有値分解、範囲の選択を組み合わせます |
| GELS・GELSS・GELSD の系統 | 係数行列を借用して SVD または QR に渡します。右辺だけを、スケーリング用の作業領域に展開します |
| PSTRF・PSTF2 | 呼び出し元の三角部分を借用します。残差行列の更新用に、別の作業領域を確保します |

すべてのルーチンがメモリ確保なしで動くことや、元のバックエンドより速いことは保証しません。
性能を比較するときは、転送先、要素型、行列のサイズ、スレッド数を揃えて計測してください。

## アルゴリズムに関する注意

- **分解の共有。** `gesdd` と `gesvd` は、1 つのネイティブの SVD を使います。`syev`、`syevd`、
  `syevr`、`syevx`（と対応する `he` 版）は、1 つのネイティブの自己随伴固有値ソルバーを使います。
  範囲指定のドライバーは、完全な分解から選び出します。Netlib の個々のアルゴリズムを再現してはいません。
- **QR の規約。** 鏡映変換と `TAU`・`T` の因子は、`R` の対角成分の符号と位相の規約を含めて、
  LAPACK の規約に変換します。`geqrt3` は共通の経路を使い、Netlib の再帰アルゴリズムは使いません。
- **rook ピボット選択。** 実対称と複素エルミートの `_rook` ルーチンは、ネイティブの rook ピボット選択を使い、
  LAPACK のコンパクトな `IPIV` に変換します。他のライブラリと同じピボットを選ぶとは限りません。
- **作業領域。** 標準が定める最小の `WORK` のサイズを受け付けます。作業領域の問い合わせには、
  ルーチンがそれを定義している場合に応答します。アダプターは、内部で追加のメモリを確保することがあります。

## ネイティブ境界での引数の検証

BLAS の ABI は、呼び出し元が有効なポインター、形状、leading dimension、増分、出力領域を渡すことを
前提とした取り決めです。Julia のラッパーが行う検査に加えて、互換レイヤーは、Level 2 と Level 3 の
呼び出しで、オプション、次元、leading dimension、ゼロの増分を検証します。Level 1 の規約は
ルーチンによって異なります。

検証で問題が見つかると、BLAS の呼び出しは計算せずに戻り、引数の位置を記録します。この値は
`colmat_blas_last_error()` で取得できます。[ネイティブ制御インターフェース](native-abi.md#診断)を
参照してください。LAPACK の呼び出しは `INFO` で通知します。
