# 線型代数ユーザー向けガイド

このガイドは、`LinearAlgebra` を使っていて、Colmat によって自分の計算の何が変わるのかを
知りたい人のためのものです。Rust の知識や、Julia が BLAS とどうリンクしているかの知識は前提にしません。

## 要点

- これまでどおり `A * B`、`A \ b`、`lu(A)`、`qr(A)`、`svd(A)`、`eigen(A)` などを書きます。
  Colmat は行列型も計算用の関数も追加しません。
- `Float32`、`Float64`、`ComplexF32`、`ComplexF64` の密な配列に対して、`LinearAlgebra` は
  BLAS・LAPACK のルーチンを呼びます。`using Colmat` の後は、Colmat が提供するルーチンは
  Colmat の Rust ライブラリで実行されます。それ以外のルーチンは、それまで担当していたライブラリ
  （標準の Julia では OpenBLAS）が引き続き実行します。
- 数学的には同じ分解や解が得られます。ただし、他のバックエンドの結果とビット単位で一致するわけでは
  ありません。[数値的に異なりうる点](#数値的に異なりうる点)を参照してください。
- 切り替えは Julia プロセス全体に及びます。`LinearAlgebra` を通じて BLAS・LAPACK を呼ぶ
  他のパッケージにも影響します。

## BLAS・LAPACK に到達する計算

Colmat が関与するのは、`LinearAlgebra` がその計算に BLAS・LAPACK のルーチンを使うと決めたときだけです。
それを決めるのは配列の型と要素型で、Colmat ではありません。

| データ | 実行されるもの |
|---|---|
| 上記 4 つの要素型の `Matrix`・`Vector` と、`view(A, :, 1:2:n)` のようなストライド付きビュー | BLAS・LAPACK のルーチン。Colmat が提供するルーチンは Colmat |
| それらの配列を包む `Symmetric`、`Hermitian`、`UpperTriangular`、`Adjoint`、`Transpose` などのラッパー | ラッパーに応じて `LinearAlgebra` が選ぶ、構造を利用した BLAS・LAPACK のルーチン |
| その他の要素型（`BigFloat`、双対数など） | Julia の汎用実装。Colmat も OpenBLAS も呼ばれません |
| 整数や有理数の行列 | 関数によります。積は汎用のコードを使います。`svd` と `eigen` は、先に浮動小数点数へ変換してから BLAS・LAPACK に到達します。`\` は、整数では同じように変換します。正方の有理数の連立一次方程式は、有理数のまま厳密に解きます |
| `SparseMatrixCSC` と疎行列の分解 | Julia が選ぶ疎行列用のライブラリ。Colmat を読み込んでも、その選択は変わりません |
| 2×2・3×3 の行列積、ごく短いベクトルのノルム | `LinearAlgebra` が小さな場合のために持っている Julia のコード |

精度の異なる引数や、実数と複素数が混在する引数は、Colmat がない場合とまったく同じように、
BLAS を呼ぶ前に `LinearAlgebra` が型をそろえるか、汎用実装で処理します。

## 計算の種類ごとのルーチン

以下の表は、Julia 1.13 が既定のメソッドで選ぶルーチン群と、標準の Julia で `using Colmat` を
実行した後にそれを実行するライブラリを示します。実対称のルーチンは `sy…`、複素エルミートのルーチンは
`he…` という名前です。直交行列用の `or…` とユニタリ行列用の `un…` も同じように対応します。

「Colmat」は、呼び出しが Colmat のライブラリに入ることを意味します。その一部は、特定のオプションを
Colmat の内部から元のライブラリに渡します。該当する場合は各表の右端の列と
[バックエンドとフォールバック](backend.md)で説明します。
「元のバックエンド」は、Colmat がそのルーチンを登録していないことを意味します。

### 積とベクトル演算

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| `A * B`、`mul!(C, A, B)`、`mul!(C, A, B, α, β)` | `gemm` | Colmat |
| `A * A'`、`A' * A` | `syrk`・`herk` | Colmat |
| `Symmetric(A) * B`、`Hermitian(A) * B` | `symm`・`hemm` | Colmat |
| `A * x`、`mul!(y, A, x)` | `gemv` | Colmat |
| `Symmetric(A) * x`、`Hermitian(A) * x` | `symv`・`hemv` | Colmat |
| `UpperTriangular(A) * B`、`LowerTriangular(A) * x` | `trmm`、`trmv` | Colmat |
| `dot(x, y)` | `dot`・`dotc` | Colmat |
| 要素数 32 以上の `norm(x)` | `nrm2` | Colmat |
| `BLAS.axpy!`、`BLAS.scal!`、`BLAS.blascopy!` | `axpy`、`scal`、`copy` | Colmat |

実数の `Hermitian` ラッパーは対称用のルーチンを使います。構造を利用するルーチンは、BLAS と互換性のある
メモリレイアウトを必要とします。それ以外のレイアウトと、2×2・3×3 の積では、`LinearAlgebra` が
自前のコードを使います。

### 連立一次方程式

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| 正方の一般行列に対する `A \ b`、`lu(A)`、`lu(A) \ b` | `getrf`、`getrs` | Colmat |
| 一般行列の `inv(A)` | `getrf`、`getri` | Colmat |
| 一般行列の `det(A)`、`logdet(A)` | `getrf` | Colmat |
| `cholesky(A)`、`cholesky(A) \ b`、`inv(cholesky(A))` | `potrf`、`potrs`、`potri` | Colmat |
| `cholesky(A, RowMaximum())` | `pstrf` | Colmat |
| 実数の `A` に対する `bunchkaufman(Symmetric(A))`、`bunchkaufman(Hermitian(A))`、これらのラッパーに対する `\` | `sytrf`・`hetrf`、`sytrs`・`hetrs` | Colmat |
| 複素対称の `A` に対する `bunchkaufman(Symmetric(A))` | `csytrf`、`zsytrf` | 元のバックエンド |
| `UpperTriangular(A) \ b`、`LowerTriangular(A) \ B`、`inv(UpperTriangular(A))` | `trtrs` | Colmat |
| `B / UpperTriangular(A)` | `trsm` | Colmat |
| `cond(UpperTriangular(A), 1)` | `trcon` | 元のバックエンド |

`A \ b` は、正方の `A` が三角行列または対角行列かどうかを最初に調べ、そうであれば LU 分解ではなく
三角行列または対角行列の求解を使います。

### 最小二乗問題と直交分解

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| `qr(A)` | `geqrt`。`Q` の適用は `gemqrt` | Colmat |
| `qr(A, ColumnNorm())` | `geqp3`。`Q` の適用は `ormqr`・`unmqr` | Colmat |
| `lq(A)` | `gelqf`。`Q` の適用は `ormlq`・`unmlq` | Colmat |
| 正方でない行列に対する `A \ b` | 上記のピボット付き QR の後、`laic1` でランクを推定。推定したランクが列数より小さい場合は `tzrzf` と `ormrz`・`unmrz` も使用 | Colmat。ただし `laic1` は元のバックエンド |
| `pinv(A)`、`nullspace(A)`、`rank(A)` | SVD（下記） | Colmat |
| `LAPACK.gels!`、`LAPACK.gelsd!`、`LAPACK.gelsy!` | `gels`、`gelsd`、`gelsy` | Colmat |

### 特異値分解

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| `svd(A)`、`svd(A; full=true)`、`svdvals(A)` | `gesdd` | Colmat |
| `svd(A; alg=LinearAlgebra.QRIteration())` | `gesvd` | Colmat |
| 行数・列数がともに 2 以上の行列の `opnorm(A)`、`cond(A)`（2 ノルム） | `svdvals` 経由で `gesdd` | Colmat |
| 実数要素の `svd(Bidiagonal(...))` | `bdsdc` | Colmat |
| `svd(A, B)`（一般化 SVD） | `ggsvd3` | 元のバックエンド |

Colmat の `gesdd` と `gesvd` のエントリーポイントは、どちらも同じネイティブの SVD を使います。
`QRIteration()` を選ぶと Julia が呼ぶ LAPACK のエントリーポイントは変わりますが、
Colmat が実行するアルゴリズムは変わりません。

### 固有値問題

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| 一般行列の `eigen(A)`、`eigvals(A)`、`eigvecs(A)` | 条件数推定なし（`sense = 'N'`）の `geevx` | Colmat |
| `eigen(Symmetric(A))`、`eigen(Hermitian(A))`、これらの `eigvals` | `syevr`・`heevr` | Colmat |
| `eigen(Hermitian(A), 2:5)`、`eigen(Hermitian(A), -1.0, 1.0)` | 添字または値の範囲を指定した `syevr`・`heevr` | Colmat |
| `eigen(Hermitian(A); alg=LinearAlgebra.DivideAndConquer())` | `syevd`・`heevd` | Colmat |
| 一般行列の `eigen(A, B)`、`eigvals(A, B)` | `ggev3` | Colmat |
| `eigen(Symmetric(A), Symmetric(B))`、`eigen(Hermitian(A), Hermitian(B))` | `sygvd`・`hegvd` | Colmat |
| `eigen(SymTridiagonal(d, e))` | `stegr` | Colmat |
| `eigvals(SymTridiagonal(d, e))` | `stev` | Colmat |
| `eigvecs(SymTridiagonal(d, e), values)` | `stein` | 元のバックエンド |

`eigen(A)` は、ラッパーのない行列が対称またはエルミートかどうかを最初に調べ、そうであれば
自己随伴用の経路を使います。`eigen(A, B)` も、`A` が対称またはエルミートで `B` が正定値のときは
同様です。

自己随伴のドライバーでは、Colmat は 1 つのネイティブのソルバーで固有値分解全体を計算し、
添字や値の範囲が指定されていれば、その後で必要な部分を選びます。そのため、範囲を指定しても、
範囲専用のアルゴリズムのように計算量が減るわけではありません。

### Schur 形と Hessenberg 形

| Julia の呼び出し | ルーチン | 実行するライブラリ |
|---|---|---|
| `schur(A)` | `gees` | Colmat |
| `schur(A, B)` | `gges3` | Colmat |
| `ordschur(F, select)` | `trsen`。一般化 Schur 形では `tgsen`。どちらも条件数推定なし | Colmat |
| `hessenberg(A)` | `gehrd` | Colmat |
| `hessenberg(Hermitian(A))` | `sytrd`・`hetrd` | Colmat |

### 行列関数

| Julia の呼び出し | 関係するルーチン | 実行するライブラリ |
|---|---|---|
| 一般行列の `exp(A)` | `gebal`、`gemm`、`gesv` | Colmat |
| 一般行列の `sqrt(A)`、`log(A)` | `gees`（Schur 形）の後は Julia の三角行列用アルゴリズム。平方根の計算で `trsyl` を呼ぶことがあります | Schur 形は Colmat。`trsyl` は元のバックエンド |
| 一般行列の、非整数の実数 `p` に対する `A^p` | `gees` の後、Julia の三角行列のべき乗アルゴリズム。三角行列の平方根を使うので、`trsyl` を呼ぶことがあります | Schur 形は Colmat。`trsyl` は元のバックエンド |
| `sylvester(A, B, C)`、`lyap(A, C)` | `gees`、`trsyl` | Schur 形は Colmat。`trsyl` は元のバックエンド |

エルミート行列を入力とする `exp`、`sqrt`、`log` は、代わりに自己随伴の固有値分解を使います。
対角行列の入力は要素ごとに処理します。

このように、1 回の関数呼び出しの中で両方のライブラリが使われることがあります。
これは通常の動作で、エラーではありません。

## 元のバックエンドに残るルーチン

Colmat はすべての LAPACK ルーチンを登録するわけではありません。`LinearAlgebra` の利用者が
到達しうる例を以下に示します。シンボルごとの完全な状況は
[ルーチン対応表](../reference/evidence.md)にあります。

| 分野 | ルーチン |
|---|---|
| 分解結果からの条件数推定 | `gecon`、`pocon`、`sycon`、`hecon`、`trcon` |
| 反復改良とエキスパートソルバー | `gerfs`、`porfs`、`gesvx`、`posvx`、`sysvx` |
| 複素対称不定値行列の分解 | `csytrf`、`zsytrf` と、対応する求解・逆行列のルーチン |
| Bunch–Kaufman 分解の変種 | `sytrf_rk`、`sytrf_aa`、`hetrf_aa` |
| Sylvester 方程式 | `trsyl` |
| Jacobi 法の SVD と一般化 SVD | `gesvj`、`gejsv`、`ggsvd3` |
| 三重対角行列の二分法と逆反復法 | `stebz`、`stein` |
| 修正 Givens 回転 | `rotm`、`rotmg` |
| 機械定数と環境の問い合わせ | `lamch`、`ilaenv` |

これらの呼び出しは、Colmat がない場合とまったく同じように動作します。

## 自分でルーチンを確認する

自分のセッションでどのライブラリがルーチンを担当しているかは、LBT に問い合わせて調べます。
シンボルは、小文字のルーチン名に型の接頭辞（`s`、`d`、`c`、`z`）を付け、末尾にアンダースコアを付けたものです。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> function runs_in_colmat(symbol)
           provider = BLAS.lbt_find_backing_library(symbol, interface)
           provider !== nothing && realpath(provider.libname) == realpath(Colmat.backend_library())
       end;

julia> runs_in_colmat("dgesdd_"), runs_in_colmat("zheevr_")
(true, true)

julia> runs_in_colmat("dtrsyl_"), runs_in_colmat("zsytrf_")
(false, false)
```

`true` は、呼び出しが Colmat に入ることを意味します。その後 Colmat が特定のオプションを委譲するか
どうかは、この結果からは分かりません。[バックエンドとフォールバック](backend.md)を参照してください。

## 数値的に異なりうる点

Colmat は、同じ数学的な演算を、異なるアルゴリズムと異なる浮動小数点演算の順序で実装しています。
結果を比較するときは、2 つの BLAS・LAPACK ライブラリを比べる場合と同様に、許容誤差を使ってください。

- **丸め誤差。** 積、解、分解の因子は、他のバックエンドと丸め誤差の範囲で一致しますが、
  ビット単位では一致しません。
- **一意でない因子。** 固有ベクトルと特異ベクトルは、符号または複素位相の自由度を除いてしか
  定まりません。固有値や特異値が重複または密集している場合は、その部分空間の基底の取り方にも
  自由度があります。Colmat の選び方は OpenBLAS と異なることがあります。
  `A * V ≈ V * Diagonal(λ)` や `U * Diagonal(S) * Vt ≈ A` のような不変な量で比較してください。
- **ピボット選択。** ピボットの候補が等しいかほぼ等しいとき、LU 分解、ピボット付き QR 分解、
  Bunch–Kaufman 分解が選ぶ行や列が異なることがあります。因子は変わりますが、分解としては
  どちらも正しいものです。
- **アルゴリズムの選択。** 参照実装では別々のアルゴリズムである複数の LAPACK ドライバーが、
  Colmat では 1 つのネイティブの分解を共有します（`gesdd` と `gesvd`、`syev`・`syevd`・`syevr`）。
  参照実装の各アルゴリズムが個別に持つ精度や速度の特性を前提にしないでください。
- **エラーの通知。** 失敗は通常の LAPACK の `info` の値で通知します。そのため `LinearAlgebra` は
  `SingularException`、`PosDefException`、`LAPACKException` など、同じ型の例外を送出します。

## 性能について

- Colmat のスレッド数は `BLAS.set_num_threads` に従います。[スレッド設定](threading.md)を
  参照してください。小さな問題は、設計上、逐次で実行します。
- すべてのルーチンが元のバックエンドより速いわけではなく、すべてのルーチンが一時領域を確保せずに
  動くわけでもありません。計算経路は[BLAS・LAPACK の対応範囲](../reference/coverage.md)に示します。
- バックエンドを比較するときは、要素型、サイズ、スレッド数をそろえ、バックエンドごとに新しい
  Julia プロセスを起動し、上記の方法でルーチンの担当ライブラリを確認してください。

## 低水準のインターフェース

`BLAS.gemm!` や `LAPACK.getrf!` など、`LinearAlgebra.BLAS` と `LinearAlgebra.LAPACK` のラッパーは
同じシンボルを呼ぶので、同じように転送されます。`ccall` で `libblastrampoline` を直接呼ぶコードも、
Colmat が登録しているシンボルについては Colmat に到達します。CBLAS（`cblas_dgemm`）や
LAPACKE（`LAPACKE_dgetrf`）のインターフェース、LP64 のシンボルも同様です。
ただし、標準の Julia が読み込むのは ILP64 の OpenBLAS だけなので、Colmat が提供しないルーチンを
LP64 から呼ぶには、別途 LP64 のバックエンドが必要です。

Julia の呼び出しとシンボルの完全な対応は
[LinearAlgebra API 対応表](../reference/julia-api.md)にあります。
