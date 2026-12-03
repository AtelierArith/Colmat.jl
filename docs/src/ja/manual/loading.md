# Colmat を読み込むと何が起きるか

`using Colmat` は見た目こそ普通のパッケージ読み込みですが、Julia プロセス全体の密行列の
線型代数の計算方法を変えます。このページでは、その変化を利用者の視点で説明します。
ソースコード上の正確な手順は、開発者向けの[Colmat を LBT に登録する仕組み](../developer/loading.md)で
説明します。

## 背景の要約

用語の詳しい説明は[背景知識: BLAS・LAPACK・ABI・LBT](concepts.md)にあります。ABI とは何か、
Julia になぜ LBT が必要なのかもそこで扱います。要点は次のとおりです。

Julia の `LinearAlgebra` は、浮動小数点数の密行列の積や分解を自分では実装していません。
2 つの標準的なライブラリを呼び出します。

- **BLAS**（Basic Linear Algebra Subprograms）: 積、三角行列の求解、ベクトル演算
- **LAPACK**（Linear Algebra PACKage）: 行列分解、連立一次方程式、最小二乗問題、固有値、特異値

これらの標準には複数の実装があり、Julia には OpenBLAS が同梱されています。
実装を実行時に入れ替えられるように、Julia は
[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)（LBT）を経由して
BLAS・LAPACK を呼びます。LBT はルーチンごとに 1 項目の表を持ち、呼び出しを、
そのルーチンに登録されたライブラリへ転送します。

```text
A * B   →   LinearAlgebra   →   LBT の表の項目「dgemm」   →   登録されたライブラリ
```

ライブラリは、すべてのルーチンを提供する必要はありません。置き換えなかった項目には、
元の転送先が残ります。Colmat はこの性質を利用します。

## `using Colmat` が行うこと

プロセス内で最初の `using Colmat` は、次の 4 つの手順を実行します。

1. **Colmat の共有ライブラリを開く。** `Pkg.build("Colmat")` でビルドしたもので、
   場所は `Colmat.backend_library()` で分かります。読み込み時にコンパイルやダウンロードは行いません。
   ライブラリが Julia パッケージのバージョンと合っていることも確認します。
2. **一部の LAPACK ルーチンについて、現在の担当ライブラリを記録する。** Colmat は
   いくつかの LAPACK ルーチンを、よく使われるオプションに限って実装しており、残りのオプションは
   それまで登録されていたライブラリに渡します。そのために、切り替え前の転送先を記録します。
3. **Colmat のルーチンを LBT に登録する。** Colmat が提供するすべてのルーチンが、
   両方の整数インターフェース（後述）について Colmat を指すようになります。他の項目には触れません。
4. **BLAS のスレッド設定を引き継ぐ。** Colmat は `BLAS.get_num_threads()` の値を採用し、
   自分のスレッド設定関数を LBT に登録します。以後は `BLAS.set_num_threads` が Colmat も制御します。

同じプロセスで Colmat をもう一度読み込んでも（たとえば別のパッケージ経由で）、追加の処理は行われません。
Julia はモジュールを一度しか初期化しないためです。

## 読み込みの前後

標準の 64 ビット版 Julia のセッションでは、Colmat を読み込む前の BLAS の設定には OpenBLAS の項目が
1 つあり、読み込み後は 3 つになります。

```julia-repl
julia> using LinearAlgebra

julia> BLAS.get_config()
LinearAlgebra.BLAS.LBTConfig
Libraries:
└ [ILP64] libopenblas64_.so

julia> using Colmat

julia> BLAS.get_config()
LinearAlgebra.BLAS.LBTConfig
Libraries:
├ [ILP64] libopenblas64_.so
├ [ILP64] libcolmat_blas.so
└ [ LP64] libcolmat_blas.so
```

ファイル名はプラットフォームによって異なります。OpenBLAS が一覧に残るのは、Colmat が提供しない
ルーチンを引き続き担当するからです。一覧の順序は、個々のルーチンをどのライブラリが実行するかを
表していません。それを知るには、ルーチンを指定して問い合わせます。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> provider = BLAS.lbt_find_backing_library("dgemm_", interface);

julia> realpath(provider.libname) == realpath(Colmat.backend_library())
true
```

`dgemm_` は倍精度の行列積のシンボルです。同じセッションで、Colmat が提供しない Jacobi 法の
SVD ドライバー `dgejsv_` は、OpenBLAS を指したままです。

## 2 つの整数インターフェース

BLAS・LAPACK のルーチンは、次元やピボットの添字などの整数引数を取ります。
ライブラリには、この整数の幅が異なる 2 つの変種があります。

- **LP64** は 32 ビット整数を使います。
- **ILP64** は 64 ビット整数を使います。

これは行列要素の精度とは無関係です。64 ビット版の Julia は ILP64 を呼びます
（`LinearAlgebra.BlasInt == Int64`）。LBT は変種ごとに別の表を持ち、Colmat は同じルーチン群を
両方に登録します。LP64 の登録は、プロセス内で LBT 経由の LP64 BLAS を呼ぶバイナリライブラリのためのものです。

標準の Julia が読み込むのは ILP64 の OpenBLAS だけです。そのため、Colmat が提供しないルーチンを
LP64 から呼ぶには、自分で LP64 のライブラリを読み込む必要があります。

## セッションで変わること

- **4 つの BLAS 要素型の密行列の線型代数は、Colmat がルーチンを提供する限り Colmat で実行されます。**
  [線型代数ユーザー向けガイド](linear-algebra.md)に計算の種類ごとの一覧があります。
- **プロセス内のすべてのパッケージに影響します。** 内部で `mul!` や `svd` を呼ぶパッケージも
  Colmat を使います。設定の範囲をモジュール、タスク、配列に限定することはできません。
- **OpenBLAS は読み込まれたままで、引き続き使われます。** Colmat の対応範囲外のルーチンとオプションを
  担当します。
- **スレッドの制御は `BLAS.set_num_threads` のままです。** [スレッド設定](threading.md)を参照してください。
- **Julia がどのメソッドを選ぶかは変わりません。** `BigFloat` の配列など、BLAS・LAPACK を呼ばない計算は
  これまでどおり動きます。疎行列ソルバーの選択も変わりません。

## 読み込み時の前提条件

手順 2 のために、Colmat は読み込み時に、ILP64 の LAPACK を提供するライブラリが既に存在することを
要求します。標準の 64 ビット版 Julia では OpenBLAS がこれに当たり、何もする必要はありません。
Colmat を読み込む前に既定のライブラリを置き換えたり外したりしていて、必要なルーチンの担当が
いない場合、`using Colmat` は次のようなエラーで停止します。

```text
Colmat GEEVX requires an existing ILP64 expert backend; configure one before loading Colmat.
```

この場合、LBT の表は変更されません。[トラブルシューティング](../troubleshooting.md)を参照してください。

## 他の BLAS バックエンドとの読み込み順

MKL.jl、AOCL.jl、AppleAccelerate.jl などのパッケージも、読み込み時に自分自身を LBT に登録します。
[他のバックエンドパッケージ](concepts.md#他のバックエンドパッケージ)を参照してください。
両方が提供するルーチンは、最後に登録したバックエンドが担当します。

- 別のバックエンドを Colmat の**後**に読み込んだ場合は、`Colmat.load_backend()` を呼ぶと
  Colmat を選び直せます。このとき Colmat は、委譲するオプションの委譲先としてそのバックエンドを記録し、
  そのバックエンドの他のルーチンはそのまま残します。
- 別のバックエンドを Colmat の**前**に読み込み、それが必要な ILP64 の LAPACK ルーチンを提供している場合、
  Colmat は委譲するオプションと提供しないルーチンについて、OpenBLAS の代わりにそのバックエンドを使います。

設定の変更は、BLAS・LAPACK の並行処理を始める前に済ませてください。LBT の表は全スレッドで共有されており、
切り替え中に実行されている呼び出しは保護されません。

## 切り替えを元に戻す

Colmat の登録を取り消す関数はありません。Julia の既定の設定に戻すには、新しい Julia セッションを起動し、
Colmat を読み込まずに使います。Colmat に依存するパッケージを読み込むと、Colmat も読み込まれます。

## まとめ

| 疑問 | 答え |
|---|---|
| 新しい型や関数が必要ですか | いいえ。これまでどおり `LinearAlgebra` を使います。 |
| どのルーチンが Colmat に移りますか | Colmat が整数インターフェースごとに登録する 3,116 シンボルです。[対応範囲](../reference/coverage.md)を参照してください。 |
| それ以外のルーチンはどうなりますか | 元の担当ライブラリのままです。 |
| 変更は自分のモジュールに限定されますか | いいえ。プロセス全体に及びます。 |
| 特定のルーチンを確認するには | `BLAS.lbt_find_backing_library(symbol, interface)` を使います。 |
| 元に戻すには | Colmat を読み込まずに新しいセッションを起動します。 |
