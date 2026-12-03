# 公開 API

Colmat がエクスポートする名前はありません。行列の計算には Base と `LinearAlgebra` を使います。
パッケージの公開関数は 4 つで、すべて設定と確認のためのものです。`Colmat.` を付けて呼び出します。
これらは Julia の `public` キーワードで宣言しています。

```jldoctest
julia> using Colmat

julia> names(Colmat)
5-element Vector{Symbol}:
 :Colmat
 :backend_library
 :get_num_threads
 :load_backend
 :set_num_threads

julia> Base.isexported(Colmat, :load_backend)
false
```

| 関数 | 用途 |
|---|---|
| `Colmat.load_backend(; verbose=false)` | Colmat の BLAS・LAPACK エントリーポイントを LBT に（再）登録する |
| `Colmat.backend_library()` | Colmat の共有ライブラリの絶対パス |
| `Colmat.get_num_threads()` | Colmat に設定されている並列幅 |
| `Colmat.set_num_threads(n)` | Colmat の並列幅を設定する |

アンダースコアで始まる名前を含め、モジュール内のその他のものはすべて内部用で、予告なく変わることがあります。

各関数の docstring（英語）は[英語版の Public API](../../en/reference/api.md) に掲載しています。
以下は、その内容を日本語で詳しく説明したものです。

## モジュール `Colmat`

Rust の colmat を使う BLAS・LAPACK バックエンドです。パッケージを読み込むと、LP64 と ILP64 の
転送先が libblastrampoline に登録されます。計算には通常の Julia 配列と `LinearAlgebra` を使います。
Colmat が提供しない BLAS・LAPACK ルーチンは、既存のバックエンドのままです。

モジュールを読み込むと、`__init__` がプロセスごとに一度だけ `Colmat.load_backend()` を実行します。
その影響は[Colmat を読み込むと何が起きるか](../manual/loading.md)で説明しています。

## `load_backend`

**シグネチャ:** `Colmat.load_backend(; verbose::Bool=false) -> Nothing`

このプロセスの libblastrampoline に、Colmat の LP64 と ILP64 の BLAS・LAPACK シンボルを登録します。
Colmat が提供しないルーチンについては、既存の転送先を残します。

**呼ぶ場面。** 通常の利用では、明示的に呼ぶ必要はありません。別の BLAS バックエンドを読み込んで
ルーチンの担当が替わった後、Colmat を選び直すときに呼びます。

**行うこと。**

- 最初の呼び出しで共有ライブラリを開き、アダプターのバージョンを確認します。
- Colmat がオプションを委譲する LAPACK ルーチンについて、現在の ILP64 の実装を保存します。
  `geevx` については、LP64 の実装があればそれも保存します。Colmat が既に担当している項目は対象外です。
- ライブラリが公開するすべてのシンボルを、ILP64 と LP64 について `clear=false` で登録します。
  他のシンボルの転送先は保たれます。
- Colmat のスレッド設定関数を LBT に登録します。
- ライブラリを最初に開く呼び出しで、Colmat の並列幅を `BLAS.get_num_threads()` の値に設定します。
  後の呼び出しでは、その時点の並列幅を保ちます。

**キーワード引数。** `verbose=true` は `BLAS.lbt_forward` に渡され、登録中に診断用の出力を表示します。

**エラー。** 次の場合に `ErrorException` を送出します。

- 共有ライブラリのファイルがない（`Pkg.build("Colmat")` を実行してください）
- ライブラリのアダプターのバージョンが、このバージョンのパッケージが期待するものと異なる
- 必要な ILP64 のフォールバックルーチンに担当ライブラリがない（この場合、LBT の表は変更されません）
- LBT が、あるインターフェースについてシンボルを 1 つも登録しなかった

**範囲とスレッド安全性。** 登録はプロセス全体に及びます。`load_backend` の呼び出しどうしは
内部のロックで直列化されますが、実行中の BLAS・LAPACK の呼び出しや、LBT の設定を変更する
他のパッケージとは同期しません。数値計算が動いていないときに呼んでください。

**委譲するルーチン。** `geevx`、`ggevx`、`syevr`・`heevr`、`syevx`・`heevx`、三重対角の固有値ルーチン、
一般化自己随伴ドライバー、帯・パック格納のドライバー、`gesvdx`・`gesvdq`、`trsen`・`geesx`、
`tgsen`・`ggesx` などは、ネイティブに処理しないオプションを保存済みの ILP64 の実装に委譲します。
LP64 の呼び出し元に対しては整数を変換します。条件の一覧は
[バックエンドとフォールバック](../manual/backend.md#Colmat-の内部から委譲するオプション)にあります。

**例。**

```jldoctest
julia> using Colmat, LinearAlgebra

julia> Colmat.load_backend()

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> realpath(BLAS.lbt_find_backing_library("dgemm_", interface).libname) == realpath(Colmat.backend_library())
true
```

## `backend_library`

**シグネチャ:** `Colmat.backend_library() -> String`

Colmat の BLAS 共有ライブラリの絶対パスを返します。

パスは、パッケージのディレクトリ内の `deps/usr/lib/libcolmat_blas.<ext>` で、拡張子は
プラットフォームの共有ライブラリのものです。この関数はパスを計算するだけです。ファイルの存在は確認せず、
ライブラリを読み込むこともありません。そのため、診断の目的で安全に呼べます。

主な用途は、`BLAS.get_config()` の `lib.libname` との比較（両辺に `realpath` を適用します）と、
ライブラリの[ネイティブ制御関数](native-abi.md)の呼び出しです。

```jldoctest
julia> using Colmat

julia> path = Colmat.backend_library();

julia> isabspath(path) && isfile(path)
true
```

## `get_num_threads`

**シグネチャ:** `Colmat.get_num_threads() -> Int`

Colmat の並列幅を返します。1 回の Colmat の演算に参加できる最大数で、呼び出し元を含みます。
並列幅は、大きな行列積や行列分解など、Colmat のスレッドチームを使うすべての演算に適用されます。
行列積だけのものではありません。

初期値は、Colmat を読み込んだ時点の BLAS のスレッド数です。返すのは Colmat 自身の値です。
`BLAS.get_num_threads()` は読み込み済みの全ライブラリの中で最大の値を報告するので、
こちらのほうが大きいことがあります。

## `set_num_threads`

**シグネチャ:** `Colmat.set_num_threads(n::Integer) -> Nothing`

以後の呼び出しに対する Colmat の並列幅を設定します。フォールバックの OpenBLAS など、
他のライブラリは変更しません。すべてのライブラリをまとめて設定するには `BLAS.set_num_threads(n)` を
使ってください。

**エラー。** `1 <= n <= typemax(Cint)` でなければ `ArgumentError` を送出します。

**動作。** スレッドチームは、呼び出す OS スレッドごとに必要になった時点で作成し、並列幅が変わっていれば
作り直します。並列幅が 1 のとき、Colmat のすべての演算は呼び出したスレッドで実行します。
サイズのしきい値以下の演算は、並列幅によらず逐次で実行します。
[スレッド設定](../manual/threading.md)を参照してください。

```jldoctest
julia> using Colmat

julia> saved = Colmat.get_num_threads();

julia> Colmat.set_num_threads(2)

julia> Colmat.get_num_threads()
2

julia> Colmat.set_num_threads(saved)
```

## 関連する標準の関数

Colmat の操作には、主に `LinearAlgebra.BLAS` の関数を使います。

| 関数 | Colmat での使い方 |
|---|---|
| `BLAS.get_config()` | 読み込み済みのライブラリを一覧表示します。Colmat は整数インターフェースごとに 1 回現れます |
| `BLAS.lbt_find_backing_library(symbol, interface)` | 特定のルーチンを担当するライブラリ |
| `BLAS.lbt_forwarded_funcs(config, lib)` | ライブラリが担当するシンボル |
| `BLAS.set_num_threads(n)`・`BLAS.get_num_threads()` | LBT がスレッド設定関数を把握している全ライブラリ（Colmat を含む）を設定する・最大値を報告する |
| `BLAS.lbt_forward(path; clear=true)` | 設定全体を別のライブラリで置き換えます。その後 `Colmat.load_backend()` を呼ぶと、Colmat を追加し直せます |

## 安定性

Colmat はリリース前の段階（バージョン 0.2）です。サポート対象のインターフェースは上記の 4 関数です。
登録するルーチンの集合、委譲の規則、ネイティブ制御シンボルは、バージョン間で変わることがあります。
