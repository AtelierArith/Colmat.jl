# 背景知識: BLAS・LAPACK・ABI・LBT

このページでは、マニュアルの他のページで使う用語を説明します。BLAS と LAPACK とは何か、
ABI とは何か、Julia になぜ libblastrampoline（LBT）が必要なのか、そして Colmat の他に
どのようなバックエンドパッケージ（MKL.jl、AOCL.jl、AppleAccelerate.jl、BLISBLAS.jl、PureBLAS.jl）が
あるのかを扱います。読まなくても Colmat は使えますが、
読んでおくと他のページが理解しやすくなります。

## BLAS と LAPACK は仕様である

BLAS（Basic Linear Algebra Subprograms）と LAPACK（Linear Algebra PACKage）は、
まず第一に、名前と意味が取り決められたルーチンの一覧です。

- BLAS は基本的な部品を定めます。ベクトル演算（Level 1）、行列とベクトルの演算（Level 2）、
  行列どうしの演算（Level 3）です。`dgemm` は倍精度の一般行列積です。
- LAPACK は、それらの上に組み立てるアルゴリズムを定めます。行列分解、連立一次方程式、
  最小二乗問題、固有値、特異値です。`dgetrf` は倍精度の LU 分解です。

名前の先頭の文字は要素型を表します。`s` は `Float32`、`d` は `Float64`、`c` は `ComplexF32`、
`z` は `ComplexF64` です。

この一覧を実装するライブラリは数多くあります。参照実装（Netlib）、OpenBLAS、Intel oneMKL、
Apple Accelerate、AMD AOCL、BLIS などです。速度、スレッドの扱い、対応するハードウェアは
それぞれ異なりますが、標準の名前に従って書かれたプログラムは、どの実装でも使えます。
Julia には OpenBLAS が同梱されています。Colmat は、Rust で書かれたもう一つの実装です。

## API と ABI

この「どれでも使える」という性質は、2 種類の取り決めに支えられています。

**API**（application programming interface）は、ソースコードの水準での取り決めです。
どの関数があり、どんな引数を取り、何を計算するかを定めます。Julia の `mul!(C, A, B)` は API です。
「`dgemm` は転置のフラグを 2 つ、次元を 3 つ、スカラーを 1 つ、行列を……の順に取る」というのも API です。

**ABI**（application binary interface）は、同じ取り決めを、コンパイル後の機械語の水準で定めたものです。
コンパイル済みのプログラムの中に「行列積を呼ぶ」という記述はありません。あるのは
「`dgemm_` という名前のシンボルのアドレスへジャンプする。第 1 引数は 1 バイトへのポインターとして
このレジスターに置く。第 2 引数は……」という指示です。別々にコンパイルされた 2 つのコードが
連携して動くには、こうした細部のすべてが一致していなければなりません。

| ABI の要素 | BLAS・LAPACK の場合 |
|---|---|
| シンボル名 | `dgemm_`（Fortran の名前を小文字にし、末尾にアンダースコアを付ける） |
| 引数の渡し方 | Fortran の規約に従い、すべての引数を参照（ポインター）で渡す |
| 整数の幅 | 次元、増分、ピボット、`INFO` などに 32 ビット（LP64）または 64 ビット（ILP64）を使う |
| 配列のレイアウト | 列優先で格納し、行列ごとに「leading dimension」を渡す |
| スカラーのレイアウト | `Float64` は 8 バイト。複素数は実数 2 つを並べる |
| 結果の返し方 | 実数を返す関数はレジスターで返す。複素数を返す関数の規約はコンパイラによって異なる |
| 文字の引数 | 1 文字へのポインター。コンパイラによっては文字列長の隠れ引数が加わる |

API の不一致は、たいていプログラムのコンパイル時に検出されます。ABI の不一致は、たいてい検出されません。
プログラムはそのまま動き、誤ったバイト列を読みます。32 ビット整数を期待するライブラリに
64 ビット整数を渡すと、小さな値では正しく動いているように見えることさえあり、そのうえで配列を読み誤り、
誤った結果を返し、あるいはメモリを破壊します。
実行時に差し替えるライブラリにとって ABI が決定的に重要なのはこのためです。
Colmat のテストの大半が、各ルーチンを正確なバイナリのシグネチャで呼び出しているのも同じ理由です。

### Julia から ABI を見る

`LinearAlgebra` は、`dot` のような関数の裏に ABI を隠しています。ルーチンを直接呼ぶと、
その下にあるものが見えます。次の例は、Fortran BLAS の ABI を通して内積を計算します。
シンボルは `ddot_`（使用中の整数インターフェースの接尾辞が付きます）、引数はすべて参照渡し、
整数は `BlasInt` 型です。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> using LinearAlgebra: BlasInt

julia> x = [1.0, 2.0, 3.0]; y = [4.0, 5.0, 6.0];

julia> ccall((BLAS.@blasfunc(ddot_), BLAS.libblastrampoline), Float64,
             (Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}),
             length(x), x, 1, y, 1)
32.0

julia> dot(x, y)
32.0
```

どちらの呼び出しも、最終的には Colmat の中の同じ機械語に到達します。Colmat の役割は、
登録するすべてのルーチンについて、このバイナリ水準の取り決めを正確に守る関数を提供することです。

### LP64 と ILP64

ABI の違いのうち最も重要なのが整数の幅です。

- **LP64** のライブラリは 32 ビット整数を使います。次元は 2³¹ − 1 を超えられません。
- **ILP64** のライブラリは 64 ビット整数を使います。64 ビット版の Julia はこちらを使います
  （`LinearAlgebra.BlasInt == Int64`）。

同じルーチンの 2 つの変種は、ソースコード上の引数は同じですが、機械語としては互換性がありません。
両方を 1 つのプロセスに共存させるため、ILP64 のシンボルには接尾辞を付けます。
Julia の規約では、LP64 の `dgemm_` に対して ILP64 は `dgemm_64_` です。Colmat は両方を公開します。

### Fortran、CBLAS、LAPACKE のインターフェース

同じルーチンは C 言語向けのインターフェースからも利用できます。これらは独自のシンボルを持つ別の ABI です。

- **CBLAS**（`cblas_dgemm`）: スカラーを値で渡し、行優先・列優先を引数で指定し、
  文字の代わりに列挙定数を使います。
- **LAPACKE**（`LAPACKE_dgetrf`）: LAPACK の C インターフェースです。レイアウトを引数で指定し、
  ワークスペースを自動で扱います。

Colmat は、Fortran、CBLAS、LAPACKE のシンボルを、両方の整数幅について登録します。

## Julia が libblastrampoline を使う理由

### 問題

`LinearAlgebra` は、BLAS・LAPACK のシンボルを呼び出すコンパイル済みのコードです。
もし OpenBLAS に直接リンクしていたら、`dgemm_64_` の指すアドレスは Julia をビルドした時点で
決まってしまいます。別のライブラリを使うには Julia やシステムイメージを作り直す必要があり、
BLAS を呼ぶバイナリパッケージもすべて同じライブラリに対してビルドし直さなければなりません。
バージョン 1.7 より前の Julia は、この方式でした。

ライブラリを直接入れ替える方法には、他にも障害があります。

- ILP64 のシンボル名がライブラリによって異なります（`dgemm_64_`、`dgemm64_`、あるいは
  接尾辞のない名前を別のライブラリファイルに置く方式）。
- 複素数を返す関数の返し方など、コンパイラ由来の規約がライブラリによって異なります。
- 標準の一部しか実装しないライブラリがあります。たとえば BLAS だけで LAPACK がないものです。
- スレッド数を設定する関数がライブラリごとに異なります。

### 解決策

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)（LBT）は、
BLAS、LAPACK、CBLAS、LAPACKE のすべてのシンボルを公開しながら、そのどれも自分では実装しない
小さなライブラリです。公開されている各シンボルは「トランポリン」、つまり、
実際の実装のアドレスを保持する表の項目を経由してジャンプするだけのコードです。
`LinearAlgebra` とバイナリパッケージは、LBT にだけリンクします。

```text
        コンパイル時                              実行時
LinearAlgebra  ──リンク──▶  LBT:  dgemm_64_  ──表の項目──▶  OpenBLAS、Colmat、MKL、…
```

この表はプログラムの実行中に書き換えられるため、LBT は次の機能を提供できます。

| 機能 | 可能になること |
|---|---|
| 実行時の切り替え | `using MKL` や `using Colmat` だけで、何も作り直さずにバックエンドが替わります |
| シンボルごとの項目 | バックエンドは一部のルーチンだけを提供できます。他のルーチンには元の転送先が残ります。Colmat はこの性質に依存しています |
| LP64 と ILP64 の表の分離 | どちらの整数幅の呼び出し元も、同じプロセスで動きます |
| ABI の吸収 | ライブラリを読み込むときにシンボルの接尾辞や規約を検出し、既知の違いを補正します |
| スレッド設定の統一 | `BLAS.set_num_threads` が、読み込み済みのライブラリのうち LBT が把握しているスレッド設定関数を呼びます |
| 状態の確認 | `BLAS.get_config()` と `BLAS.lbt_find_backing_library` で、何が読み込まれ、どのシンボルを誰が担当しているかが分かります |

代償は呼び出しごとに間接ジャンプが 1 回増えることですが、BLAS・LAPACK のルーチンの仕事量に比べれば
無視できます。

Colmat は、これらの機能を特定の形で利用します。表を消去せずに自分のシンボルを登録するので、
提供しないルーチンは引き続き元のバックエンドに届きます。また、表を書き換える前に内容を読み取るので、
自分では処理しないオプションについて、同じルーチンの元の実装を呼び出せます。
詳しくは[Colmat を読み込むと何が起きるか](loading.md)で説明します。

## 他のバックエンドパッケージ

Colmat は、BLAS・LAPACK の実装を LBT に登録する Julia パッケージの一つです。
利用者から見た使い方はどれも同じで、パッケージを読み込めば `LinearAlgebra` が新しいライブラリを使います。

| パッケージ | ライブラリ | 提供範囲 | プラットフォーム |
|---|---|---|---|
| （既定） | [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS) | BLAS と LAPACK | 標準の Julia に同梱 |
| [MKL.jl](https://github.com/JuliaLinearAlgebra/MKL.jl) | Intel oneMKL | BLAS と LAPACK | oneMKL のバイナリがあるプラットフォーム（x86） |
| [AppleAccelerate.jl](https://github.com/JuliaLinearAlgebra/AppleAccelerate.jl) | Apple Accelerate | BLAS と LAPACK。Accelerate にないシンボルには既存の転送先を残します | macOS（ILP64 は 13.4 以降） |
| [AOCL.jl](https://github.com/JuliaLinearAlgebra/AOCL.jl) | AMD Optimizing CPU Libraries（BLIS と libFLAME） | BLAS と LAPACK | AOCL のバイナリがあるプラットフォーム（Linux x86-64） |
| [BLISBLAS.jl](https://github.com/JuliaLinearAlgebra/BLISBLAS.jl) | BLIS と、別の LAPACK ライブラリ | BLAS は BLIS、LAPACK は付属のライブラリ | BLIS のバイナリがあるプラットフォーム |
| [PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl) | なし（ルーチンを Julia で実装） | BLAS と LAPACK。`PureBLAS.activate()` を明示的に呼んだ後に有効 | Julia 1.13。General レジストリには未登録 |
| Colmat.jl | colmat-rs（Rust） | BLAS と LAPACK の大きな部分集合。残りは元のバックエンドのまま | Linux と macOS でテスト |

```julia
using MKL              # Intel oneMKL
using AppleAccelerate  # Apple Accelerate
using AOCL             # AMD AOCL
using Colmat           # colmat-rs

using PureBLAS         # 純粋な Julia 実装。読み込むだけでは何も変わりません
PureBLAS.activate()    # BLAS・LAPACK を PureBLAS に切り替える
```

どれが最も速いかは、プロセッサ、ルーチン、行列のサイズ、スレッド数によって変わります。
ベンダー製のライブラリは自社のハードウェアに合わせて調整されています。
必要な環境とスレッド設定は、各パッケージのドキュメントで確認してください。
この表の内容は、このページを書いた時点の各パッケージのバージョンに基づきます。
ライブラリによっては、`BLAS.set_num_threads` に加えて独自のスレッド設定が必要です。

### PureBLAS.jl

[PureBLAS.jl](https://github.com/el-oso/PureBLAS.jl) は、考え方の点で Colmat に最も近いパッケージです。
どちらも、ベンダー製ライブラリを包むのではなく、新しい言語で書いた実装で既定のライブラリを置き換えます。
PureBLAS.jl は、BLAS と LAPACK を Julia そのもので実装しています。有効にしている間も、既存のライブラリは
読み込まれたままです。他の言語のプログラム向けに、共有ライブラリとしてビルドすることもできます。
以下はバージョン 0.1.2 についての説明です。

| | PureBLAS.jl | Colmat.jl |
|---|---|---|
| 実装 | Julia | Rust（colmat-rs）。共有ライブラリとしてビルドします |
| 有効化 | 明示的に `PureBLAS.activate()` を呼びます。`PureBLAS.deactivate()` は LBT の表を消去し、PureBLAS.jl を読み込んだ時点で読み込まれていたライブラリを登録し直します | `using Colmat` で自動的に行われます |
| LBT への登録 | 実行中の Julia プロセス内の関数ポインターを 1 つずつ登録します（`lbt_set_forward`）。ILP64 のみ | 共有ライブラリを `lbt_forward` で登録します。LP64 と ILP64 |
| `BLAS.get_config()` での表示 | 現れません。元から読み込まれていたライブラリが表示されたままです。`PureBLAS.is_active()` で確認します | 整数インターフェースごとに 1 回現れます |
| スレッド設定 | `PureBLAS.set_num_threads(n)`。Julia のスレッドを使います。`BLAS.set_num_threads` は届きません | `BLAS.set_num_threads(n)` または `Colmat.set_num_threads(n)`。Colmat 自身のスレッドを使います |
| 直接の利用 | 通常の Julia 関数（`PureBLAS.gemm!` など）としても呼べ、汎用の要素型を受け付けます | BLAS・LAPACK の ABI 経由のみ |

PureBLAS.jl は `BLAS.get_config()` に現れません。PureBLAS.jl が担当するシンボルに対しては、
`BLAS.lbt_find_backing_library` も `nothing` を返します。背後にライブラリのファイルがないためです。
何が有効かを調べるには、PureBLAS 自身の状態確認の関数を使ってください。このリポジトリの `benchmarks/backends` ディレクトリは、比較対象のバックエンドに
PureBLAS.jl を含めています。

### Colmat の特徴

- **実装言語。** Colmat のカーネルは Rust（colmat-rs）で書かれており、`Pkg.build` でソースから
  ビルドします。MKL.jl、AOCL.jl、AppleAccelerate.jl、BLISBLAS.jl は、ビルド済みのベンダー製ライブラリや
  C・Fortran のライブラリを使います。PureBLAS.jl は Julia で書かれています。
- **部分的な提供を前提とした設計。** MKL.jl、AOCL.jl、BLISBLAS.jl は、読み込み時に LBT の表を消去し、
  BLAS・LAPACK 一式を登録します。Colmat は自分が提供するシンボルだけを置き換え、残りはそのままにします。
  AppleAccelerate.jl も既定では既存の転送先を残しますが、対象は Accelerate にない少数のシンボルです。
- **ルーチン内部での委譲。** 一部の LAPACK ルーチンについて、Colmat はよく使われるオプションを
  自分で計算し、使用頻度の低いオプションは元のバックエンドに渡します。完全な実装には必要のない仕組みです。

### Colmat を他のバックエンドと併用する

両方が提供するシンボルは、最後に登録したバックエンドが担当します。

```julia
using MKL      # すべてのルーチンが MKL になる
using Colmat   # Colmat が提供するルーチンは Colmat に、それ以外は MKL のまま
```

この順序では、Colmat が処理しないルーチンやオプションについても MKL が「元のバックエンド」になります。
逆の順序では、MKL.jl が Colmat の項目も含めて表を消去します。その場合は `Colmat.load_backend()` で
Colmat を選び直せます。

Colmat のテストスイートは、Julia の既定の OpenBLAS の構成で実行しています。
他のバックエンドとの組み合わせも同じ仕組みで動きますが、テスト対象の構成には含まれていません。
また、Colmat は読み込み時に、元のバックエンドが ILP64 の LAPACK を提供していることを要求します。
[読み込み時の前提条件](loading.md#読み込み時の前提条件)を参照してください。
リポジトリの `benchmarks/` ディレクトリは、バックエンドごとに別のプロセスを使って性能を比較します。

## 次に読むページ

- [Colmat を読み込むと何が起きるか](loading.md): ここで説明した概念を `using Colmat` に当てはめます。
- [線型代数ユーザー向けガイド](linear-algebra.md): 計算の種類ごとにルーチンを示します。
- [バックエンドとフォールバック](backend.md): 部分的な提供と委譲を詳しく説明します。
