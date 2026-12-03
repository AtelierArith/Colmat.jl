# Colmat を読み込むと何が起きるか

## LBT とは

Julia は密行列の積などに BLAS（Basic Linear Algebra Subprograms）を、
行列分解などに LAPACK（Linear Algebra PACKage）を使います。
Julia に同梱される [libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)（LBT）は、
`LinearAlgebra` からこうした呼び出しを受け取る共有ライブラリです。
LBT はルーチンごとに、OpenBLAS や Colmat などの数値計算ライブラリへ処理を転送します。

この仕組みにより、Julia の実行中にバックエンドを選べます。
OpenBLAS に直接リンクしている場合、別の実装を使うには Julia や呼び出し元をリンクし直す必要があります。
LBT が共通のバイナリインターフェースを提供するため、バックエンドは一部のルーチンだけでも提供でき、
利用者は通常の配列を使って `A * B`、`mul!`、`svd` などをそのまま呼び出せます。

## `using Colmat` による変更

Julia がプロセス内で初めて Colmat を読み込むと、Colmat は Rust の共有ライブラリが公開する
ルーチンを LBT に登録します。ルーチンごとの既存の転送先は、Colmat が同じ整数 ABI のエントリーを
提供するときだけ変わります。特定のオプションの処理を委譲するため、読み込み前に ILP64 の
LAPACK 実装も必要です。標準の 64 ビット Julia では OpenBLAS がこれを提供し、
読み込み後も `BLAS.get_config()` に表示されることがあります。

たとえば `LinearAlgebra` が密行列の積に倍精度 GEMM を選んだ場合、呼び出しは次の経路をたどります。

```text
Julia の行列積 → LinearAlgebra → LBT → Colmat の BLAS エントリーポイント → Rust の行列積
```

倍精度 GEMM の転送先を確認するには、LBT にエントリーポイント `dgemm_` の転送先を問い合わせます。
行列の次元やストライドには、LP64 では 32 ビット整数を、ILP64 では 64 ビット整数を使います。
問い合わせの際は Julia の `BlasInt` に対応する ABI を指定します。

```jldoctest
julia> using Colmat, LinearAlgebra

julia> interface = sizeof(LinearAlgebra.BlasInt) == 8 ? :ilp64 : :lp64;

julia> provider = BLAS.lbt_find_backing_library("dgemm_", interface);

julia> realpath(provider.libname) == realpath(Colmat.backend_library())
true
```

標準の 64 ビット Julia では、読み込み前の ILP64 の転送先は OpenBLAS です。
読み込み後、ILP64 の `dgemm_` は Colmat に切り替わります。
Colmat が提供しない ILP64 の `dgejsv_`（Jacobi 法による SVD のドライバー）は、引き続き OpenBLAS に転送されます。
Colmat が提供せず、既存の LP64 の転送先もないルーチンを LP64 から呼ぶには、別途バックエンドの設定が必要です。

設定は Julia プロセス全体に適用され、LBT を使う他のパッケージにも影響します。
後から別のバックエンドが転送先を変更した場合は、`Colmat.load_backend()` で Colmat を再選択できます。
切り替えは BLAS や LAPACK の並行処理を始める前に済ませてください。
Julia の既定の設定に戻るには、新しいセッションを起動して Colmat を読み込まずに使います。

対応範囲と切り替えについては[バックエンドとフォールバック](backend.md)、
初期化の順序については[Colmat を LBT に登録する仕組み](../developer/loading.md)を参照してください。
