# Colmat を LBT に登録する仕組み

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)（LBT）は BLAS・LAPACK の
共通 ABI を公開し、シンボルと整数インターフェースの組み合わせごとに転送先を管理します。
Julia の `LinearAlgebra` は LBT が公開するシンボルを呼び出します。
呼び出し元が LBT にリンクしているため、OpenBLAS を使用中の Julia セッションでも、
必要なルーチンの転送先を実行時に変更できます。

## 初期化の順序

1. Julia は `Colmat.__init__()` を実行し、そこから `load_backend()` を呼び出します。
   Colmat は設定用のロックを取得し、`deps/build.jl` がビルドした `deps/usr/lib` 内の共有ライブラリを
   初回に開きます。`colmat_blas_abi_version()` の戻り値が `2` であることも確認します。
2. `_forward_to_colmat` は現在の LBT 設定を読み取ります。特定のオプションで処理を委譲する
   ルーチンについて、既存の関数ポインターを取得し、Rust の互換層に渡します。すでに Colmat を
   指す転送先は保存対象から外します。4 型の GEEVX と、選択固有値分解や高度な SVD、Schur 並べ替えなど、
   `_FALLBACK_GROUPS` の全エントリーについて、ILP64 のフォールバックがそろってから LBT を更新します。
   LP64 のみのバックエンドではこの条件を満たせません。
3. `BLAS.lbt_forward` を `clear=false` で 2 回呼び出します。まず接尾辞 `64_` で ILP64 を、
   次に空の接尾辞で LP64 を登録します。LBT は共有ライブラリに見つかったエントリーの転送先を更新し、
   それ以外のエントリーには既存の転送先を残します。
4. 初回は LBT にスレッド設定用の関数を登録する前に現在の BLAS スレッド数を取得し、
   その値を Colmat に設定します。`load_backend()` の再実行時は Colmat に設定済みの並列幅を使います。

Julia 側の実装は
[`src/Colmat.jl`](https://github.com/AtelierArith/Colmat.jl/blob/main/src/Colmat.jl) と
[`src/backend.jl`](https://github.com/AtelierArith/Colmat.jl/blob/main/src/backend.jl) にあります。
Colmat のロックは自分自身の設定処理を直列化します。LBT の転送テーブルを更新する前に、
同じプロセス内の BLAS・LAPACK 呼び出しをすべて終えてください。

## LP64 と ILP64 のエントリーポイント

LP64 と ILP64 の違いは、次元、ストライド、ピボット添字など、ルーチンに渡す整数の幅です。
行列要素の精度に関係なく、LP64 は 32 ビット、ILP64 は 64 ビットの整数を使います。
たとえば倍精度 GEMM では、Colmat は `dgemm_` と `dgemm_64_` を公開します。
LBT は末尾のアンダースコアも含む Fortran シンボル `dgemm_` に `64_` を付けます。
両方の整数 ABI を同時に利用でき、呼び出し元が使うシンボルによって転送テーブルが決まります。
`LinearAlgebra` は `LinearAlgebra.BlasInt` に対応するテーブルを使います。

`deps/rust/src/abi.rs` のエントリーポイントは、BLAS の呼び出し規約に従って引数を受け取り、
Rust のカーネルに接続します。GEMM では呼び出しの間だけ呼び出し元のバッファーを借用します。
ルーチンを変更する際は、両方の整数 ABI について、共有ライブラリの直接呼び出しと LBT 経由の
呼び出しをそれぞれ検証します。手順は[開発手順](../development.md)を参照してください。

## 既存バックエンドへ処理が渡る二つの経路

| 条件 | 呼び出し経路 |
|---|---|
| Colmat がルーチンを公開していない | LBT が該当ルーチンと整数インターフェースの既存の転送先へ直接渡します。 |
| ルーチンは Colmat に登録済みで、特定のオプションに別の実装が必要 | LBT は Colmat に転送し、Colmat が保存済みの関数ポインターを呼び出します。 |

たとえば GEEVX は `SENSE=N` と `SENSE=E/V/B` のどちらでも、まず Colmat に入ります。
`SENSE=N` は Colmat が計算し、条件数の推定は保存済みのバックエンドへ委譲します。
LP64 の呼び出しで LP64 の実装が保存されていなければ、互換層が整数の引数と出力を変換して
保存済みの ILP64 の実装を使います。これらの関数ポインターは LBT を更新する前に取得するため、
フォールバックは Colmat 自身のエントリーを経由せずに呼び出せます。

他のルーチンの例は[バックエンドとフォールバック](../manual/backend.md)、
検証範囲は[ルーチン対応表と実行の検証記録](../reference/evidence.md)を参照してください。
