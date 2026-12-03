# Colmat を LBT に登録する仕組み

このページでは、`Colmat.load_backend()` の処理を `src/backend.jl` に沿って順に追います。
利用者向けの説明は[Colmat を読み込むと何が起きるか](../manual/loading.md)にあります。

## LBT の概要

[libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline)（LBT）は、
`LinearAlgebra` が呼ぶ BLAS、LAPACK、CBLAS、LAPACKE のシンボルを公開します。各シンボルの裏には、
整数インターフェース（LP64 と ILP64）ごとの転送先ポインターがあります。ここで使う関数は、
Julia から次のように利用できます。

| 関数 | 用途 |
|---|---|
| `BLAS.lbt_forward(path; clear, suffix_hint, verbose)` | `path` のライブラリが公開するすべてのシンボルを、そのライブラリに向ける |
| `BLAS.lbt_get_config()` | 読み込み済みのライブラリと、転送されているシンボルのスナップショット |
| `BLAS.lbt_find_backing_library(symbol, interface; config)` | シンボルを現在担当しているライブラリ |
| `BLAS.lbt_get_forward(symbol, interface)` | シンボルの現在の関数ポインター |
| `lbt_register_thread_interface(getter, setter)`（C の関数） | LBT が各ライブラリで呼ぶスレッド設定関数の名前 |

## 処理の順序

`__init__` が `load_backend()` を呼びます。以下の処理はすべて `_configuration_lock` を保持した状態で
実行します。これは Colmat 自身の設定呼び出しを直列化する `ReentrantLock` です。

### 1. ライブラリを探して開く

`backend_library()` は、パッケージのソースからの相対パス `deps/usr/lib/libcolmat_blas.<dlext>` です。
ファイルがなければ、`load_backend` は `Pkg.build("Colmat")` の実行を求めるエラーを送出します。

最初の呼び出しでは、`Libdl.dlopen(path, RTLD_LAZY | RTLD_LOCAL)` でライブラリを開き、
ハンドルを `_handle` に保存します。`RTLD_LOCAL` を指定するので、Colmat のシンボルはグローバルな
名前空間に入りません。LBT を経由するか、明示的に検索した場合にだけ到達できます。

### 2. アダプターのバージョンを確認する

`colmat_blas_abi_version()` は `2` を返さなければなりません。この番号は、`src/backend.jl` と
共有ライブラリの間の取り決め（フォールバックのグループの構成など）が変わったときに変更します。
一致しない場合、ライブラリはパッケージの別のバージョンからビルドされています。

### 3. フォールバックのエントリーポイントを保存する

`_forward_to_colmat` は LBT の設定のスナップショットを 1 つ取り、転送先を変更する*前に*
ポインターを保存します。後からでは、元の実装に到達できなくなるためです。

**GEEVX**（`_install_geevx_fallbacks!`）。スカラー型（`s`、`d`、`c`、`z`。ID は 0〜3）と
インターフェースの組ごとに、`?geevx_` の現在の担当が Colmat 以外のライブラリであれば、
そのポインターを `colmat_lapack_set_expert_fallback(id, bits, pointer)` に渡します。
`bits` は 32 または 64 です。その後、4 つの型すべてについて
`colmat_lapack_has_expert_fallback(id, 64)` が真でなければならず、そうでなければエラーを送出します。
LP64 の元の実装は必須ではありません。ない場合、アダプターは整数を変換して、保存済みの
ILP64 の実装を呼びます。

**フォールバックグループ**（`_install_fallbacks!`）。`_FALLBACK_GROUPS` には 13 のグループがあります。
グループの各シンボルについて、ILP64 の現在の担当が Colmat 以外のライブラリであれば、
そのポインターを `colmat_fallback_set(group, slot, pointer)` に渡します。続いて
`colmat_fallback_has(group, slot)` が真でなければならず、そうでなければグループ名を含むエラーを送出します。

| グループ | `lib.rs` での名前 | シンボル（特記がなければ 4 つの型） |
|---|---|---|
| 0 | `GGEVX` | `ggevx` |
| 1 | `TRIDIAGONAL` | `steqr`、`sterf`\*、`stevd`\*、`pteqr`、`stedc`、`stevr`\*、`stevx`\*、`stemr` |
| 2 | `SELFADJOINT_GV` | `sygv`・`hegv`、`sygvd`・`hegvd`、`sygvx`・`hegvx` |
| 3 | `ADVANCED_SVD` | `gesvdx`、`gesvdq` |
| 4 | `SELFADJOINT_VX` | `syevx`・`heevx` |
| 5 | `SELFADJOINT_VR` | `syevr`・`heevr` |
| 6 | `TRIANGULAR_PRODUCT` | `clauum`、`zlauum`、`clauu2`、`zlauu2` |
| 7 | `STRUCTURED_EVD` | `sbevx`・`hbevx`、`spevx`・`hpevx` |
| 8 | `QZ_REORDER` | `tgsen`、`ggesx` |
| 9 | `STRUCTURED_GV` | `spgv`、`spgvd`、`spgvx`、`sbgst`、`sbgv`、`sbgvd`、`sbgvx` と、対応するエルミート版の `hp…`・`hb…` |
| 10 | `SCHUR_VECTORS` | `trevc`、`trevc3` |
| 11 | `BDSDC` | `sbdsdc`、`dbdsdc` |
| 12 | `SCHUR_EXPERT` | `trsen`、`geesx` |

\* 実数型のみ。

シンボルのスロット ID は、グループの `symbols` タプルを平坦化したときの 0 始まりの位置です。
グループ番号は `deps/rust/src/lib.rs` の `GROUPS` の添字で、Rust の各アダプターは自分のグループの
スロット ID を解釈します。この 3 か所は常に一致させておく必要があります。

「Colmat 以外」という条件から、次の 2 つの性質が導かれます。

- Colmat がシンボルを担当している状態で `load_backend()` をもう一度呼んでも、以前に保存した
  ポインターが保たれます。Colmat が自分自身へのポインターを保存することはありません。
- その間に別のバックエンドがシンボルを担当するようになっていれば、そのポインターが保存済みのものを
  置き換えます。以後、委譲したオプションはそのバックエンドで実行されます。

必要なフォールバックがない場合、エラーは `lbt_forward` を呼ぶ前に送出されます。
このとき LBT の表は変更されていませんが、ライブラリは開いたままで、それまでに埋めたスロットも
埋まったままです。

### 4. 両方のインターフェースを転送する

```julia
for suffix in ("64_", "")
    count = BLAS.lbt_forward(path; clear=false, suffix_hint=suffix, verbose)
    count > 0 || error(...)
end
```

- `clear=false` は、Colmat のライブラリが公開しないすべての項目を残します。完全な BLAS バックエンドなら
  通常は `clear=true` を使いますが、Colmat は元のバックエンドの項目に依存しているので、使えません。
- 接尾辞がインターフェースを選びます。LBT は、末尾のアンダースコアを含む Fortran の名前全体の後に
  接尾辞を付けるので、`dgemm_` の ILP64 のシンボルは `dgemm_64_` です。ILP64 を先に、LP64 を後に登録します。
- どちらの呼び出しも、少なくとも 1 つのシンボルを転送しなければなりません。期待される数
  （インターフェースごとに 3,116）は[対応範囲のページ](../reference/coverage.md)の doctest が確認し、
  `test/lbt_inventory.jl` は記録された登録を実際の表とシンボル単位で照合します。

### 5. スレッド設定関数を接続する

最初の読み込みのときだけ、この時点で `BLAS.get_num_threads()` を読み取ります。転送の後で、
Colmat のスレッド設定関数を登録する前です。そのため、この値は Colmat より前に読み込まれていた
ライブラリの設定を反映します。

続いて `lbt_register_thread_interface("colmat_blas_get_num_threads", "colmat_blas_set_num_threads")` が、
Colmat の取得関数と設定関数の名前を LBT に伝えます。LBT は検索のときにインターフェースの接尾辞を付けるので、
ライブラリは `colmat_blas_get_num_threads64_` と `colmat_blas_set_num_threads64_` も公開しています。

最後に、保存した値を `colmat_blas_set_num_threads` で適用します。Rust 側の既定の並列幅は 1 なので、
この手順を省くと、読み込んだばかりの Colmat は逐次で動くことになります。

「最初の読み込み」とは、`load_backend` に入った時点で `_handle` が null だったことを意味します。
後の呼び出しは並列幅に触れません。これは、ライブラリを開いた後で失敗した最初の試行をやり直す場合にも
当てはまります。やり直しでは BLAS のスレッド数を引き継がず、開いているライブラリのその時点の並列幅
（初期値は 1）を保ちます。

## 呼び出しが別のバックエンドに届く 2 つの経路

| 状況 | 経路 |
|---|---|
| Colmat がそのルーチンを公開していない | LBT → そのルーチンとインターフェースの元の転送先。Colmat は関与しません。 |
| Colmat がそのルーチンを公開しており、アダプターがあるオプションのために別の実装を必要とする | LBT → Colmat のアダプター → 保存済みの関数ポインター |

保存済みのポインターは LBT を経由しません。そのルーチンの LBT の項目は、いまや Colmat 自身を
指しているので、こうする必要があります。

たとえば `geevx` は、`SENSE` の値によらず Colmat に入ります。Colmat は `SENSE='N'` をネイティブに計算し、
`'E'`、`'V'`、`'B'` では保存済みの実装を呼びます。LP64 の呼び出し元に対して保存済みの LP64 の実装が
ない場合、アダプターは整数の引数、整数のワークスペース、整数の結果を、保存済みの ILP64 の実装に合わせて
変換します。整数の結果が呼び出し元の 32 ビット整数に収まらない場合は、`colmat_blas_last_error` 用の
診断 `-2` を記録します。

## 並行性

`_configuration_lock` が保護するのは、Colmat 自身の状態です。ハンドル、スロットの更新、
2 回の転送の順序がこれに当たります。LBT の表を他のパッケージから保護するものではなく、
実行中の数値計算の完了を待つものでもありません。スロットはアトミックなポインターなので、
並行して動く数値計算は古いポインターか新しいポインターのどちらかを読みます。しかし、
関連する一連の呼び出し（たとえば分解とそれに続く求解）の途中でバックエンドが切り替わると、
2 つのライブラリの結果を組み合わせてしまうことがあります。設定の変更は、BLAS・LAPACK の処理が
動いていないときにだけ行ってください。

## 結果を確認する

```jldoctest
julia> using Colmat, LinearAlgebra

julia> cfg = BLAS.lbt_get_config();

julia> own = realpath(Colmat.backend_library());

julia> sort([lib.interface for lib in cfg.loaded_libs if realpath(lib.libname) == own])
2-element Vector{Symbol}:
 :ilp64
 :lp64

julia> using Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> ccall(Libdl.dlsym(handle, :colmat_blas_abi_version), Cint, ())
2
```

`Colmat.load_backend(verbose=true)` は `verbose` を `lbt_forward` に渡します。
`lbt_forward` は、処理したシンボルを表示します。
