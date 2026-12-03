# アーキテクチャ

Colmat.jl は、小さな Julia パッケージと Rust の共有ライブラリからなります。Julia 側が行うのは
libblastrampoline（LBT）の設定だけです。数値計算はすべて共有ライブラリの中で行われ、
LBT がそれを直接呼びます。計算の間、`LinearAlgebra` と Rust の間で Julia のコードは動きません。

## 層構造

```text
┌───────────────────────────────────────────────────────────────────┐
│ 利用者のコード: A * B, lu(A), svd(A), …  (Base と LinearAlgebra)  │
├───────────────────────────────────────────────────────────────────┤
│ libblastrampoline: 整数インターフェースごとに 1 つの転送表        │
├───────────────────────────────┬───────────────────────────────────┤
│ libcolmat_blas (deps/rust)    │ 元のバックエンド (OpenBLAS など)  │
│  ABI アダプター               │  Colmat が公開しないルーチンと、  │
│   Fortran BLAS / LAPACK       │  Colmat が委譲する先の保存済み    │
│   CBLAS, LAPACKE              │  エントリーポイント               │
│  カーネルと変換               │                                   │
│  スレッドチーム、             │                                   │
│  フォールバックのスロット     │                                   │
├───────────────────────────────┤                                   │
│ colmat-rs (deps/colmat-rs)    │                                   │
└───────────────────────────────┴───────────────────────────────────┘

設定のみ:  src/Colmat.jl, src/backend.jl  →  LBT と libcolmat_blas
```

## Julia パッケージ

| ファイル | 役割 |
|---|---|
| `src/Colmat.jl` | モジュールを定義し、4 つの公開名を `public` で宣言し、`__init__` から `load_backend()` を呼びます。エクスポートする名前はありません。 |
| `src/backend.jl` | 共有ライブラリを探して開き、フォールバックのエントリーポイントを保存し（`_FALLBACK_GROUPS`、`_install_fallbacks!`、`_install_geevx_fallbacks!`）、両方の整数インターフェースを LBT に登録し（`_forward_to_colmat`）、`get_num_threads`・`set_num_threads` を実装します。 |

パッケージが依存するのは、標準ライブラリの `LinearAlgebra` と `Libdl` だけです。
プリコンパイル時に Rust と関わることはありません。ライブラリは、モジュールの初期化時に `dlopen` で開きます。

## Rust クレート `colmat-blas`

`deps/rust` のクレートは、`libcolmat_blas` という名前の `cdylib` をビルドします。
依存するのは、colmat-rs（固定したチェックアウトの `faer` クレートのディレクトリ。`rayon` と
`threadteam` のフィーチャーを有効にします）、`threadteam`、`paste`、`num-complex` です。
必要な Rust の最低バージョンは 1.89 です。

### エントリーポイント

BLAS・LAPACK の各ルーチンは、複数の C シンボルとして公開されます。対応するスカラー型
（`s`、`d`、`c`、`z`。実数のみ、複素数のみのルーチン群もあります）と整数インターフェースの組ごとに 1 つです。LP64 のシンボルは
Fortran の名前の末尾にアンダースコアを付けたもの（`dgemm_`）で、ILP64 のシンボルはさらに
`64_` を付けたもの（`dgemm_64_`）です。これらの変種は、1 つの定義からマクロで生成します。

| モジュール | インターフェース |
|---|---|
| `abi.rs` | Fortran BLAS（Level 1〜3）。引数を検証し、カーネルを呼びます。 |
| `lapack.rs`、`lapack_symmetric.rs`、および下記のルーチン群ごとのモジュール | Fortran LAPACK |
| `cblas.rs`、`cblas/` | CBLAS。行優先・列優先のレイアウト、C の列挙型、ポインター渡しの複素スカラー、0 始まりの `size_t` 添字 |
| `lapacke.rs`、`lapacke/` | LAPACKE。Fortran LAPACK のエントリーの上で、レイアウトの変換と `lapack_int` の処理を行います |

`lapack_symmetric.rs` は `deps/generate_symmetric.py` が生成します。このスクリプトは、
自己随伴の固有値ドライバーについて、精度と整数インターフェースごとの具体的なシグネチャを書き出します。
再生成した後は、出力に `rustfmt` をかけてください。

### 計算と変換

| モジュール群 | 例 | 役割 |
|---|---|---|
| カーネル | `kernels.rs` | 呼び出し元のバッファーを colmat の行列ビューとして借用し、積、三角行列の演算、Level 1 のループを実行します |
| 密行列の分解 | `lapack.rs`、`qr.rs`、`qr_pivoted.rs`、`lq.rs`、`reverse_qr.rs`、`rz.rs`、`bunch_kaufman.rs`、`pivoted_cholesky.rs`、`complete_pivot_lu.rs` | colmat の分解を使う LAPACK ドライバー。ピボット、鏡映変換、三角因子を LAPACK の形式に変換します |
| 固有値と Schur 形 | `general_evd.rs`、`geevx_expert.rs`、`hessenberg.rs`、`schur.rs`、`schur_reorder.rs`、`schur_vectors.rs`、`selfadjoint_range.rs`、`selected_selfadjoint.rs`、`tridiagonal_evd.rs` | 標準固有値問題、バランシング、Schur 形とその並べ替え |
| 一般化問題 | `generalized_eigen.rs`、`generalized_hessenberg.rs`、`qz.rs`、`qz_reorder.rs`、`tgevc.rs`、`generalized_selfadjoint*.rs`、`generalized_qr.rs` | QZ 法、一般化 Schur 形、一般化自己随伴ドライバー |
| SVD と最小二乗 | `advanced_svd.rs`、`bidiagonal*.rs`、`least_squares.rs`、`constrained_least_squares.rs` | SVD ドライバー、二重対角行列のルーチン、`gels*` |
| 構造を持つ格納形式 | `band_*.rs`、`packed_*.rs`、`structured_*.rs`、`storage_layout.rs`、`storage_conversions.rs`、`rfp_rank.rs` | 帯、パック、RFP の各形式 |
| 補助ルーチン | `householder.rs`、`givens.rs`、`matrix_norms.rs`、`matrix_copy.rs`、`matrix_scaling.rs`、`matrix_permutation.rs`、`*_equilibration.rs` | `larf*`、`lartg`、`lange`、`lacpy`、`lascl`、`laswp`、平衡化 |
| 基盤 | `lib.rs`、`threading.rs` | フォールバックのスロット、診断、ABI バージョン、並列幅とスレッドチーム |

### すべてのエントリーポイントが守る規則

- **借用するだけで、所有しない。** ルーチンは、戻るまでの間だけ呼び出し元のポインターを使います。
  後の呼び出しのためにポインターを保持せず、呼び出し元のメモリを解放も再確保もしません。
- **Julia のランタイムを使わない。** ライブラリは Julia を呼び返しません。BLAS・LAPACK の引数を
  正しく渡すプロセスであれば、どこからでも使えます。
- **ABI の境界を越えて巻き戻しを起こさない。** エラーは標準が定める方法で通知します。
  LAPACK のルーチンは `INFO` を使い、BLAS のルーチンは計算せずに戻ります。BLAS 形式の引数エラーは、
  さらに `colmat_blas_last_error` 用にも記録します。
  [ネイティブ制御インターフェース](../reference/native-abi.md)を参照してください。
- **両方の整数インターフェースがネイティブの実装を共有する。** マクロが変えるのは、境界での整数型だけです。
  委譲する呼び出しは例外です。LP64 の呼び出しは、整数を変換したうえで保存済みの ILP64 の実装で
  処理されることがあり、結果が 32 ビットに収まらなければ失敗します。

## フォールバックのスロット

一部のアダプターは、すべてのオプションをネイティブには処理できません。そのために `lib.rs` は、
アトミックな関数ポインターの配列（「スロット」）をアダプターごとのグループとして持っています。
Julia は読み込み時に、Colmat より前に登録されていたエントリーポイントでスロットを埋めます。
アダプターは、実装していないオプションに出会うとスロットを呼びます。`geevx` は別扱いで、
2 つの整数幅を区別する専用の表を `geevx_expert.rs` に持っています。

グループ番号とスロットの順序は、`src/backend.jl` の `_FALLBACK_GROUPS` と
`deps/rust/src/lib.rs` の `GROUPS` の間の取り決めです。一覧は
[Colmat を LBT に登録する仕組み](loading.md)にあります。

## スレッド処理

`threading.rs` は、グローバルな並列幅を 1 つ（アトミックな整数。初期値は 1）と、
呼び出す OS スレッドごとのスレッドチームを 1 つずつ、スレッドローカル記憶域に持ちます。

- `with_par(f)` は、並列実行のトークンを渡して `f` を実行します。並列幅が 1 のときはトークンは逐次で、
  スレッドローカルのスロットが使用中でなければ、呼び出したスレッドが保持しているチームを解放します。
  `with_par` を呼ばないルーチンは、この後始末を行いません。それ以外では、そのスレッドのチームを作成し
  （大きさが並列幅と異なれば作り直し）、その上で `f` を実行します。チームを作れない場合や、
  外側の呼び出しが既にチームを借用している場合は、`f` を逐次で実行します。
- `with_par_if(work, limit, f)` は、見積もった仕事量が上限を超えるときだけチームを使います。
  上限以下では、`f` と、その内側で呼ばれるすべての `with_par` を逐次で実行します。
  小さな呼び出しがチームに入るコストを払わないようにするためです。
- 上限は `GEMM_WORK`、`LU_WORK`、`CHOLESKY_WORK`、`TRSM_WORK`、`QR_PANEL_WORK`、`SVD_WORK`、
  `SELFADJOINT_WORK`、`GENERAL_EVD_WORK` などの定数で、単位は実数要素の更新回数です
  （複素数の更新 1 回は 4 回と数えます）。それぞれの値の根拠となった測定は、コメントに記録しています。
- チームを作るとき、メンバーの CPU への固定を要求するのは
  `並列幅 < 利用可能な CPU 数 < 並列幅 + 並列幅 ÷ 2` のときだけです。

並列幅は `colmat_blas_set_num_threads` で設定します。Julia がこの関数を LBT に登録するので、
`BLAS.set_num_threads` からも届きます。

## 固定している依存関係

`deps/upstream.toml` は、colmat-rs のリポジトリとコミットを指定します。`deps/build.jl` は
ビルドのたびにチェックアウトをこれと照合し、他のすべてのクレートは `Cargo.lock` が固定します。
このリビジョンはシンボル一覧と実行の検証記録にも記録されるので、ドキュメントが別のネイティブソースを
説明している場合、テストがそれを検出できます。
