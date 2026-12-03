# テストと実行の検証記録

Colmat のテストは 3 つの別々の問いに答えます。ドキュメントでも、この 3 つを区別して扱います。

| 問い | 答えのある場所 |
|---|---|
| そのシンボルは、あるインターフェースについて LBT に登録されているか | シンボル一覧の `adapter_lp64`・`adapter_ilp64`。`test/lbt_inventory.jl` が実際の表と照合します |
| そのエントリーポイントは、正確な C のシグネチャで実際に呼ばれ、正しい結果を返したか | テストスイート全体の実行が記録する、ABI の実行記録 |
| Julia の高水準 API は Colmat に到達し、成功するか | `test/support_matrix.jl` が生成する実測の対応表 |

## テストを実行する

```sh
# Rust の単体テスト
cargo test --manifest-path deps/rust/Cargo.toml --locked

# 一覧と検証記録の検査（Python 3.11 以降）
python3 -m unittest discover -s docs/tests -v

# Julia のテスト
julia --project -e 'using Pkg; Pkg.test()'
```

Julia のテストには、次のような実行方法もあります。

```sh
julia --project -e 'using Pkg; Pkg.test(; test_args=["--list"])'              # グループを一覧表示
julia --project -e 'using Pkg; Pkg.test(; test_args=["structured_lapack"])'   # 1 つのグループだけ
julia --project -e 'using Pkg; Pkg.test(; test_args=["--jobs=2"])'            # ワーカー数を制限
COLMAT_TEST_SERIAL=true julia --project -e 'using Pkg; Pkg.test()'            # 1 プロセスで実行
```

## Julia のテストスイートの構造

`test/runtests.jl` は実行記録の仕組みを読み込み、その後、すべてを 1 プロセスで実行する
（`COLMAT_TEST_SERIAL=true`。`test/suite.jl` を使います）か、`test/parallel_suite.jl` を開始します。

並列実行には ParallelTestRunner.jl を使い、4 つのグループに分けています。各グループは
`test/groups/` の 1 ファイルです。

| グループ | 主な内容 |
|---|---|
| `blas_and_dense_lapacke` | 公開 API（`test/backend.jl`）、Fortran BLAS、CBLAS、密行列ドライバーの LAPACKE エントリー |
| `structured_lapack` | その他の LAPACKE のルーチン群、帯・パック・三重対角の格納形式、補助ルーチン |
| `orthogonal_and_factorizations` | QR・LQ・最小二乗のルーチン群、分解の ABI を直接呼ぶテスト、ガードページのテスト |
| `eigen_schur_and_conformance` | Hessenberg・Schur・QZ のルーチン、Bunch–Kaufman 分解、一般化および三重対角の固有値問題、一覧の検査、実測の対応表、Julia 自身の `LinearAlgebra` の BLAS・LAPACK テスト |

この分け方は実行時間をそろえるためのもので、厳密な分類ではありません。あるテストファイルが
どのグループで実行されるかは、`test/groups/` でファイル名を検索してください。

既定では最大 4 つのワーカープロセスが動きます。ワーカーはそれぞれ独立した Julia プロセスで、
独自の LBT の設定を持ちます。そのため、別々のワーカーで動くグループが互いに干渉することはありません。
1 つのワーカーが複数のグループを実行することもあり、その場合はグループの準備処理が
`Colmat.load_backend()` を呼び直します。各ワーカーは Colmat を読み込む前に、
元のバックエンドに残る 2 つのルーチン（`drotm_` と `dggsvd3_`）の元のポインターを記録します。
テストはこれを使って、登録していないルーチンの転送先が保たれていることを確認します。

並列実行のワーカーは、Colmat を読み込んだ後に `BLAS.set_num_threads(1)` を呼びます。
スレッドの動作は、並列幅を自分で設定する専用のテストで確認します。

## テストが確認する内容

- LP64 と ILP64 の転送先。
- テスト対象のルーチンを呼ばない参照計算との比較による数値結果。スカラーのループ、定義となる恒等式、残差を使います。
- 格納形式の仕様。転置と共役、余白のある leading dimension、負の増分、ゼロの係数、空の配列、参照しない三角部分。
- ワークスペース照会と最小のワークスペース。
- 委譲するオプションと、LP64 の呼び出し元のための整数変換。
- 呼び出し元のバッファーの外への読み書きを検出するガードページのテスト（`test/abi_guard_pages.jl`）。
- Julia 自身の `LinearAlgebra` のテストファイル（標準ライブラリの `test/blas.jl` と `test/lapack.jl`）。Colmat の設定の下で実行します。BLAS のテストが LBT を変更するので、2 つの間で Colmat の登録をやり直します。
- 公開 API とスレッド設定関数（`test/backend.jl`）。

## ABI の実行記録

`test/abi_execution_evidence.jl` は、テストファイルの `include` を包み、その中の `ccall` 式を書き換えます。
第 1 引数が実行時に取得した関数ポインター（`Libdl.dlsym` や `BLAS.lbt_get_forward` の結果など）である
`ccall` は、戻った後に記録されます。記録するのは、そのポインターが解決されるシンボル、整数インターフェース、
引数と戻り値の型です。静的な形式の `ccall((:name, library), …)` は記録されません。完全な実行の最後に、対象範囲にある登録済みの LAPACK、CBLAS、LAPACKE の
すべてのエントリーが、受け入れ可能なシグネチャで呼ばれたことを検証し、
`test-output/abi-execution.toml` を書き出します。

この成果物は、何をテストしたのかを正確に特定します。含まれるのは、リポジトリのリビジョン、
colmat-rs のリビジョン、共有ライブラリ・`Manifest.toml`・ハッシュ対象の各ソースファイルの
SHA-256 ダイジェスト、そして一覧の登録列のダイジェストです。ハッシュ対象のソースは次のとおりです。

- `src/` 以下のすべての `.jl` ファイル
- `test/` 以下のすべての `.jl` ファイルと `.c` ファイル
- `deps/rust/src/` 以下のすべての `.rs` ファイル
- `Project.toml`、`test/Project.toml`、`deps/upstream.toml`、`deps/build.jl`、
  `deps/rust/Cargo.toml`、`deps/rust/Cargo.lock`

`docs/` 以下のファイルは、一覧の登録列を除いて、ハッシュ対象ではありません。

成果物が書き出されるのは、次の条件を満たす実行だけです。

- 4 つのグループすべてを実行した。グループを絞り込んで一部を省いた実行では、最後の検証と書き出しを行いません。
  1 プロセスでの実行では、常に行います。
- Git のチェックアウトでは、作業ツリーに変更された追跡対象のファイルがなく、ハッシュ対象のソースがすべて
  追跡されており、実行中に `HEAD` が変わらなかった。
- すべてのワーカーが、同じソースのハッシュと同じライブラリを見ていた。

CI は、各プラットフォームの成果物をアップロードします。成果物をコミット済みの記録と比較することはしません。

## コミット済みの記録

`docs/src/assets/lapack-abi-execution.json` は、こうした成果物の一つを取り込んだものです。
`python3 -m unittest discover -s docs/tests` は、これを現在のツリーと照合し、次の場合に失敗します。

- ハッシュ対象のソースファイルが、記録されたダイジェストと異なる
  （`Stale execution evidence source: <file>`）
- ハッシュ対象のファイルの集合が変わった
  （`Execution evidence omits current production, test or worker sources`）
- colmat-rs のリビジョン、`Manifest.toml`、登録の一覧のいずれかが異なる
- 記録された実行が、成功した完全な実行でない。または、登録済みのエントリーに、受け入れ可能なシグネチャでの
  呼び出しの記録がない

したがって、**ハッシュ対象のファイルを変更したら、同じプルリクエストで記録を更新する必要があります**。
変更がコメントや docstring だけであっても同じです。
`docs/src/en`、`docs/src/ja` など、ハッシュ対象でないファイルだけの変更では必要ありません。

### コミット済みの記録を更新する

1. ソースの変更を仕上げてコミットします。テストスイート全体の実行には、追跡対象に変更のないツリーが必要です。
2. そのツリーからライブラリをビルドし、テストスイート全体を実行します:
   `julia --project -e 'using Pkg; Pkg.test()'`
3. 成果物を取り込みます: `python3 docs/import_abi_execution.py test-output/abi-execution.toml`。
   このスクリプトは、記録を上書きする前に成果物の来歴を検証します。
4. 一覧を再生成します: `python3 docs/generate_lbt_inventory.py`
5. `python3 -m unittest discover -s docs/tests` を実行し、再生成したファイルをコミットします。

手順 2 から 5 の間に、ハッシュ対象のファイルを編集しないでください。編集すると成果物が無効になります。

登録するシンボルの集合が変わった場合は、手順 2 より前に、一覧が新しい登録を表している必要があります。
成果物が、登録列のダイジェストを記録しているためです。生成スクリプトは既存の記録を検証しますが、
この時点の記録は古くなっています。記録のファイルがなければ、生成スクリプトはこの検証を省きます。
`docs/src/assets/lapack-abi-execution.json` を一時的に別の場所へ移し、
`python3 docs/generate_lbt_inventory.py` を実行し、ファイルを元の場所に戻します。再生成した一覧を
コミットしてから、手順 2 に進んでください。こうして生成した一覧では、実行に関する列がすべて `not_catalogued` になっています。
手順 3 と 4 で、記録を置き換え、これらの列を埋め直します。

## シンボル一覧

```sh
python3 docs/generate_lbt_inventory.py
julia --project=test test/lbt_inventory.jl
```

生成スクリプトには、ビルド済みの Colmat と Julia が必要です。`docs/dump_lbt_inventory.jl` を実行して、
正規のシンボル一覧と両方の登録表を、実際の LBT の設定から読み取ります。これを
`docs/lbt-capabilities.json`（colmat-rs がルーチン群ごとに何を提供するかの評価）および実行記録と組み合わせ、
`docs/src/assets/` の TSV・JSON ファイルと、レポート `docs/src/reference/lbt-inventory.md` を書き出します。

`test/lbt_inventory.jl` は、記録されたシンボルが LBT の公開シンボルと重複なく一致すること、
すべての行が分類されていること、両方の登録列が実際の表と一致することを確認します。

## Julia API の実測対応表

```sh
julia --project=test test/support_matrix.jl --output=/tmp/colmat-support-matrix.md
```

このスクリプトは、4 つの要素型について通常の配列に対する高水準の演算を実行し、スカラー演算で残差を確認し、
主なエントリーシンボルの転送先を調べます。`Pkg.test()` の一部として実行されますが、
テストの実行がドキュメントを上書きすることはありません。`docs/src/reference/support-matrix.md` を
更新するには、上のようにファイルを生成し、冒頭の測定の節を置き換えます。その後に続く過去の補遺は残してください。

## 継続的インテグレーション

`.github/workflows/ci.yml` は Linux と macOS で、ビルド、`cargo fmt --check`、`cargo test`、
Python による一覧のテスト、`Pkg.test()`、実行記録の成果物のアップロード、`examples/poc.jl` を実行します。
`.github/workflows/documentation.yml` は、すべてのプルリクエストでマニュアルをビルドし、
`main` へのプッシュとバージョンタグに対してデプロイします。
