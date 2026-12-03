# ルーチン対応表と実行の検証記録

このマニュアルが「Colmat はどのルーチンを提供するか」について述べる内容は、自動生成される
3 つの記録に基づいています。3 つの記録は別々の問いに答えるものです。互いに読み替えないよう
注意してください。

| 記録 | 答える問い | 生成元 |
|---|---|---|
| [LBT と colmat-rs の全ルーチン対応表](../../reference/lbt-inventory.md) | LBT の 5,146 個のシンボルそれぞれについて、Colmat は LP64 と ILP64 で登録しているか。colmat-rs は何を提供しているか | `docs/generate_lbt_inventory.py`、実際の LBT の表 |
| ABI の実行記録（同じ対応表の列） | 登録したエントリーポイントが、成功した完全なテスト実行の中で、正確な C のシグネチャで実際に呼ばれたか | `test/abi_execution_evidence.jl` |
| [Julia API の実測対応表](../../reference/support-matrix.md) | 通常の配列に対する高水準の `LinearAlgebra` の呼び出しが成功するか。主なエントリーシンボルはどのライブラリを指すか | `test/support_matrix.jl` |

これらの共有レポートは英語で書かれており、両方の言語版からリンクしています。

## ルーチン対応表の読み方

対応表は、機械可読なファイルとしても利用できます。
[全シンボルの TSV](../../assets/lbt-symbol-inventory.tsv) と
[生成時のメタデータの JSON](../../assets/lbt-symbol-inventory.json) です。

| 列 | 意味 |
|---|---|
| `adapter_lp64`、`adapter_ilp64` | Colmat がその整数インターフェースでシンボルを登録しているかどうか。「呼び出しが Colmat に入るか」への答えです |
| `capability_status`、`capability_evidence` | colmat-rs の公開 API がそのルーチンに対して何を提供するかの評価（`native`、`representation`、`composition`、`conditional`、`unsupported`、`unverified`）。アダプターが存在することは意味しません |
| `execution_evidence_status`、`execution_evidence` | エントリーポイントの完了した呼び出しが記録されているかどうかと、その場所 |
| `independent_algorithm_status` | そのルーチンを、共有の経路としてではなく、独立したアルゴリズムとして確認したかどうか |
| `contract`、`colmat_api` | 制約と、使用している Rust 側の機能 |

結論を出すときは、次の 3 つを区別してください。

1. colmat-rs に**数値計算の機能がある**（`capability_status`）。
2. **ABI のエントリーポイントを登録している**（`adapter_*`）。
3. **エントリーポイントを実行して検証した**（`execution_evidence_status` と、数値テストが扱うオプション）。

呼び出しの記録が示すのは、実行されたその呼び出しだけです。ルーチンのすべてのオプションを
証明するものではありません。個々のオプションについては、`test/` の各テストを確認してください。

## Julia API の実測対応表の読み方

冒頭の表は、4 つの要素型それぞれについて、高水準の呼び出しが残差の検査を満たしたかどうかと、
主なエントリーシンボルを担当するライブラリを示します。そのページの先頭に記載した環境で生成したものです。
その後の節は、個別の検証実行についての過去の追記で、それぞれの環境が記載されています。

実測の表は、日常的な呼び出しを少数調べたもので、網羅的な検証ではありません。
Julia の呼び出しについての、より広い範囲を扱う手作業の表は、
[LinearAlgebra API 対応表](julia-api.md)です。

## 記録を再現する

記録の生成と検証の方法、およびコミット済みの記録をソースと一致させておく方法は、
[テストと実行の検証記録](../developer/testing.md)で説明しています。
