# ルーチン対応表と実行の検証記録

- [LBT と colmat-rs の全ルーチン対応表（英語）](../../reference/lbt-inventory.md)には、
  LBT の各標準シンボルについて、LP64・ILP64 の登録状況と colmat-rs の対応機能の調査結果があります。
- [Julia API の計測による対応表（英語）](../../reference/support-matrix.md)には、
  通常の Julia 配列で実行した演算と、確認した転送先、検証環境が記録されています。

対応表の `adapter_lp64` と `adapter_ilp64` で各整数 ABI の登録状況を、
`execution_evidence_status` で実際の呼び出しが完了した記録の有無を確認できます。
`capability_status` は公開 Rust API の調査結果です。
どのオプションを検証したかは、各ルーチンの数値テストを参照してください。
