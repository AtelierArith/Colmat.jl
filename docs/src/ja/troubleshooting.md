# トラブルシューティング

## 共有ライブラリが見つからない

`Colmat's BLAS library is missing` が表示されたら、使用する Julia プロジェクトでビルドし、Julia を再起動します。

```julia
using Pkg
Pkg.build("Colmat")
```

リポジトリを使っていてビルドに失敗した場合は、`deps/build.log` を確認します。
Git と OS の開発ツールが利用できるか確認します。
`PATH` 上の Cargo を使っている場合は、対応するバージョンの Rust が選ばれているかも確認してください。

## 共有ライブラリを登録できない

`Unsupported Colmat BLAS ABI` が表示された場合は、Julia 側と共有ライブラリの互換層のバージョンが一致していません。
Colmat を再ビルドして Julia を再起動します。Colmat のシンボルを登録できないという LBT のエラーが出た場合は、
現在のチェックアウトとプラットフォーム用にビルドした共有ライブラリが配置されているか確認してください。

既存の ILP64 バックエンドを求めるエラーは、必要な LAPACK ルーチンが読み込み前の設定にないことを示します。
標準設定の新しい Julia セッションを起動するか、必要な ILP64 LAPACK を提供するバックエンドを先に設定します。
詳しくは[Colmat を LBT に登録する仕組み](developer/loading.md)を参照してください。

## Rust ソースのコミットが一致しない

ビルドでは、チェックアウトの HEAD と `deps/upstream.toml` の指定を照合します。
次のコマンドで現在の状態を確認できます。

```sh
git -C deps/colmat-rs rev-parse HEAD
git -C deps/colmat-rs status --short
cat deps/upstream.toml
```

ローカルに変更がある場合は退避してから、指定されたリビジョンで作業ツリーを準備します。
意図的に依存関係を更新するときは[開発手順](development.md)を参照してください。

## OpenBLAS も表示される

Colmat が提供しない BLAS・LAPACK ルーチンの転送先は保持されるため、
`BLAS.get_config()` に複数のライブラリが表示されるのは正常です。
ライブラリの表示順から個々の転送先は判定できません。
[GEMM の転送先を確認する例](manual/loading.md)のようにルーチンを指定して確認できます。

## 別のバックエンドを読み込んだ後に Colmat を使う

並行計算を終えてから `Colmat.load_backend()` を呼び出します。
切り替えの影響範囲と順序は[バックエンドとフォールバック](manual/backend.md)を参照してください。

## スレッド数が一致しない

`Colmat.get_num_threads()` は Colmat の設定値を、
`BLAS.get_num_threads()` は読み込み済みのバックエンドが報告するスレッド数の最大値を返します。
対応するすべてのバックエンドをまとめて設定するには `BLAS.set_num_threads(n)` を使います。
詳細は[スレッド設定](manual/threading.md)を参照してください。

## 以前の名前が見つからない

`FaerMatrix`、`FaerScratch`、`FaerTeam`、`with_resource` などはバージョン 0.2 で廃止されました。
通常の `Matrix` や `Vector` と `LinearAlgebra` を使います。
移行の詳細は[バージョン 0.2 の設計変更](migration.md)を参照してください。
