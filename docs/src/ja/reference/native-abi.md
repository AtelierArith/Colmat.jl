# ネイティブ制御インターフェース

`libcolmat_blas` は、BLAS、LAPACK、CBLAS、LAPACKE のシンボルの他に、10 個の制御用シンボルを公開しています。
`src/backend.jl` がライブラリの設定に使うものです。これらは**内部用**です。サポート対象の
インターフェースは、[公開 API](api.md) のページにある 4 つの関数です。このページは、
開発者と診断のためにこれらを記録するものです。

すべての関数は C の呼び出し規約を使い、単純な C の値を受け渡しします。`int` と書いた整数は、
BLAS の整数インターフェースに関係なく 32 ビット（`Cint`）です。

## 一覧

| シンボル | C のシグネチャ | 使う場所 |
|---|---|---|
| `colmat_blas_abi_version` | `int (void)` | `load_backend` |
| `colmat_blas_last_error` | `int (void)` | テスト、診断 |
| `colmat_blas_get_num_threads` | `int (void)` | `Colmat.get_num_threads`、LBT |
| `colmat_blas_set_num_threads` | `void (int n)` | `Colmat.set_num_threads`、LBT |
| `colmat_blas_get_num_threads64_` | `int (void)` | LBT（取得関数の ILP64 用の名前） |
| `colmat_blas_set_num_threads64_` | `void (int n)` | LBT（設定関数の ILP64 用の名前） |
| `colmat_fallback_set` | `void (int group, int slot, void *function)` | `load_backend` |
| `colmat_fallback_has` | `int (int group, int slot)` | `load_backend` |
| `colmat_lapack_set_expert_fallback` | `void (int id, int bits, void *function)` | `load_backend` |
| `colmat_lapack_has_expert_fallback` | `int (int id, int bits)` | `load_backend` |

ライブラリは `RTLD_LOCAL` で開くので、これらの名前はグローバルには見えません。
ライブラリのハンドルを通して検索します。

```jldoctest
julia> using Colmat, Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> ccall(Libdl.dlsym(handle, :colmat_blas_abi_version), Cint, ())
2
```

## アダプターのバージョン

`colmat_blas_abi_version()` は、Julia パッケージと共有ライブラリの間の取り決めのバージョンを返します。
現在は `2` です。`load_backend` は、別の番号を返すライブラリを受け付けません。この番号が対象とするのは、
制御用シンボルとフォールバックのスロットの構成です。数値計算のエントリーポイントは対象外で、
そちらは確立された BLAS・LAPACK のバイナリ規約に従います。

## 診断

`colmat_blas_last_error()` は、**呼び出した OS スレッド**で最後に記録された診断を返し、ゼロに戻します。

| 値 | 意味 |
|---|---|
| `0` | 前回の読み取り以降、診断はない |
| `> 0` | 直近に拒否された呼び出しで、不正だった引数の位置 |
| `-1` | 必要な保存済みの実装が利用できない |
| `-2` | 保存済みの実装が返した整数の結果が、呼び出し元の整数幅に収まらない |

背景を説明します。BLAS の標準には、エラーを返す手段がありません。不正な引数を受け取ったルーチンは、
計算せずに戻ります。参照実装はさらに `xerbla` を呼びます。Colmat は代わりに引数の位置を記録し、
拒否されたことをテストから観測できるようにしています。LAPACK のルーチンは、標準どおり `INFO` 引数で
エラーを通知します。その一部は、同じ位置をこの仕組みにも記録します。

`-1` と `-2` は Colmat のアダプターの診断で、LAPACK の `INFO` の値ではありません。

この仕組みは、例外を伝える経路でも、メモリ安全性の検査でもありません。不正なポインターや
誤ったバッファーサイズを渡す呼び出しは、どの BLAS ライブラリでもそうであるように、未定義動作になります。

```jldoctest
julia> using Colmat, Libdl

julia> handle = Libdl.dlopen(Colmat.backend_library());

julia> last_error() = ccall(Libdl.dlsym(handle, :colmat_blas_last_error), Cint, ());

julia> last_error();   # 以前の診断を消去する

julia> last_error()
0
```

## 並列幅

`colmat_blas_set_num_threads(n)` は、`n > 0` のとき `n` をグローバルな並列幅として保存し、
それ以外の値は無視します。`colmat_blas_get_num_threads()` は並列幅を返します。開いたばかりの
ライブラリの並列幅は 1 で、`load_backend` が最初の読み込み時に設定します。

`64_` で終わる変種は別名です。LBT は、登録された取得関数と設定関数の名前を、ライブラリを読み込んだ
各インターフェースの接尾辞を付けて検索するので、両方の綴りが必要です。

Julia 側のラッパーは引数の検証を追加します。`Colmat.set_num_threads` が受け付けるのは
`1:typemax(Cint)` だけで、それ以外の値は無視せずに例外を送出します。

## フォールバックのスロット

`colmat_fallback_set(group, slot, function)` は、フォールバックグループのスロットに関数ポインターを保存します。
`colmat_fallback_has(group, slot)` は、スロットが null でなければ 1 を、null なら 0 を返します。
どちらも、範囲外のグループやスロットは無視します（`has` は 0 を返します）。

- `group` は `deps/rust/src/lib.rs` の `GROUPS` の添字で、0 から 12 です。
- `slot` は、`_FALLBACK_GROUPS`（`src/backend.jl`）のグループのシンボル一覧における、
  そのシンボルの 0 始まりの位置です。
- `function` は、別のライブラリにあるその LAPACK ルーチンの **ILP64** のエントリーポイントでなければなりません。
  Colmat が呼ばれうる間は有効であり続ける必要があります。実際には、それを提供するライブラリを
  アンロードしてはいけない、ということです。

グループとそのシンボルの一覧は
[Colmat を LBT に登録する仕組み](../developer/loading.md#3.-フォールバックのエントリーポイントを保存する)にあります。

スロットはアトミックなポインターです。他のスレッドが計算している間にも置き換えられますが、
一貫した設定が保証されるのは、数値計算の呼び出しが動いていないときだけです。

## GEEVX のフォールバック

`geevx` は、両方の整数幅の実装を保持するため、専用の表を持っています。

`colmat_lapack_set_expert_fallback(id, bits, function)` は、元の `geevx` のエントリーを保存します。

- `id`: 0 = `sgeevx`、1 = `dgeevx`、2 = `cgeevx`、3 = `zgeevx`
- `bits`: LP64 のエントリーは 32、ILP64 のエントリーは 64。
- `id` が 0〜3 の範囲外、または `bits` がそれ以外の値のとき、設定関数は何もせず、取得関数は 0 を返します。
- Colmat 自身の `geevx` のエントリーポイントを指すポインターは無視します。
  アダプターが自分自身を呼ぶことがないようにするためです。

`colmat_lapack_has_expert_fallback(id, bits)` は、*実効的に*利用できるかどうかを返します。
`bits = 64` では、ILP64 のエントリーが保存されているかどうかです。`bits = 32` では、
LP64 のエントリー**または** ILP64 のエントリーが保存されているかどうかです。LP64 の呼び出しは、
整数を変換すれば ILP64 の実装で処理できるためです。

## BLAS・LAPACK のシンボル

数値計算のエントリーポイントは標準の ABI に従うので、Colmat 固有の説明は必要ありません。

- Fortran BLAS・LAPACK: `name_`（LP64）と `name_64_`（ILP64）。引数は参照渡しです。
- CBLAS: `cblas_name` と `cblas_name64_`。OpenBLAS の `cblas.h` のシグネチャに従います。
- LAPACKE: `LAPACKE_name` と `LAPACKE_name_work`、およびそれぞれに `64_` を付けた変種。
  Reference LAPACK に従います。

どれが存在するかは、[BLAS・LAPACK の対応範囲](coverage.md)と[ルーチン対応表](evidence.md)に示します。
