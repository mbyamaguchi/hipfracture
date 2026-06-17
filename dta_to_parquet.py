#!/usr/bin/env python3
"""
dta_to_parquet.py

Stata の .dta ファイルを、メモリ使用量を抑えながら .parquet へ変換する。

- .dta をチャンク単位（ストリーミング）で読み込む
- 各チャンクを Apache Arrow のテーブルへ変換し、PyArrow の ParquetWriter でファイルへ逐次追記する。

依存ライブラリ
- pyarrow
- pyreadstat (--reader pandas を使う場合は不要)
- pandas
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Iterator, Optional

import pyarrow as pa
import pyarrow.parquet as pq

def _human(n: float) -> str:
    """大きな数値を読みやすい単位へ整形する"""
    for unit in ("", "K", "M", "B"):
        if abs(n) < 1000:
            return f"{int(n):,}" if unit == "" else f"{n:,.1f}{unit}"
        n /= 1000
    return f"{n:,.1f}T"

def get_total_rows_pyreadstat(path: Path) -> Optional[int]:
    """メタデータのみを読み込み、総行数を取得する"""
    import pyreadstat

    _, meta = pyreadstat.read_dta(str(path), metadataonly=True)
    return int(meta.number_rows) if meta.number_rows is not None else None

def iter_chunks(
        path: Path,
        chunksize: int,
        apply_value_formats: bool,
        reader: str,
) -> Iterator["pd.DataFrame"]:
    """.dta をチャンク単位で読み出し、pandas.DataFrame を順に返す"""
    if reader == "pyreadstat":
        import pyreadstat

        chunk_reader = pyreadstat.read_file_in_chunks(
            pyreadstat.read_dta,
            str(path),
            chunksize=chunksize,
            apply_value_formats=apply_value_formats,
        )
        for df, _meta in chunk_reader:
            yield df

    elif reader == "pandas":
        import pandas as pd

        chunk_reader = pd.read_stata(
            str(path),
            chunksize=chunksize,
            convert_categoricals=apply_value_formats,
            convert_missing=False,
        )
        for df in chunk_reader:
            yield df

    else:
        raise ValueError(f"未知の reader です: {reader}")
    


class RollingParquetWriter:
    """
    単一ファイル、または指定行数ごとに複数ファイルへ分割して書き出す逐次ライター。

    すべての書き込みは、最初のチャンクから確定したスキーマへと統一される。
    (途中のチャンクで型が揺れた場合の安全策として cast を挟む。)
    """

    def __init__(
            self,
            out_path: Path,
            schema: pa.Schema,
            compression: str,
            row_group_size: int,
            max_rows_per_file: Optional[int],
    ) -> None:
        self.out_path = out_path
        self.schema = schema
        self.compression = compression
        self.row_group_size = row_group_size
        self.max_rows_per_file = max_rows_per_file
        self._part = 0
        self._rows_in_file = 0
        self._writer: Optional[pq.ParquetWriter] = None
        self._open_new()

    
    def _target_path(self) -> Path:
        if self.max_rows_per_file is None:
            return self.out_path
        stem = self.out_path.with_suffix("")
        return stem.parent / f"{stem.name}_part{self._part:05d}.parquet"
    
    def _open_new(self) -> None:
        target = self._target_path()
        self._writer = pq.ParquetWriter(
            target,
            self.schema,
            compression=self.compression,
        )
        self._rows_in_file = 0

    def write(self, table: pa.Table) -> None:
        # スキーマを最初のチャンクへ統一する
        if not table.schema.equals(self.schema, check_metadata=False):
            table = table.cast(self.schema)
        
        # ファイル分割が有効で、今回の書き込みで上限を超える場合はローテーションする
        if (
            self.max_rows_per_file is not None
            and self._rows_in_file > 0
            and self._rows_in_file + table.num_rows > self.max_rows_per_file
        ):
            self._writer.close()
            self._part += 1
            self._open_new()

        self._writer.write_table(table, row_group_size=self.row_group_size)
        self._rows_in_file += table.num_rows

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def convert(
        input_path: Path,
        output_path: Path,
        chunksize: int,
        compression: str,
        row_group_size: int,
        max_rows_per_file: Optional[int],
        apply_value_formats: bool,
        reader: str,
) -> None:
    """.dta を読み出し、Parquet へストリーミング変換する"""
    total_rows: Optional[int] = None
    if reader == "pyreadstat":
        try:
            total_rows = get_total_rows_pyreadstat(input_path)
        except Exception:
            total_rows = None   # 取得できなくても処理は続ける

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer: Optional[RollingParquetWriter] = None
    canonical_schema: Optional[pa.Schema] = None
    processed = 0
    start = time.time()

    try:
        for i, df in enumerate(
            iter_chunks(input_path, chunksize, apply_value_formats, reader)
        ):
            if canonical_schema is None:
                # 最初のチャンクからスキーマを確定する
                table = pa.Table.from_pandas(df, preserve_index=False)
                canonical_schema = table.schema
                writer = RollingParquetWriter(
                    out_path=output_path,
                    schema=canonical_schema,
                    compression=compression,
                    row_group_size=row_group_size,
                    max_rows_per_file=max_rows_per_file,
                )
            else:
                # 2 チャンク目以降は確定スキーマへ合わせて変換する
                table = pa.Table.from_pandas(
                    df, schema=canonical_schema, preserve_index=False
                )

            writer.write(table)
            processed += table.num_rows

            elapsed = time.time() - start
            rate = processed / elapsed if elapsed > 0 else 0.0
            if total_rows:
                pct = 100.0 * processed / total_rows
                print(
                    f"  chunk {i + 1}: {_human(processed)}/{_human(total_rows)} 行 "
                    f"({pct:5.1f}%) | {_human(rate)} 行/秒",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  chunk {i + 1}: {_human(processed)} 行処理済み | "
                    f"{_human(rate)} 行/秒",
                    file=sys.stderr,
                )
            # 参照を手放し、次チャンク読み込み前にメモリを早期解放する
            del df, table

    finally:
        if writer is not None:
            writer.close()

    
    elapsed = time.time() - start

    if max_rows_per_file is None:
        out_desc = str(output_path)
    else:
        out_desc = f"{output_path.with_suffix('')}_partNNNNN.parquet"
    print(
        f"完了: {_human(processed)} 行を {elapsed:,.1f} 秒で変換しました -> {out_desc}",
        file=sys.stderr,
    )

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stata の .dta を低メモリで .parquet へストリーミング変換します。"
    )
    p.add_argument("input", type=Path, help="入力 .dta ファイルのパス")
    p.add_argument("output", type=Path, help="出力 .parquet ファイルのパス")
    p.add_argument(
        "--chunksize",
        type=int,
        default=1_000_000,
        help="一度に読み込む行数（既定: 1,000,000）。列数が多い・文字列が長い場合は下げてください。",
    )
    p.add_argument(
        "--compression",
        default="zstd",
        choices=["zstd", "snappy", "gzip", "lz4", "brotli", "none"],
        help="Parquet の圧縮方式（既定: zstd。容量効率と速度のバランスが良好です）。",
    )
    p.add_argument(
        "--row-group-size",
        type=int,
        default=1_000_000,
        help="Parquet の row group あたりの行数（既定: 1,000,000）。",
    )
    p.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="指定すると、この行数ごとに複数ファイルへ分割します（例: 50000000）。"
        "十億行規模ではフッターが肥大化しにくく、並列読み込みも容易になります。",
    )
    p.add_argument(
        "--apply-value-formats",
        action="store_true",
        help="Stata の値ラベルを文字列カテゴリへ展開します（既定: 数値コードのまま保持）。",
    )
    p.add_argument(
        "--reader",
        choices=["pyreadstat", "pandas"],
        default="pyreadstat",
        help="読み込みエンジン（既定: pyreadstat。未インストール時は pandas を指定）。",
    )
    return p.parse_args(argv)
 

def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.input.exists():
        print(f"エラー: 入力ファイルが見つかりません: {args.input}", file=sys.stderr)
        return 1
    
    convert(
        input_path=args.input,
        output_path=args.output,
        chunksize=args.chunksize,
        compression=args.compression,
        row_group_size=args.row_group_size,
        max_rows_per_file=args.max_rows_per_file,
        apply_value_formats=args.apply_value_formats,
        reader=args.reader,
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())