#!/usr/bin/env python3
"""Create the minimal text parquet files required by verl-agent trainer."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError as exc:  # pragma: no cover - runtime-only guidance
    raise SystemExit(
        "pyarrow is required to build the ALFWorld trainer parquet files. "
        "Install it with: pip install pyarrow"
    ) from exc


PROMPT_TYPE = pa.list_(
    pa.struct(
        [
            pa.field("role", pa.string()),
            pa.field("content", pa.string()),
        ]
    )
)

EXTRA_INFO_TYPE = pa.struct(
    [
        pa.field("split", pa.string()),
        pa.field("index", pa.int64()),
    ]
)

SCHEMA = pa.schema(
    [
        pa.field("data_source", pa.string()),
        pa.field("prompt", PROMPT_TYPE),
        pa.field("ability", pa.string()),
        pa.field("extra_info", EXTRA_INFO_TYPE),
    ]
)


def build_rows(size: int, split: str, prompt_text: str) -> list[dict]:
    return [
        {
            "data_source": "text",
            "prompt": [{"role": "user", "content": prompt_text}],
            "ability": "agent",
            "extra_info": {"split": split, "index": idx},
        }
        for idx in range(size)
    ]


def write_parquet(rows: list[dict], output_path: Path) -> None:
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="~/data/verl-agent/text")
    parser.add_argument("--train-size", default=16, type=int)
    parser.add_argument("--val-size", default=128, type=int)
    parser.add_argument("--prompt-text", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()

    train_rows = build_rows(args.train_size, "train", args.prompt_text)
    test_rows = build_rows(args.val_size, "test", args.prompt_text)

    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"

    write_parquet(train_rows, train_path)
    write_parquet(test_rows, test_path)

    print(f"wrote {len(train_rows)} rows to {train_path}")
    print(f"wrote {len(test_rows)} rows to {test_path}")
    print(f"sample row: {train_rows[0] if train_rows else 'none'}")


if __name__ == "__main__":
    main()
