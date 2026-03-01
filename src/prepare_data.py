from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from data_utils import parse_impression_to_text, read_sheet, to_chat_example, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_xlsx", required=True)
    parser.add_argument("--train_sheet", default="train")
    parser.add_argument("--out_dir", default="data")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_sheet(args.input_xlsx, args.train_sheet)
    df["target_text"] = df["output_impression"].apply(parse_impression_to_text)

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_ratio,
        random_state=args.seed,
        shuffle=True,
    )

    train_rows = [
        to_chat_example(row.input_findings, row.target_text) for row in train_df.itertuples()
    ]
    val_rows = [
        to_chat_example(row.input_findings, row.target_text) for row in val_df.itertuples()
    ]

    write_jsonl(train_rows, out_dir / "train.jsonl")
    write_jsonl(val_rows, out_dir / "val.jsonl")

    train_df[["case_id", "input_findings", "output_impression"]].to_csv(
        out_dir / "train_split.csv", index=False
    )
    val_df[["case_id", "input_findings", "output_impression"]].to_csv(
        out_dir / "val_split.csv", index=False
    )
    print(f"Saved: {out_dir / 'train.jsonl'} ({len(train_rows)} rows)")
    print(f"Saved: {out_dir / 'val.jsonl'} ({len(val_rows)} rows)")


if __name__ == "__main__":
    main()
