from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_xlsx", required=True)
    parser.add_argument("--sheet", required=True)
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--output_xlsx", required=True)
    parser.add_argument("--pred_col", default="prediction")
    args = parser.parse_args()

    xls = pd.ExcelFile(args.input_xlsx)
    pred_df = pd.read_csv(args.pred_csv)
    if "case_id" not in pred_df.columns or args.pred_col not in pred_df.columns:
        raise ValueError(f"pred_csv must include columns: case_id, {args.pred_col}")

    sheet_map: dict[str, pd.DataFrame] = {}
    for s in xls.sheet_names:
        df = pd.read_excel(args.input_xlsx, sheet_name=s)
        if s == args.sheet:
            merged = df.merge(
                pred_df[["case_id", args.pred_col]].rename(
                    columns={args.pred_col: "predicted_impression"}
                ),
                on="case_id",
                how="left",
            )
            sheet_map[s] = merged
        else:
            sheet_map[s] = df

    out = Path(args.output_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for s, df in sheet_map.items():
            df.to_excel(writer, sheet_name=s, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
