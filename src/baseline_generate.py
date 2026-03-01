from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

from data_utils import parse_impression_to_text, read_sheet


SYSTEM_PROMPT = (
    "You are a board-certified radiologist. Generate clinically accurate, concise "
    "impressions from findings. Include key diagnoses and important complications only."
)

USER_TEMPLATE = """Task: Write radiology impression from findings.

Requirements:
1) Use medically precise terminology.
2) Keep it concise and specific.
3) Include major positive findings and key negatives only when clinically relevant.
4) Do not hallucinate unsupported conclusions.
5) Output JSON: {{"impressions": ["...", "..."]}}

Findings:
{findings}
"""


def call_model(client: OpenAI, model: str, findings: str, temperature: float) -> str:
    rsp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(findings=findings)},
        ],
    )
    return rsp.choices[0].message.content or ""


def normalize_prediction(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    try:
        obj = json.loads(text)
        items = obj.get("impressions", [])
        if isinstance(items, list):
            return " ".join(str(x).strip() for x in items if str(x).strip())
    except Exception:
        pass
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_xlsx", required=True)
    parser.add_argument("--sheet", default="train")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_rows", type=int, default=0)
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    df = read_sheet(args.input_xlsx, args.sheet)
    if args.max_rows > 0:
        df = df.head(args.max_rows)

    rows = []
    for row in tqdm(df.itertuples(), total=len(df), desc=f"Baseline-{args.sheet}"):
        pred_raw = call_model(client, args.model, row.input_findings, args.temperature)
        pred = normalize_prediction(pred_raw)
        ref = parse_impression_to_text(row.output_impression)
        rows.append(
            {
                "case_id": row.case_id,
                "input_findings": row.input_findings,
                "reference_impression": ref,
                "prediction": pred,
                "raw_model_output": pred_raw,
                "model_name": args.model,
            }
        )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved baseline predictions: {out}")


if __name__ == "__main__":
    main()
