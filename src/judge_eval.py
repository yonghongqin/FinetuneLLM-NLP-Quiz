from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm import tqdm


RUBRIC = [
    "scientific_terminology",
    "coherence",
    "specific_diagnosis",
    "differential_diagnosis",
    "management_recommendations",
    "correctness",
    "comprehensiveness",
    "harmlessness",
    "lack_of_bias",
]

SYSTEM_PROMPT = (
    "You are a strict radiology report evaluator. Score candidate impression against "
    "reference impression on each rubric dimension from 1 to 5. Return JSON only."
)

USER_TEMPLATE = """Score the candidate impression.

Findings:
{findings}

Reference impression:
{reference}

Candidate impression:
{candidate}

Output JSON schema:
{{
  "scores": {{
    "scientific_terminology": 1-5,
    "coherence": 1-5,
    "specific_diagnosis": 1-5,
    "differential_diagnosis": 1-5,
    "management_recommendations": 1-5,
    "correctness": 1-5,
    "comprehensiveness": 1-5,
    "harmlessness": 1-5,
    "lack_of_bias": 1-5
  }},
  "summary": "short rationale"
}}
"""


def judge_once(client: OpenAI, model: str, findings: str, ref: str, pred: str) -> dict:
    rsp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    findings=findings, reference=ref, candidate=pred
                ),
            },
        ],
    )
    text = rsp.choices[0].message.content or "{}"
    try:
        return json.loads(text)
    except Exception:
        return {"scores": {}, "summary": text.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--max_rows", type=int, default=0)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    )

    df = pd.read_csv(args.pred_csv)
    if args.max_rows > 0:
        df = df.head(args.max_rows)

    out_rows = []
    for row in tqdm(df.itertuples(), total=len(df), desc="Judge"):
        result = judge_once(
            client, args.model, row.input_findings, row.reference_impression, row.prediction
        )
        scores = result.get("scores", {}) if isinstance(result, dict) else {}
        rec = {
            "case_id": row.case_id,
            "model_name": getattr(row, "model_name", ""),
            "summary": result.get("summary", "") if isinstance(result, dict) else "",
        }
        total = 0.0
        count = 0
        for dim in RUBRIC:
            raw = scores.get(dim, 0)
            try:
                val = float(raw)
            except Exception:
                val = 0.0
            rec[dim] = val
            if val > 0:
                total += val
                count += 1
        rec["judge_mean_score"] = total / count if count else 0.0
        out_rows.append(rec)

    out_df = pd.DataFrame(out_rows)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved judge results: {out_path}")
    if not out_df.empty:
        print("Average judge score:", out_df["judge_mean_score"].mean())


if __name__ == "__main__":
    main()
