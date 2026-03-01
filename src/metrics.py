from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate
import pandas as pd
from bert_score import score as bertscore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.pred_csv)
    preds = df["prediction"].fillna("").astype(str).tolist()
    refs = df["reference_impression"].fillna("").astype(str).tolist()

    rouge = evaluate.load("rouge")
    bleu = evaluate.load("bleu")

    rouge_res = rouge.compute(predictions=preds, references=refs)
    bleu_res = bleu.compute(
        predictions=[p.split() for p in preds],
        references=[[r.split()] for r in refs],
    )
    p, r, f1 = bertscore(preds, refs, lang="en", model_type="microsoft/deberta-xlarge-mnli")

    result = {
        "n_samples": len(preds),
        "rouge1": float(rouge_res["rouge1"]),
        "rouge2": float(rouge_res["rouge2"]),
        "rougeL": float(rouge_res["rougeL"]),
        "bleu": float(bleu_res["bleu"]),
        "bertscore_precision": float(p.mean().item()),
        "bertscore_recall": float(r.mean().item()),
        "bertscore_f1": float(f1.mean().item()),
    }

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
