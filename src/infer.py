from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils import parse_impression_to_text, read_sheet


SYSTEM_PROMPT = (
    "You are a board-certified radiologist. Generate concise diagnostic impressions."
)


def build_messages(findings: str) -> list[dict]:
    user = (
        "Write radiology impression from findings. Be specific, concise, and avoid "
        "unsupported conclusions.\n\nFindings:\n" + findings
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate_one(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    findings: str,
    max_new_tokens: int = 192,
) -> str:
    messages = build_messages(findings)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_xlsx", required=True)
    parser.add_argument("--sheet", default="test")
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--max_rows", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    model.eval()

    df = read_sheet(args.input_xlsx, args.sheet)
    if args.max_rows > 0:
        df = df.head(args.max_rows)

    preds = []
    for row in tqdm(df.itertuples(), total=len(df), desc=f"Infer-{args.sheet}"):
        pred = generate_one(model, tokenizer, row.input_findings)
        preds.append(
            {
                "case_id": row.case_id,
                "input_findings": row.input_findings,
                "reference_impression": parse_impression_to_text(row.output_impression),
                "prediction": pred,
            }
        )

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(out, index=False)
    print(f"Saved predictions: {out}")


if __name__ == "__main__":
    main()
