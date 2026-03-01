from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS = ["case_id", "input_findings", "output_impression"]


def read_sheet(path: str | Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in sheet '{sheet_name}': {missing}")
    return df.copy()


def parse_impression_to_text(raw: str) -> str:
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return " ".join(str(x).strip() for x in parsed if str(x).strip())
    except Exception:
        pass
    return text


def to_chat_example(findings: str, impression: str) -> dict:
    system = (
        "You are an expert radiology assistant. Convert findings to concise, "
        "clinically accurate impression statements."
    )
    prompt = (
        "Given radiology findings, generate impressions.\n"
        "Rules:\n"
        "1) Focus on diagnosis-level conclusions.\n"
        "2) Be concise and specific.\n"
        "3) Do not invent unsupported findings.\n"
        "4) Output plain text impressions."
    )
    user = f"Findings:\n{findings}"
    assistant = impression
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt + "\n\n" + user},
            {"role": "assistant", "content": assistant},
        ]
    }


def write_jsonl(rows: Iterable[dict], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
