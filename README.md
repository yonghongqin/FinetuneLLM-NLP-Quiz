# FinetuneLLM-NLP-Quiz

End-to-end baseline + LoRA fine-tuning pipeline for radiology `findings -> impression` generation.

This repository covers:

1. Zero-shot baseline generation with prompt engineering.
2. LLM-as-a-judge multi-agent scoring.
3. Qwen LoRA fine-tuning.
4. Automatic metric calculation.
5. Exporting inference outputs back to Excel.

## 1) Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## 2) Data

Expected file:

- `train-test-data.xlsx`

Expected sheets and columns:

- `train`: `case_id`, `input_findings`, `output_impression`
- `test`: `case_id`, `input_findings`, `output_impression`

## 3) Baseline (zero-shot)

Set API key for your inference provider (OpenAI-compatible API):

```bash
set OPENAI_API_KEY=your_key_here
set OPENAI_BASE_URL=https://api.openai.com/v1
```

Run baseline inference:

```bash
python src/baseline_generate.py ^
  --input_xlsx train-test-data.xlsx ^
  --sheet train ^
  --model Qwen/Qwen2.5-7B-Instruct ^
  --output_csv outputs/train_baseline_predictions.csv
```

## 4) LLM-as-a-judge scoring

```bash
python src/judge_eval.py ^
  --pred_csv outputs/train_baseline_predictions.csv ^
  --output_csv outputs/train_baseline_judge_scores.csv ^
  --model gpt-4o-mini
```

## 5) Fine-tune (LoRA on Qwen)

```bash
python src/prepare_data.py --input_xlsx train-test-data.xlsx --out_dir data
python src/train_lora.py ^
  --train_jsonl data/train.jsonl ^
  --val_jsonl data/val.jsonl ^
  --base_model Qwen/Qwen2.5-3B-Instruct ^
  --output_dir checkpoints/qwen25_3b_lora
```

## 6) Inference with fine-tuned adapter

```bash
python src/infer.py ^
  --input_xlsx train-test-data.xlsx ^
  --sheet test ^
  --base_model Qwen/Qwen2.5-3B-Instruct ^
  --adapter_path checkpoints/qwen25_3b_lora/final_adapter ^
  --output_csv outputs/test_ft_predictions.csv
```

## 7) Metrics

```bash
python src/metrics.py ^
  --pred_csv outputs/test_ft_predictions.csv ^
  --output_json outputs/test_ft_metrics.json
```

## 8) Write predictions to Excel

```bash
python src/export_to_excel.py ^
  --input_xlsx train-test-data.xlsx ^
  --sheet test ^
  --pred_csv outputs/test_ft_predictions.csv ^
  --output_xlsx outputs/train-test-data.with_predictions.xlsx
```

## 9) Report

Use `report/technical_report_template.md` and convert to PDF for submission.

## Notes

- For free Colab GPUs, use 1.5B/3B models and 4-bit quantization.
- Adjust batch size/gradient accumulation based on VRAM.
- If training is unstable, reduce learning rate and increase warmup ratio.
