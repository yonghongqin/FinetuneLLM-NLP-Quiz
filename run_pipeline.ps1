param(
  [string]$ModelBaseline = "gpt-4o-mini",
  [string]$BaseModelFT = "Qwen/Qwen2.5-3B-Instruct"
)

$ErrorActionPreference = "Stop"

python src/prepare_data.py --input_xlsx train-test-data.xlsx --out_dir data

python src/baseline_generate.py `
  --input_xlsx train-test-data.xlsx `
  --sheet train `
  --model $ModelBaseline `
  --output_csv outputs/train_baseline_predictions.csv

python src/judge_eval.py `
  --pred_csv outputs/train_baseline_predictions.csv `
  --output_csv outputs/train_baseline_judge_scores.csv `
  --model $ModelBaseline

python src/train_lora.py `
  --train_jsonl data/train.jsonl `
  --val_jsonl data/val.jsonl `
  --base_model $BaseModelFT `
  --output_dir checkpoints/qwen25_3b_lora `
  --use_4bit

python src/infer.py `
  --input_xlsx train-test-data.xlsx `
  --sheet test `
  --base_model $BaseModelFT `
  --adapter_path checkpoints/qwen25_3b_lora/final_adapter `
  --output_csv outputs/test_ft_predictions.csv

python src/metrics.py `
  --pred_csv outputs/test_ft_predictions.csv `
  --output_json outputs/test_ft_metrics.json

python src/export_to_excel.py `
  --input_xlsx train-test-data.xlsx `
  --sheet test `
  --pred_csv outputs/test_ft_predictions.csv `
  --output_xlsx outputs/train-test-data.with_predictions.xlsx

Write-Host "Pipeline completed."
