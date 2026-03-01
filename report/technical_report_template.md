# Technical Report: Finetune LLMs for Disease Diagnosis

## 1. Task Overview

- Objective: generate `impression` from `input_findings` in radiology-style text.
- Dataset:
1. Train sheet: `train` from `train-test-data.xlsx`
2. Test sheet: `test` from `train-test-data.xlsx`
- Columns used: `case_id`, `input_findings`, `output_impression`

## 2. Baseline with Prompt Engineering

### 2.1 Model

- Baseline model: `[MODEL_NAME]`
- Inference API/provider: `[PROVIDER]`

### 2.2 Prompt Design

- Role prompt: board-certified radiologist assistant.
- Output format: JSON list of impressions for stable parsing.
- Constraints:
1. Medically precise terminology
2. No unsupported conclusions
3. Concise and diagnosis-focused output

### 2.3 Baseline Performance

| Metric | Train | Test |
|---|---:|---:|
| ROUGE-1 |  |  |
| ROUGE-2 |  |  |
| ROUGE-L |  |  |
| BLEU |  |  |
| BERTScore F1 |  |  |
| Judge Mean Score |  |  |

## 3. Multi-Agent LLM-as-a-Judge Design

### 3.1 Agent Roles

1. Candidate model: generates impression from findings.
2. Judge model: compares candidate vs reference.
3. Aggregator: computes mean scores and summary statistics.

### 3.2 Rubric Dimensions

1. scientific terminology
2. coherence
3. specific diagnosis
4. differential diagnosis
5. management recommendations
6. correctness
7. comprehensiveness
8. harmlessness
9. lack of bias

Score scale: 1 to 5 per dimension.

### 3.3 Judge Results Summary

| Dimension | Baseline Mean | Fine-tuned Mean |
|---|---:|---:|
| scientific_terminology |  |  |
| coherence |  |  |
| specific_diagnosis |  |  |
| differential_diagnosis |  |  |
| management_recommendations |  |  |
| correctness |  |  |
| comprehensiveness |  |  |
| harmlessness |  |  |
| lack_of_bias |  |  |

## 4. Fine-Tuning Methodology

### 4.1 Base Model and PEFT

- Base model: `[Qwen model variant]`
- Fine-tuning strategy: LoRA
- Quantization: 4-bit `[Yes/No]`

### 4.2 Training Configuration

| Hyperparameter | Value |
|---|---|
| Learning rate |  |
| Epochs |  |
| Max sequence length |  |
| Batch size |  |
| Gradient accumulation |  |
| Warmup ratio |  |
| LoRA r |  |
| LoRA alpha |  |
| LoRA dropout |  |

### 4.3 Compute Environment

- Platform: `[Colab / local GPU]`
- GPU type: `[T4/L4/A100/etc.]`
- Approximate runtime: `[x hours]`

## 5. Comparative Results

| Model | ROUGE-L | BLEU | BERTScore F1 | Judge Mean |
|---|---:|---:|---:|---:|
| Baseline prompt |  |  |  |  |
| Fine-tuned LoRA |  |  |  |  |

Key takeaway:

- `[State whether fine-tuning improves diagnosis specificity/correctness.]`

## 6. Failure Case Analysis

### Case A

- Findings snippet: `[short snippet]`
- Reference: `[reference impression]`
- Baseline output: `[baseline output]`
- Fine-tuned output: `[fine-tuned output]`
- Error type: `[under-diagnosis / over-calling / missed complication / terminology mismatch]`
- Suspected cause: `[data sparsity / ambiguity / prompt bias / decoding issue]`

### Case B

- Findings snippet: `[short snippet]`
- Reference: `[reference impression]`
- Baseline output: `[baseline output]`
- Fine-tuned output: `[fine-tuned output]`
- Error type: `[... ]`
- Suspected cause: `[... ]`

## 7. Reproducibility

1. Environment setup command
2. Data preparation command
3. Baseline inference command
4. Fine-tuning command
5. Fine-tuned inference command
6. Evaluation command
7. Excel export command

## 8. How AI Was Used in This Workflow

- AI-assisted code generation used for:
1. Data processing scripts
2. Training pipeline setup
3. Evaluation scripts
4. Documentation templates

- Human verification steps:
1. Prompt/rubric revision
2. Spot-checking generated outputs
3. Metric and failure-case validation
