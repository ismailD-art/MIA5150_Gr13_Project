# Position bias in small open LLM judges: code and outputs

MIA 5150 course project, Ismail Dabbarh and Abir Boutahri (University of Ottawa, Fall 2026).
Code for the report *"Does Answer Order Sway Small LLM Judges? Measuring and Correcting Position
Bias in Open 7–8B Evaluators"*.

Repository: https://github.com/ismailD-art/MIA5150_Gr13_Project

We judge every expert-labelled answer pair in the MT-Bench human judgments in both answer orders
with five 4-bit open judges, then compare a single-order judge with two swap-based fixes
(swap-and-tie and swap-and-average) against the expert votes.

## Contents

```
notebooks/
  judge.ipynb      # runs ONE judge over all 1,814 pairs in both orders (GPU, about 1.2-2.2 h on a T4)
  merger.ipynb     # combines the judge outputs and builds every table, figure and number (CPU only)
raw_outputs/       # what judge.ipynb produced for our five runs
  judgments_<model>.csv   # one row per (pair, order): pA, pB, pC, verdict, tokens, seconds
  run_info_<model>.json   # GPU, quantisation, library versions, timing, seed
  pairs.csv               # the 1,814 unique pairs (question, turn, models, answer lengths)
  votes.csv               # the 3,355 expert votes, mapped to pairs
outputs/           # what merger.ipynb produced from raw_outputs/ (used in the report)
  tables/          # table1 ... table10 as .csv and LaTeX .tex
  figures/         # fig1 ... fig10 as .png and .pdf
  key_numbers.txt  # headline numbers in sentences
```

Report tables and figures map to these files: report Table 1 = `table1_position_bias`,
Table 2 = `table2_agreement_long` + `table3_fix_effects`, Figure 1 = `fig3_agreement_by_method`,
Figure 2 = `fig6_flip_rate_by_quality_gap` + `fig7_flip_rate_by_length_difference`; the appendix
uses tables 4–10 and figures 4 and 10.

## Data

We use the **MT-Bench human judgments** released by Zheng et al. (2023), *Judging LLM-as-a-Judge
with MT-Bench and Chatbot Arena* (NeurIPS Datasets and Benchmarks). `judge.ipynb` downloads them
automatically from the Hugging Face Hub:

```python
from datasets import load_dataset
ds = load_dataset("lmsys/mt_bench_human_judgments", split="human")   # 3,355 expert votes
```

`merger.ipynb` reads the question categories from the official MT-Bench question file in the
FastChat repository (`lm-sys/FastChat`, `fastchat/llm_judge/data/mt_bench/question.jsonl`); if it
cannot be downloaded it falls back to the documented layout (10 consecutive question ids per
category). We do not redistribute the answer texts; `pairs.csv` and `votes.csv` hold only ids,
model names, lengths and votes.

## Random seeds

| Where | Seed | What it controls |
|---|---|---|
| `judge.ipynb`, `SEED = 0` | 0 | `random`, `numpy` and `torch` seeds; order of pairs if `MAX_PAIRS` is set for a test run |
| `merger.ipynb`, `SEED = 0` | 0 | cluster bootstrap over pairs (2,000 resamples) for every CI and p-value |

The judge reads the verdict from a single forward pass (no sampling), so judge outputs do not
depend on the seed. Every `run_info_*.json` records `"seed": 0`.

## Reproduce the main table and figures (no GPU needed, a few minutes)

The analysis can be rebuilt from the saved judge outputs:

```bash
pip install pandas numpy matplotlib jupyter
cp notebooks/merger.ipynb raw_outputs/      # merger.ipynb looks for its inputs in its own folder
cd raw_outputs
jupyter nbconvert --to notebook --execute merger.ipynb --output merger_executed.ipynb
```

This writes `raw_outputs/outputs/tables/`, `raw_outputs/outputs/figures/` and
`raw_outputs/outputs/key_numbers.txt`. The main result (report Table 2) is
`table2_agreement_long.csv` and `table3_fix_effects.csv`; the main figure (report Figure 1) is
`fig3_agreement_by_method.pdf`. The numbers should match `outputs/` and the report exactly.

On Kaggle, instead add the judge runs' outputs as inputs to `merger.ipynb`
(Add Input → Your Work → Notebooks) and run all cells.

## Re-run the judges (GPU)

Run `judge.ipynb` once per judge on a free Kaggle notebook (GPU T4, Internet on), uncommenting
one `MODEL_ID` line in the Settings cell (all five are listed; the saved notebook shows the Qwen run):

| Judge | `MODEL_ID` | Gated |
|---|---|---|
| Qwen2.5-7B | `Qwen/Qwen2.5-7B-Instruct` | no |
| Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` | yes (accept licence, add `HF_TOKEN` secret) |
| Mistral-7B | `mistralai/Mistral-7B-Instruct-v0.3` | yes |
| Phi-3.5-mini | `microsoft/Phi-3.5-mini-instruct` | no |
| Granite-3.3-8B | `ibm-granite/granite-3.3-8b-instruct` | no |

Settings used for all runs: 4-bit NF4 (bitsandbytes), fp16 compute, SDPA attention, batch size 1,
`MAX_PROMPT_TOKENS = 7000`, `CHECKPOINT_EVERY = 100`. Environment recorded in `run_info_*.json`:
Tesla T4, transformers 5.20.2, torch 2.11.0+cu130. Total compute: 7.88 GPU-hours for five judges.
Each run writes `judgments_<model>.csv`, `run_info_<model>.json`, `votes.csv` and `pairs.csv`.

## Software and models used

PyTorch, Hugging Face Transformers, Datasets and Accelerate, bitsandbytes, pandas, NumPy,
matplotlib. Judge models: Qwen2.5-7B-Instruct (Qwen Team), Llama-3.1-8B-Instruct (Meta),
Mistral-7B-Instruct-v0.3 (Mistral AI), Phi-3.5-mini-instruct (Microsoft),
Granite-3.3-8B-Instruct (IBM), each under its own licence. Judge prompts follow the MT-Bench
pairwise prompts from FastChat (Zheng et al., 2023). Full citations are in the report.

## AI assistance

We used Claude (Anthropic) to help debug and clean up the code in the notebooks; we reviewed and ran
all code ourselves.
