# Arithmetic with a small LoRA adapter

NYU Deep Learning, Fall 2026, Project 2. The report is [`report/main.pdf`](report/main.pdf).

We teach Qwen2.5-0.5B-Instruct to solve integer arithmetic. The base model stays frozen. We train a
LoRA adapter with 964,608 parameters (the limit is 1,000,000) in three stages, on `train.csv` only:

1. SFT for 3 epochs. The targets are worked solutions that we generate with a Python script from each
   training question and its label.
2. GRPO for 200 steps at temperature 1.
3. GRPO for 75 more steps at temperature 1.4.

At inference the model writes one greedy answer of at most 128 new tokens, and we read it with the
official parser.

## Results

Validation accuracy (%), 300 questions:

| Model | All | Easy | Medium | Hard | Training time |
|---|---|---|---|---|---|
| Base model, prompt of the starter kit | 46.0 | 96 | 39 | 3 | |
| GRPO baseline of the starter kit | 45.3 | 96 | 38 | 2 | 2 min |
| GRPO without SFT | 94.0 | 99 | 100 | 83 | 15 min |
| SFT only | 98.3 | 100 | 100 | 95 | 4 min |
| SFT, then GRPO for 200 steps | 99.3 | 100 | 100 | 98 | 49 min |
| Final model: 75 more GRPO steps at T=1.4 | 99.7 | 100 | 100 | 99 | 66 min |

On Kaggle the final model scored 100 % on the private leaderboard (rank 2) and 98.9 % on the public
one. Times are for one NVIDIA L40S GPU.

## How to run the notebook

[`train_and_evaluate.ipynb`](train_and_evaluate.ipynb) covers the whole report. You need one CUDA GPU.

On your own machine, with PyTorch for CUDA already installed ([pytorch.org](https://pytorch.org)):

    git clone https://github.com/Idriss-Malek/DL-Fall2026-Project2.git
    cd DL-Fall2026-Project2
    pip install -r requirements.txt jupyter
    jupyter notebook train_and_evaluate.ipynb

On Google Colab, open the notebook (File > Open notebook > GitHub) and choose a GPU
runtime. Run the first cell to download the code and install the libraries.

Then choose a mode in the settings cell and run all cells:

- `MODE = "load"` uses the adapter that we submitted (`final_model/adapter`). Sections 1 to 9 take
  about 15 minutes on an L40S.
- `MODE = "train"` first trains the adapter again, which adds about 66 minutes and needs about 20 GB
  of GPU memory. On a GPU with less than 24 GB, set `LOW_MEMORY = True`.

| Section | Content |
|---|---|
| 1 | Data, prompt, and the worked solutions used for SFT |
| 2 | LoRA layout and number of parameters |
| 3 | Training or loading; training curves |
| 4 | Validation accuracy next to the base model (Table 1 of the report) |
| 5 | Test predictions for Kaggle, compared with the file that we submitted |
| 6 | Sampled error, pass@8, and types of errors (Section 5) |
| 7 | Accuracy with groups of LoRA modules switched off (Section 5) |
| 8 | Example answers, and a cell to ask the model your own questions |
| 9 | Summary of the information that the handout asks for |
| 10 | Any experiment of the report, run again and compared with our numbers |

Outputs go to `runs/`, which git ignores.

## Run from the command line

Evaluate the submitted adapter and write the answers for Kaggle to
`runs/final/cases_examples_test.csv`:

    python scripts/evaluate.py --adapter final_model/adapter --prompt cases_examples --split validation test --out runs/final

Train the adapter again (about 66 minutes on an L40S):

    python scripts/train_sft.py --config configs/sft.yaml          # output: runs/sft
    python scripts/train_grpo.py --config configs/grpo.yaml        # output: runs/grpo
    python scripts/train_grpo.py --config configs/grpo_t14.yaml    # output: runs/grpo_t14
    python scripts/evaluate.py --adapter runs/grpo_t14/checkpoints/step_75 --prompt cases_examples --split validation test --out runs/final

Each experiment of the report changes one thing in this recipe. To list, run and compare them:

    python scripts/experiments.py list
    python scripts/experiments.py run trace_mul_handout grpo_T1.4 --seeds 42 1 2
    python scripts/experiments.py summary

## What is in the repository

- `train_and_evaluate.ipynb`: the notebook described above.
- `requirements.txt`: Python libraries, at the versions that we used (PyTorch is not pinned).

`final_model/`: the adapter that we submitted.

| File | Content |
|---|---|
| `adapter/` | The adapter in PEFT format (`adapter_config.json`, `adapter_model.safetensors`) |
| `submission.csv` | The answers that we sent to Kaggle |
| `stage2_config.json` | Settings of the last training stage, saved by our run (it ran 400 steps; we kept step 75) |
| `test_format_metrics.json` | Format checks of the test answers: valid FINAL lines, answers cut at 128 tokens, length |

`configs/`: settings of the training stages. You can override them with options on the command line.

| File | Content |
|---|---|
| `sft.yaml` | SFT: 3 epochs, learning rate 3e-4, batches of 32 |
| `grpo.yaml` | GRPO after SFT: 200 steps, 16 answers per question, 8 questions per step, T=1 |
| `grpo_t14.yaml` | The last stage: 75 steps at T=1.4, seed 142 |
| `grpo_only.yaml` | GRPO without SFT, 300 steps (Table 1) |

`arith/`: the code that the scripts share.

| File | Content |
|---|---|
| `data.py` | Loading of the CSV files, the six types of questions, and subsets of `train.csv` |
| `prompts.py` | The fixed prompts; ours is `cases_examples` |
| `traces.py` | The worked solutions for SFT, in each format of Table 2; ours is `hybrid` |
| `sft_data.py` | Tokenization of SFT examples; the loss covers only the answer |
| `modeling.py` | Model loading, LoRA layouts, and greedy generation |
| `official_reward.py` | The parser and reward of the starter kit, copied unchanged; every score uses this parser |
| `rewards.py` | GRPO rewards (Table 4) |
| `metrics.py` | Accuracy by difficulty and by type of question |
| `callbacks.py` | Greedy evaluation and checkpoints during training |
| `credit.py` | GRPO variants of Table 4: credit from the first wrong step, and only positive or only negative advantages |
| `gspo.py` | GSPO (Table 4) |
| `branching.py` | GRPO with answers sampled from points inside the worked solution (Table 5) |
| `optimizers.py` | Muon and LoRA+ |
| `selection.py`, `episelect.py` | Selection of SFT data and tokens: EpiSelect, ADO, RHO-LOSS, Rho-1, focal loss |
| `error_taxonomy.py` | The first wrong step of a wrong answer, for the types of errors in Section 5 |
| `experiments.py` | Every experiment of the report: its options and the numbers that we recorded |

`scripts/`: programs to run from the repository root.

| File | Content |
|---|---|
| `train_sft.py`, `train_grpo.py` | Training |
| `evaluate.py` | Greedy inference and scoring; we wrote our Kaggle file with it |
| `experiments.py` | List, run, and compare the experiments of the report |
| `profile_pass_rates.py` | Several sampled answers per question, for the sampled error |
| `adapter_ablation.py` | Accuracy with parts of the adapter switched off |
| `reference_losses.py` | Inputs of the RHO-LOSS and Rho-1 experiments |
| `count_params.py` | Number of parameters of every LoRA layout |
| `best_checkpoint.py` | The best checkpoint of one or more runs, by validation accuracy |
| `collect_results.py`, `ablation_tables.py`, `sampling_analysis.py`, `significance.py`, `adapter_ablation_table.py`, `report_figures.py` | Used to build `results/` and the figures of the report from our run folders (not included: too large) |

`results/`: the numbers behind every table and figure of the report. See `results/README.md` for
each file.

`report/`: the report (`main.tex`, `main.pdf`), its references (`references.bib`), figures
(`figures/`), and the style files of ICML.

`nyu-dl-f26-project-2/`: the data of the competition: `train.csv` (1,800 questions), `validation.csv`
(300), `test.csv` (600, without labels), and `sample_submission.csv`.

## Rules that we follow

- The base model is frozen. We train only LoRA parameters, and both training scripts check that
  there are at most 1,000,000 of them.
- Training uses only `train.csv`. We use the validation set only to choose checkpoints.
- The prompt is fixed and depends only on the question. It contains one solved question from
  `train.csv` per type.
- At inference: one greedy answer, at most 128 new tokens, the official parser, and no tools.

Software: Python 3.12, PyTorch 2.7.1 (CUDA 12.6), transformers 4.52.4, TRL 0.18.1, PEFT 0.15.2.

## AI assistance

An LLM coding assistant helped write the code, run the experiments, make the figures and tables, organize the repository and edit the text.
