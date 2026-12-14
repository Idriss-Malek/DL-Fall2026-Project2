# Results

The numbers behind every table and figure of the report. We collected them from about 400 training
runs, each on one NVIDIA L40S GPU. The run folders (`runs/`, with checkpoints and logs) are too large
for the repository. With them, these commands rebuild this folder:

    python scripts/collect_results.py         # runs.csv, evals.csv, sampled.csv, inference.csv, train_curves.csv, test_csvs.csv
    python scripts/ablation_tables.py         # ablations.md
    python scripts/sampling_analysis.py       # sampling_analysis.md and .json
    python scripts/significance.py            # significance.md and .json
    python scripts/adapter_ablation_table.py  # adapter_ablation.md, from the outputs of scripts/adapter_ablation.py
    python scripts/report_figures.py          # report/figures/

The run names are the ones that we used during the project. Most runs used the settings in `configs/`
with one or two changes on the command line. `runs.csv` gives the settings of each run, and
`arith/experiments.py` gives the changes for each experiment of the report.

| File | Content |
|---|---|
| `ablations.md` | Every comparison of the report, in sections 0 to 24. Each cell is the mean over seeds, with the value of each seed in brackets; "-" means not measured. |
| `runs.csv` | One row per run: settings, number of parameters, GPU, training time, best and last validation accuracy. |
| `evals.csv` | Greedy accuracy at each evaluation during training, by run, step, split and group (all, difficulty or type of question). |
| `sampled.csv` | Sampled error per run and step, overall and per type of question, with the number of questions that are not always right. |
| `inference.csv` | Evaluations outside training: the base model, the baseline of the starter kit, other prompts, and format checks on the test set. |
| `train_curves.csv` | Logs of each GRPO step: reward, share of groups with equal rewards, length of the answers, loss, norm of the gradient. |
| `test_csvs.csv` | Every file of test answers that we produced, with the number of answers that differ from the submitted file (`final_model/submission.csv`). |
| `sampling_analysis.md` | From the 8 samples per validation question: pass@8, majority vote, questions never, sometimes or always right at each stage, how questions move between these groups from SFT to the end of GRPO, and the first wrong step of each wrong sample (`arith/error_taxonomy.py`). |
| `significance.md` | Each configuration against its baseline: difference in sampled error with a 95 % interval from a paired bootstrap over seeds and questions, and Fisher's exact test on greedy errors pooled over seeds. |
| `adapter_ablation.md` | Accuracy of the final models with groups of LoRA modules switched off or set back to their SFT weights, and how much GRPO changed the weights of each type of module and block of layers (`scripts/adapter_ablation.py`). |
| `reference_losses_hybrid_cases_examples.json` | Input of the RHO-LOSS and Rho-1 experiments: the loss of each training example under an SFT model trained on the other half of `train.csv` (`scripts/reference_losses.py`). |

## Definitions

- Validation accuracy: greedy decoding, the official parser, 300 questions (50 per type).
- Sampled error: the share of wrong answers among 8 samples per validation question at T=1.0.
- Holdout: 300 training questions that some early runs did not train on (`train_pool` is the other 1,500).
  Every run in the report trains on all 1,800 questions of `train.csv` and has no holdout.
