# EvA-MC

**Medical time-series classification with whole channels missing**

EvA-MC classifies multichannel EEG and ECG windows when some electrodes or leads are unavailable for the entire window. The input has shape `[batch, time, channels]`. A Boolean mask of shape `[batch, channels]` marks observed channels with `True`. Each sample must have at least one observed channel.

| Component | What it does | Implementation |
| --- | --- | --- |
| DEC | Uses class scores before and after initial repair to predict a bounded residual on missing channels. The full training variant also uses a margin loss. | [dec.py](models/modules/dec.py) |
| OSP | Averages channel tokens over observed channels. | [osp.py](models/modules/osp.py) |
| RBR | Scales the temporal features by the observed-channel fraction before adding them to the channel features. | [rbr.py](models/modules/rbr.py) |

The main APAVA and ADFTD paths use both branches. PTB interpolates channel features. PTB-XL uses temporal features alone. The P300 study has its own training and evaluation code.

## Quick start

Use Python 3.10 and run commands from the project root. These previews use only the standard library and require no data, checkpoints or GPU.

~~~bash
python run.py study
python run.py train --dataset APAVA --seed 42 --dry-run
python run.py test --dataset APAVA --seed 42 --dry-run
python run.py study structured-10 --dry-run
~~~

For training, create a virtual environment and choose a PyTorch build compatible with your machine. The dependency files list packages without locking versions.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
~~~

The tests use small CPU tensors. Install `requirements-optional.txt` for the additional packages detected in study scripts. External models may need their own environments.

## Inputs for the four main datasets

Obtain the data and compatible TeCh checkpoints separately. See [TeCh](https://github.com/Levi-Ackman/TeCh) and [Medformer](https://github.com/DL4mHealth/Medformer) for upstream preparation information. The loaders expect preprocessed NumPy arrays. Keep the natural file order aligned with the label rows and the subject splits in [data_loader.py](data_provider/data_loader.py).

Use `APAVA`, `ADFTD`, `PTB` or `PTB-XL` for `<dataset>`. Replace `<seed>` with the training seed.

| Input | Location |
| --- | --- |
| Per-subject feature files | `dataset/<dataset>/Feature/` |
| Labels and subject identifiers | `dataset/<dataset>/Label/label.npy` |
| Clean backbone | `saved_checkpoints/<dataset>_TeCh_seed<seed>_clean.pth` |

The main workflow starts from a trained backbone. Use only trusted checkpoints. No medical data, trained weights, external model repositories or experiment outputs are bundled.

## Train and evaluate

With the APAVA data and `saved_checkpoints/APAVA_TeCh_seed42_clean.pth` in place, run the following commands for one seed. These commands train models and write files under `logs/`. Use a fresh working directory for independent runs.

~~~bash
python run.py repair --dataset APAVA --seed 42
python run.py train --dataset APAVA --seed 42
python run.py test --dataset APAVA --seed 42
~~~

`repair` trains the initial repair network. `train` trains the evidence-conditioned residual module with margin learning (`EvidenceMargin`). The ADFTD and PTB-XL evaluators also load the TopK comparison model. For these datasets, run `python run.py topk --dataset ADFTD --seed 42` after repair, substituting the correct dataset and seed. TopK is a separate control.

Each root below contains `<dataset>/seed<seed>/`.

| Dataset | Repair_best.pth | EvidenceMargin_best.pth | TopK_best.pth |
| --- | --- | --- | --- |
| APAVA, PTB | `logs/REPAIR_EXPAND` | `logs/CDC_EXPAND_STAGE1` | Not used |
| ADFTD, PTB-XL | `logs/REPAIR_ONLY_INDEPENDENT` | `logs/CDC_EVIDENCE_STAGE1` | `logs/MCDT_STAGE1` |

The default `python run.py test` requires all four datasets and training seeds 42 through 46. It includes a complete-input reference and random channel loss at 10%, 30%, 50% and 70%. Nonzero ratios use mask seeds 2026 through 2030. The evaluator averages masks within each training seed before computing the mean and sample standard deviation across training seeds. One seed yields an undefined standard deviation.

The default output directory is `logs/CDC_FOUR_FINAL/`. Read `test_raw.csv` for individual mask runs, `test_by_trainseed.csv` for per-seed metrics, and `test_summary.csv` for Macro-F1, accuracy and AUROC in percent. The evaluator can reuse existing per-seed files. When changing the protocol, use a fresh output directory.

~~~bash
python -m evamc.evaluate --datasets APAVA --seeds 42 --ratios 0.1 0.3 0.5 0.7 --variant EvidenceMargin --outdir logs/apava_seed42_new
~~~

The optional historical control CSV is omitted. A missing-CSV warning only describes that additional comparison.

## Additional studies

Use `python run.py study` to list the entries included in this copy. A study command previews the underlying module by default. Put `--execute` directly after the study name to run it. Check each script's input files, output directories and arguments first. Some efficiency scripts launch training jobs.

| Topic | Entry names |
| --- | --- |
| Component removal and individual modules | `removal`, `ablation` |
| Evidence conditioning and margin learning | `dec-train`, `dec-test` |
| Diagnostics and plots | `fig2`, `fig2-v2`, `fig2-analysis`, `fig2-plot` |
| Hyperparameter sensitivity | `sensitivity`, `aligned`, `sensitivity-plot` |
| Structured missingness | `structured`, `structured-10` |
| External comparisons | `baselines`, `former-timemil`, `random`, `random-four` |
| Efficiency | `efficiency`, `efficiency-all`, `flops`, `params`, `params-mamba`, `cost` |
| Event classification | `p300-prepare`, `p300` |

For the DEC study, choose `PlainCE`, `PlainMargin`, `EvidenceCE` or `EvidenceMargin`. Use a different evaluation output directory for each variant.

~~~bash
python run.py study dec-train --dry-run --dataset APAVA --seed 42 --variant PlainCE
python run.py study dec-test --dry-run --datasets APAVA --seeds 42 --variant PlainCE --outdir logs/dec_plaince
python run.py study efficiency --dry-run
~~~

The external adapters rely on separately obtained model code. Check the repository layout in [external_baseline_scenarios.py](experiments/external_baseline_scenarios.py), the model settings in `configs/` and the adapter's `--vendor-root` option. Each external project retains its own terms.

### Structured missingness

Prepare the main models first. The smoke phase uses APAVA, training seed 42 and 50% missing channels. It requires the APAVA inputs and checkpoints. The full phase evaluates 30%, 50% and 70% missingness across the four datasets and five training seeds. It writes validation rankings and per-seed results under `logs/CDC_MISSING_SCENARIOS_SINGLE_V1/`.

~~~bash
python run.py study structured --execute --phase smoke
python run.py study structured --execute --phase full
~~~

For the separate 10% study, finish the full structured run first. Prepare TimesNet, ModernTCN, MedGNN, Medformer and MambaSL for all four datasets and seeds 42 through 46. The 10% adapter expects the vendor repositories under `~/sf/CDC_Baselines_Sources/`. When running the baseline adapter, specify `--outdir logs/CDC_EXTERNAL_RETRAIN_V1` so the 10% study can find `<model>/<dataset>/seed<seed>/{best.pth,fixed.csv,important.csv}` under that root. These files are not bundled.

~~~bash
python run.py study structured-10 --execute --phase full
~~~

Both structured studies accept an optional `--reference-csv PATH` for a comparison with a previous APAVA random test at seed 42, mask seed 2026 and 30% missingness. Use it with the full phase for the 10% study. An explicitly supplied reference must exist and pass the comparison. Omitting the flag skips only that comparison.

### Efficiency

The `cost` study can launch training jobs. It uses the regular repair modules with a separate output directory under `logs/EvA_MC_COST_FINAL_V4/artifacts/`. Keep the original trained backbones and repair checkpoints available for DEC. Baseline training jobs also use the corresponding `train_config.json` files under `logs/CDC_EXTERNAL_RETRAIN_V1/`.

### P300

The standalone study expects `P300_event_dataset.npz` with train, validation and test windows, labels and shared channel masks. Its default location is `dataset/P300_EvAMC_prepared/P300_EvAMC/`. Replace the source directory in the example with the location of the extracted P300 workbooks. Install the optional dependencies before preparation. The P300 study uses its own trial splits.

~~~bash
python run.py study p300-prepare --execute --root /path/to/P300 --out dataset/P300_EvAMC_prepared/P300_EvAMC
python run.py study p300 --dry-run --seeds 42 43 44 45 46
~~~

For a quick check, use `--smoke` with P300 or `--phase smoke` with the structured and ablation studies. The ablation study requires an explicit phase. Generated smoke logs and intermediate outputs are excluded.

## Attribution and permissions

This work builds on [TeCh](https://github.com/Levi-Ackman/TeCh) by Yu et al. ([ICLR 2026 paper](https://openreview.net/forum?id=oZJFY2BQt2)). TeCh acknowledges [Medformer](https://github.com/DL4mHealth/Medformer) by Wang et al. (NeurIPS 2024). See [third-party notices](THIRD_PARTY_NOTICES.md) for the scope of these acknowledgments and the release status.
