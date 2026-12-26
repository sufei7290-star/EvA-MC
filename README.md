# EvA-MC

**Evidence-Aware Medical Time Series Classification under Whole-Channel Missingness**

EvA-MC classifies EEG and ECG windows when one or more electrodes or leads are unavailable for the entire recording window. It uses class predictions to refine missing signals, pools features from observed channels and adjusts the contribution of temporal features for each sample.

[Setup](#setup) · [Data and checkpoints](#data-and-checkpoints) · [Train and evaluate](#train-and-evaluate) · [Figure 2](#figure-2) · [Additional studies](#additional-studies) · [Citation](#citation)

> **Before training**  
> The four main experiments start from a trained TeCh backbone. This repository includes the downstream training and evaluation code. Obtain preprocessed data and a compatible clean backbone checkpoint for each dataset and seed separately. The command previews and CPU tests below work without either.

## How it works

Each input has shape `[batch, time, channels]`. A Boolean mask of shape `[batch, channels]` marks observed channels as `True`. The mask stays constant over time. Each sample must retain at least one observed channel.

| Question                                                     | Component                    | Mechanism                                                    |
| ------------------------------------------------------------ | ---------------------------- | ------------------------------------------------------------ |
| Which signal corrections help classification?                | [DEC](models/modules/dec.py) | Class scores before and after initial repair, their difference and the observed fraction guide a bounded correction to missing channels. The full variant also trains with a margin recovery loss. |
| Which tokens should contribute to the channel representation? | [OSP](models/modules/osp.py) | The pooling step sums observed channel tokens and divides by the number of observed channels. |
| How much should the temporal branch contribute?              | [RBR](models/modules/rbr.py) | For each sample, the observed fraction scales the temporal features before addition to the channel features. |

APAVA and ADFTD use both branches. PTB interpolates between observed and compensated channel features. PTB-XL uses the temporal branch alone. The [P300 study](#p300) has a separate training and evaluation pipeline.

## Setup

Use Python 3.10. Run all commands from the repository root. These commands use only the standard library to list studies and preview the main training and evaluation commands.

~~~bash
python run.py study
python run.py train --dataset APAVA --seed 42 --dry-run
python run.py test --dataset APAVA --seed 42 --dry-run
~~~

For the CPU tests and experiments, install a PyTorch build suitable for your hardware. The examples use Bash. The dependency files do not pin versions.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_*.py'
~~~

The [tests](tests/test_modules.py) check masking, pooling, branch weighting and the margin loss using synthetic tensors. For P300 preparation or profiling, also run `python -m pip install -r requirements-optional.txt`. External baselines may need separate environments.

## Data and checkpoints

Use `APAVA` and `ADFTD` for EEG, or `PTB` and `PTB-XL` for ECG. See [TeCh](https://github.com/Levi-Ackman/TeCh) and [Medformer](https://github.com/DL4mHealth/Medformer) for upstream data preparation and training resources.

| Path relative to the repository root                    | Expected contents                                            |
| ------------------------------------------------------- | ------------------------------------------------------------ |
| `dataset/<dataset>/Feature/`                            | One NumPy file per subject, with windows shaped `[time, channels]` |
| `dataset/<dataset>/Label/label.npy`                     | One row per subject, with the class index in column 1 and subject ID in column 2 |
| `saved_checkpoints/<dataset>_TeCh_seed<seed>_clean.pth` | A compatible backbone trained on complete inputs for that dataset and seed |

The [loaders](data_provider/data_loader.py) sort filenames in natural order and match them to label rows by position. The first file corresponds to subject ID 1. Keep the feature directory free of unrelated files. Use the same subject splits and preprocessing as the backbone. Model initialization also reads the test split to infer input dimensions and the number of classes.

The [main loader](evamc/backbone.py) and [PTB-XL loader](evamc/backbone_ptbxl.py) load model parameters strictly. PTB-XL expects a state dictionary directly. Only load trusted checkpoints. The main loader uses `weights_only=False`.

## Train and evaluate

### One APAVA run

Prepare the APAVA arrays and `saved_checkpoints/APAVA_TeCh_seed42_clean.pth`. Run these commands in order. The first trains initial repair, the second trains DEC with evidence and margin supervision (`EvidenceMargin`), and the third evaluates the saved models.

~~~bash
python run.py repair --dataset APAVA --seed 42
python run.py train --dataset APAVA --seed 42
python run.py test --dataset APAVA --seed 42
~~~

PTB uses the same sequence with `--dataset PTB`. ADFTD and PTB-XL also require the TopK control for evaluation. For example, run the following for ADFTD and substitute `PTB-XL` for the other dataset.

~~~bash
python run.py repair --dataset ADFTD --seed 42
python run.py topk --dataset ADFTD --seed 42
python run.py train --dataset ADFTD --seed 42
python run.py test --dataset ADFTD --seed 42
~~~

Each checkpoint directory below contains `<dataset>/seed<seed>/`.

| Dataset       | Repair_best.pth                | EvidenceMargin_best.pth    | TopK_best.pth      |
| ------------- | ------------------------------ | -------------------------- | ------------------ |
| APAVA, PTB    | `logs/REPAIR_EXPAND`           | `logs/CDC_EXPAND_STAGE1`   | Not used           |
| ADFTD, PTB-XL | `logs/REPAIR_ONLY_INDEPENDENT` | `logs/CDC_EVIDENCE_STAGE1` | `logs/MCDT_STAGE1` |

### Evaluation protocol

The [default test protocol](evamc/protocol.py) uses complete inputs and 10%, 30%, 50% and 70% missing channels. Each nonzero ratio uses mask seeds 2026 through 2030. The number of missing channels is rounded to an integer. Run `python run.py test` without filters only after preparing all four datasets and training seeds 42 through 46.

The [evaluator](evamc/evaluate.py) writes three files under `logs/CDC_FOUR_FINAL/`.

| File                    | Contents                                                     |
| ----------------------- | ------------------------------------------------------------ |
| `test_raw.csv`          | Metrics per dataset, method, training seed, missing ratio and mask seed |
| `test_by_trainseed.csv` | Averages over mask seeds for each training seed              |
| `test_summary.csv`      | Mean and sample standard deviation across training seeds for Macro-F1, accuracy and AUROC in percent |

A single training seed yields an undefined standard deviation. A warning about a missing historical control CSV concerns only the optional comparison with earlier runs.

**Use a new output directory when changing checkpoints, variants, ratios or seeds.** The evaluator can reuse existing per-seed results. For example, to run just the four missing ratios on APAVA, use a fresh path.

~~~bash
python -m evamc.evaluate --datasets APAVA --seeds 42 --ratios 0.1 0.3 0.5 0.7 --variant EvidenceMargin --outdir logs/apava_seed42_new
~~~

## Figure 2

The [APAVA diagnostics](analysis/fig2_motivation_v1.py) compare reconstruction error with classification margin gain, measure how pooling shifts the channel representation and evaluate how the temporal branch changes each sample's margin.

- **Existing summary** — Run the final plotting command below.
- **Existing per-seed CSVs** — Run `python run.py study fig2-analysis --execute --mode summary` first. It reads `seed42_raw.csv` through `seed46_raw.csv` in `logs/FIG2_MOTIVATION_FINAL_V1/`.
- **New diagnostics** — Prepare APAVA backbone, repair and EvidenceMargin checkpoints for seeds 42 through 46. Use CUDA and run the following command. The project root on `PYTHONPATH` lets the per-seed worker processes import the local modules.

~~~bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python run.py study fig2-analysis --execute --mode all
~~~

The [plotting script](experiments/plot_figure2_paper.py) reads `logs/FIG2_MOTIVATION_FINAL_V1/figure2_summary.csv` and writes PDF, SVG and PNG files to the adjacent `paper/` directory. It stops if the summary is missing or invalid.

~~~bash
python run.py study fig2-plot --execute
~~~

## Additional studies

Use `python run.py study` to list the 25 available entries. A study command previews the underlying module by default. Put `--execute` directly after the study name to run it. Check each script's input files, output directories and arguments first. Some efficiency scripts launch training jobs.

| Topic                                     | Entry names                                                  |
| ----------------------------------------- | ------------------------------------------------------------ |
| Component removal and individual modules  | `removal`, `ablation`                                        |
| Evidence conditioning and margin learning | `dec-train`, `dec-test`                                      |
| Diagnostics and plots                     | `fig2`, `fig2-v2`, `fig2-analysis`, `fig2-plot`              |
| Hyperparameter sensitivity                | `sensitivity`, `aligned`, `sensitivity-plot`                 |
| Structured missingness                    | `structured`, `structured-10`                                |
| External comparisons                      | `baselines`, `former-timemil`, `random`, `random-four`       |
| Efficiency                                | `efficiency`, `efficiency-all`, `flops`, `params`, `params-mamba`, `cost` |
| Event classification                      | `p300-prepare`, `p300`                                       |

The `dec-train` entry covers APAVA and PTB. For ADFTD or PTB-XL use `python -m evamc.train_adftd_ptbxl` with the same dataset, seed and variant options. Choose `PlainCE`, `PlainMargin`, `EvidenceCE` or `EvidenceMargin`. Use a different evaluation output directory for each variant.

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

The standalone study expects `P300_event_dataset.npz` with train, validation and test windows, labels and shared channel masks. Its default location is `dataset/P300_EvAMC_prepared/P300_EvAMC/`. Replace the source directory in the example with the location of the extracted P300 workbooks. Install the optional dependencies before preparation. The P300 study splits complete character trials within subjects. The second command previews the study. Replace `--dry-run` with `--execute` to start training.

~~~bash
python run.py study p300-prepare --execute --root /path/to/P300 --out dataset/P300_EvAMC_prepared/P300_EvAMC
python run.py study p300 --dry-run --seeds 42 43 44 45 46
~~~

For a quick check with prepared data, use `--smoke` with P300 or `--phase smoke` with the structured and ablation studies. The ablation study requires an explicit phase. Generated smoke logs and intermediate outputs are excluded.

## Citation

When referencing this implementation, cite **EvA-MC, Evidence-Aware Medical Time Series Classification under Whole-Channel Missingness** and include the repository URL and the commit you used. To link to an exact version, open the commit on GitHub and copy its URL.

### Acknowledgments

EvA-MC builds on [TeCh](https://github.com/Levi-Ackman/TeCh), which credits [Medformer](https://github.com/DL4mHealth/Medformer). Please cite the upstream work relevant to your use.

- Guoqi Yu et al. [Decentralized Attention Fails Centralized Signals: Rethinking Transformers for Medical Time Series](https://openreview.net/forum?id=oZJFY2BQt2). ICLR 2026.
- Yihe Wang et al. [Medformer: A Multi-Granularity Patching Transformer for Medical Time-Series Classification](https://github.com/DL4mHealth/Medformer). NeurIPS 2024.

## Licensing

See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and the scope of permissions. The [Medformer MIT license](LICENSES/Medformer.txt) applies to the material it covers. This repository does not include a project-wide license. Datasets, checkpoints, experiment outputs and external baseline repositories are distributed separately or must be generated locally.
