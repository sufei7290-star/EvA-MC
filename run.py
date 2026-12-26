"""EvA-MC experiments. Run from the project root."""
import argparse
from importlib import import_module
from pathlib import Path
import shlex


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog="Use 'python run.py study' to list additional studies.")
    p.add_argument("stage", choices=["repair", "train", "topk", "test"])
    p.add_argument("--dataset", choices=["APAVA", "ADFTD", "PTB", "PTB-XL"])
    p.add_argument("--seed", type=int)
    p.add_argument("--dry-run", action="store_true", help="Show the command without loading the model.")
    a = p.parse_args()
    d = a.dataset
    if a.stage == "test":
        name = "evaluate"
        args = ["--variant", "EvidenceMargin"]
        if d:
            args += ["--datasets", d]
        if a.seed is not None:
            args += ["--seeds", str(a.seed)]
    else:
        if not d:
            p.error("--dataset is required for training")
        pair = d in ("APAVA", "PTB")
        args = ["--dataset", d, "--seed", str(42 if a.seed is None else a.seed)]
        if a.stage == "topk":
            if pair:
                p.error("TopK is used only for ADFTD and PTB-XL")
            name = "train_topk"
            args += ["--variant", "TopK"]
        else:
            name = a.stage + ("_apava_ptb" if pair else "_adftd_ptbxl")
            if a.stage == "train":
                args += ["--variant", "EvidenceMargin"]
            elif not pair:
                args += ["--variant", "Repair"]

    print(shlex.join(["python", "-m", "evamc." + name, *args]), flush=True)
    if not a.dry_run:
        if Path.cwd() != Path(__file__).resolve().parent:
            p.error("Run from the EvA-MC project root.")
        import_module("evamc." + name).main(args)


STUDIES = {'ablation': 'experiments.ablation_single_modules',
 'removal': 'experiments.removal_ablation',
 'fig2': 'experiments.eval_fig2_diagnostics',
 'fig2-v2': 'experiments.eval_fig2_diagnostics_v2',
 'fig2-analysis': 'analysis.fig2_motivation_v1',
 'fig2-plot': 'experiments.plot_figure2_paper',
 'sensitivity': 'experiments.run_cdc_hparam_sensitivity',
 'aligned': 'experiments.run_cdc_hparam_main_aligned',
 'sensitivity-plot': 'experiments.plot_cdc_hparam_sensitivity',
 'structured': 'experiments.eval_missing_scenarios_single',
 'structured-10': 'experiments.eval_fixed_important_10pct',
 'dec-train': 'evamc.train_apava_ptb',
 'dec-test': 'evamc.evaluate'}

STUDIES.update({'p300': 'experiments.run_p300_evamc',
 'baselines': 'experiments.external_baseline_scenarios',
 'former-timemil': 'experiments.external_baseline_formertime_timemil',
 'random': 'experiments.eval_external_random_missing',
 'random-four': 'experiments.eval_external_random_missing_four',
 'efficiency': 'analysis.efficiency_suite_v3',
 'efficiency-all': 'analysis.efficiency_all_7x4',
 'params': 'analysis.efficiency_params_cpu',
 'params-mamba': 'analysis.efficiency_params_mamba_cpu',
 'flops': 'analysis.efficiency_flops_probe',
 'cost': 'analysis.finish_cost_v4',
 'p300-prepare': 'experiments.prepare_p300'})

def study(args):
    import sys
    if not args or args[0] in ("-h", "--help"):
        for key, module in STUDIES.items():
            print(f"{key:18} {module}")
        return
    if args[0] not in STUDIES:
        raise SystemExit("Unknown study. Run python run.py study")
    module = STUDIES[args[0]]
    execute = args[1:2] == ["--execute"] and "--dry-run" not in args
    flags = [x for x in args[1:] if x not in ("--execute","--dry-run")]
    print("RUN" if execute else "PREVIEW", shlex.join(["python","-m",module,*flags]), flush=True)
    if execute:
        if Path.cwd() != Path(__file__).resolve().parent:
            raise SystemExit("Run from the EvA-MC project root.")
        import runpy
        sys.argv = [module,*flags]
        runpy.run_module(module,run_name="__main__",alter_sys=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["study"]:
        study(sys.argv[2:])
    else:
        main()
