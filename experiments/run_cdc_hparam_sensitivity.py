import os
import re
import sys
import csv
import time
import subprocess
import importlib.util
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "logs/CDC_HPARAM_SENSITIVITY"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["APAVA", "ADFTD", "PTB", "PTB-XL"]
SEEDS = [42, 43, 44, 45, 46]

# 可通过环境变量覆盖每个数据集的训练入口
MODULES = {
    "APAVA": os.getenv(
        "HP_MODULE_APAVA", "evamc.train_apava_ptb"),
    "ADFTD": os.getenv(
        "HP_MODULE_ADFTD", "evamc.train_adftd_ptbxl"),
    "PTB": os.getenv(
        "HP_MODULE_PTB", "evamc.train_apava_ptb"),
    "PTB-XL": os.getenv(
        "HP_MODULE_PTBXL", "evamc.train_adftd_ptbxl"),
}

# 这里必须与主实验最终配置保持一致
BASE = {
    "lr": float(os.getenv("HP_BASE_LR", "0.0001")),
    "margin-weight": float(
        os.getenv("HP_BASE_MARGIN", "0.1")),
    "residual-limit": float(
        os.getenv("HP_BASE_RESIDUAL", "0.2")),
}

GRID = {
    "lr": [3e-5, 5e-5, 1e-4, 2e-4, 3e-4],
    "margin-weight": [0.02, 0.05, 0.1, 0.2, 0.4],
    "residual-limit": [0.05, 0.1, 0.2, 0.3, 0.5],
}

EPOCHS = int(os.getenv("HP_EPOCHS", "30"))
VARIANT = os.getenv("HP_VARIANT", "EvidenceMargin")
WAIT_GPU = os.getenv("HP_WAIT_GPU", "1") == "1"
MIN_FREE_MB = int(os.getenv("HP_MIN_FREE_MB", "18000"))
GPU_INDEX = int(os.getenv("HP_GPU_INDEX", "0"))

SUMMARY = OUT / "runs.csv"
FIELDS = [
    "dataset", "seed", "parameter", "value",
    "lr", "margin_weight", "residual_limit",
    "status", "best_val_f1", "seconds", "log"
]

def gpu_free_mb():
    try:
        p = subprocess.run(
            ["nvidia-smi", "-i", str(GPU_INDEX),
             "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        return int(p.stdout.strip().splitlines()[0])
    except Exception:
        return None

def wait_gpu():
    if not WAIT_GPU:
        return
    while True:
        free = gpu_free_mb()
        if free is None:
            print("GPU 查询失败，请检查 nvidia-smi",
                  flush=True)
            sys.exit(1)
        if free >= MIN_FREE_MB:
            return
        print(
            f"[GPU WAIT] free={free} MB, "
            f"required={MIN_FREE_MB} MB; "
            "60 秒后再次检查",
            flush=True
        )
        time.sleep(60)

def check_modules():
    print("\n========== PREFLIGHT ==========", flush=True)
    for dataset in DATASETS:
        module = MODULES[dataset]
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(
                f"{dataset}: 找不到模块 {module}"
            )

        p = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            capture_output=True, text=True
        )
        if p.returncode != 0:
            raise RuntimeError(
                f"{dataset}: --help 执行失败\n"
                + p.stderr[-2000:]
            )

        help_text = p.stdout
        required = [
            "--dataset", "--variant", "--seed",
            "--epochs", "--lr", "--margin-weight",
            "--residual-limit", "--outdir",
        ]
        missing = [
            arg for arg in required
            if arg not in help_text
        ]
        if missing:
            raise RuntimeError(
                f"{dataset}: 模块 {module} "
                f"缺少参数 {missing}"
            )

        # 检查 argparse 显示的数据集 choices
        matches = re.findall(
            r"--dataset\s+\{([^}]+)\}", help_text
        )
        if matches:
            choices = [
                x.strip()
                for x in matches[0].split(",")
            ]
            if dataset not in choices:
                raise RuntimeError(
                    f"{module} 不支持 {dataset}; "
                    f"支持的数据集为 {choices}。\n"
                    "请设置对应 HP_MODULE_* 环境变量。"
                )

        print(f"[OK] {dataset} -> {module}",
              flush=True)

    print("全部接口检查通过", flush=True)

def experiments():
    # 同样配置只训练一次，但记录它属于哪些扫描
    unique = {}

    for dataset in DATASETS:
        for seed in SEEDS:
            for param, values in GRID.items():
                for value in values:
                    conf = BASE.copy()
                    conf[param] = value

                    key = (
                        dataset, seed,
                        conf["lr"],
                        conf["margin-weight"],
                        conf["residual-limit"],
                    )

                    if key not in unique:
                        unique[key] = {
                            "dataset": dataset,
                            "seed": seed,
                            "conf": conf,
                            "scans": [],
                        }
                    unique[key]["scans"].append(
                        (param, value)
                    )

    return list(unique.values())

def read_completed():
    completed = set()
    if not SUMMARY.exists():
        return completed
    with SUMMARY.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "OK":
                completed.add((
                    row["dataset"],
                    int(row["seed"]),
                    float(row["lr"]),
                    float(row["margin_weight"]),
                    float(row["residual_limit"]),
                ))
    return completed

def save_result(row):
    exists = SUMMARY.exists()
    with SUMMARY.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def extract_val_f1(log_file):
    # 不解析 TEST 数据，且不使用 TEST 调参
    patterns = [
        r"VAL[-_ ](?:Macro[-_ ]?)?F1\s*[:=]?\s*([0-9.]+)",
        r"val[_/ ]macro[_/ ]f1\s*[:=]\s*([0-9.]+)",
        r"validation[_/ ]macro[_/ ]f1\s*[:=]\s*([0-9.]+)",
        r"val[_/ ]f1\s*[:=]\s*([0-9.]+)",
    ]

    vals = []
    text = Path(log_file).read_text(
        encoding="utf-8", errors="replace"
    )
    for line in text.splitlines():
        if "test" in line.lower():
            continue
        for pattern in patterns:
            m = re.search(pattern, line, re.I)
            if m:
                vals.append(float(m.group(1)))
                break

    return max(vals) if vals else None

def main():
    check_modules()
    jobs = experiments()
    completed = read_completed()
    failures = []

    print("\n========== CONFIGURATION ==========")
    print("Datasets:", DATASETS)
    print("Seeds:", SEEDS)
    print("Base:", BASE)
    print("Grid:", GRID)
    print("Epochs:", EPOCHS)
    print("Unique jobs:", len(jobs))
    print("Output:", OUT, flush=True)

    for idx, job in enumerate(jobs, 1):
        dataset = job["dataset"]
        seed = job["seed"]
        conf = job["conf"]

        key = (
            dataset, seed,
            conf["lr"],
            conf["margin-weight"],
            conf["residual-limit"],
        )

        if key in completed:
            print(
                f"[{idx}/{len(jobs)}] "
                f"SKIP OK {dataset} seed={seed}",
                flush=True
            )
            continue

        tag = (
            f"{dataset}_seed{seed}_"
            f"lr{conf['lr']:.6g}_"
            f"mw{conf['margin-weight']:.6g}_"
            f"rl{conf['residual-limit']:.6g}"
        )
        run_dir = OUT / dataset / tag
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = run_dir / "train.log"

        cmd = [
            sys.executable, "-u", "-m",
            MODULES[dataset],
            "--dataset", dataset,
            "--variant", VARIANT,
            "--seed", str(seed),
            "--epochs", str(EPOCHS),
            "--lr", str(conf["lr"]),
            "--margin-weight",
            str(conf["margin-weight"]),
            "--residual-limit",
            str(conf["residual-limit"]),
            "--outdir", str(run_dir),
        ]

        print(
            f"\n========== [{idx}/{len(jobs)}] ==========\n"
            f"DATASET={dataset} SEED={seed}\n"
            f"LR={conf['lr']} "
            f"MARGIN={conf['margin-weight']} "
            f"RESIDUAL={conf['residual-limit']}\n"
            f"COMMAND={' '.join(cmd)}\n",
            flush=True
        )

        wait_gpu()
        start = time.time()

        try:
            with log_file.open("w") as f:
                f.write("COMMAND: " + " ".join(cmd) + "\n")
                f.flush()

                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True, bufsize=1
                )
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    f.write(line)

                code = proc.wait()

            status = "OK" if code == 0 else "FAILED"
        except Exception as e:
            status = "FAILED"
            with log_file.open("a") as f:
                f.write(f"\nLAUNCH ERROR: {e}\n")

        elapsed = round(time.time() - start, 2)
        val = extract_val_f1(log_file)

        if status == "FAILED":
            failures.append(tag)

        # 每个扫描标签均记录，便于后续绘图
        for param, value in job["scans"]:
            save_result({
                "dataset": dataset,
                "seed": seed,
                "parameter": param,
                "value": value,
                "lr": conf["lr"],
                "margin_weight": conf["margin-weight"],
                "residual_limit": conf["residual-limit"],
                "status": status,
                "best_val_f1": (
                    val if val is not None else ""
                ),
                "seconds": elapsed,
                "log": str(log_file),
            })

        print(
            f"\n[RESULT] {status} "
            f"VAL-F1={val} TIME={elapsed}s",
            flush=True
        )

    print("\n========== ALL JOBS FINISHED ==========")
    print("Results:", SUMMARY)
    print("Failures:", len(failures))
    for x in failures:
        print("[FAILED]", x)

    if failures:
        sys.exit(1)

if __name__ == "__main__":
    main()
