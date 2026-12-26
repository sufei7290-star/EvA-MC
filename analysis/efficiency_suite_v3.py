"""Full inference-efficiency benchmark; existing checkpoints are read-only."""
import argparse
import gc
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODELS = (
    'TimesNet', 'ModernTCN', 'Medformer',
    'MedGNN', 'MambaSL', 'TeCh', 'EvA-MC'
)
DATASETS = ('APAVA', 'ADFTD', 'PTB', 'PTB-XL')
STAGES = (
    'BasePrediction', 'Repair', 'RepairedPrediction',
    'DEC', 'FinalPrediction'
)


def load_existing():
    src = Path('analysis/efficiency_all_7x4.py')
    if not src.is_file():
        raise FileNotFoundError(
            'Missing existing efficiency script: ' + str(src)
        )
    spec = importlib.util.spec_from_file_location(
        'eva_existing_efficiency', src
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, 'prepare') or not hasattr(mod, 'make_batch'):
        raise RuntimeError('Old script lacks prepare/make_batch')
    return mod


def measure_flops(forward, x, mask, pad):
    import torch

    result = dict(
        profiler_counted_FLOPs_G=None,
        counter_counted_FLOPs_G=None,
        profiler_counted_MACs_G=None,
        flop_status='PARTIAL_OR_UNAVAILABLE',
        profiler_op_count=0,
        flop_notes=''
    )
    notes = []

    try:
        from torch.utils.flop_counter import FlopCounterMode

        with torch.inference_mode(), FlopCounterMode(
            display=False
        ) as counter:
            output = forward(x, mask, pad)
            torch.cuda.synchronize()

        result['counter_counted_FLOPs_G'] = (
            counter.get_total_flops() / 1e9
        )
        del output
    except Exception as exc:
        notes.append('FlopCounterMode: ' + repr(exc)[:180])

    try:
        from torch.profiler import profile, ProfilerActivity

        with torch.inference_mode(), profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ],
            with_flops=True
        ) as prof:
            output = forward(x, mask, pad)
            torch.cuda.synchronize()

        entries = prof.key_averages()

        result['profiler_counted_FLOPs_G'] = sum(
            float(e.flops or 0) for e in entries
        ) / 1e9

        mac_ops = (
            'aten::mm', 'aten::addmm', 'aten::bmm',
            'aten::matmul', 'aten::conv1d',
            'aten::conv2d', 'aten::conv3d',
            'aten::convolution'
        )

        result['profiler_counted_MACs_G'] = sum(
            float(e.flops or 0) / 2
            for e in entries if e.key in mac_ops
        ) / 1e9

        result['profiler_op_count'] = sum(
            str(e.key).startswith('aten::')
            for e in entries
        )
        del output, entries

    except Exception as exc:
        notes.append('torch.profiler: ' + repr(exc)[:180])

    result['flop_notes'] = (
        '; '.join(notes)
        or 'Supported operators only; incomplete FLOPs/MACs'
    )
    return result


def run_cost(args):
    import numpy as np
    import torch

    repo = load_existing()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    torch.set_num_threads(4)

    shape, x0, pad0, forward, params, official = (
        repo.prepare(args)
    )

    x, pad = repo.make_batch(
        x0, pad0, args.batch_size
    )

    generator = torch.Generator(device='cpu')
    generator.manual_seed(args.mask_seed)

    xm, mask = official.apply_test_mask(
        x, args.ratio, generator
    )

    if mask.dtype != torch.bool or xm.shape != x.shape:
        raise RuntimeError('Unexpected mask/input shape')

    gpu = torch.cuda.get_device_name(0)
    cpu_ms, gpu_ms = [], []

    with torch.inference_mode():
        for _ in range(args.warmup):
            output = forward(xm, mask, pad)

        torch.cuda.synchronize()

        if (
            tuple(output.shape)
            != (args.batch_size, shape[2])
            or not torch.isfinite(output).all()
        ):
            raise RuntimeError(
                'Invalid output shape or nonfinite logits'
            )

        del output

        for _ in range(args.repeat):
            start_event = torch.cuda.Event(
                enable_timing=True
            )
            end_event = torch.cuda.Event(
                enable_timing=True
            )

            torch.cuda.synchronize()
            start_cpu = time.perf_counter()
            start_event.record()

            output = forward(xm, mask, pad)

            end_event.record()
            torch.cuda.synchronize()

            cpu_ms.append(
                (time.perf_counter() - start_cpu) * 1000
            )
            gpu_ms.append(
                start_event.elapsed_time(end_event)
            )
            del output

        # Steady-state memory: isolated worker per configuration.
        torch.cuda.synchronize()
        gc.collect()
        baseline_alloc = torch.cuda.memory_allocated()

        peaks = []

        for _ in range(args.memory_repeats):
            torch.cuda.reset_peak_memory_stats()

            output = forward(xm, mask, pad)
            torch.cuda.synchronize()

            peaks.append(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            del output

        flops = measure_flops(
            forward, xm, mask, pad
        )

    median_ms = float(np.median(cpu_ms))
    peak_mb = float(np.median(peaks))

    result = dict(
        kind='model',
        status='OK',
        dataset=args.dataset,
        model=args.model,
        seed=args.seed,
        ratio=args.ratio,
        mask_seed=args.mask_seed,
        batch_size=args.batch_size,
        input_T=shape[0],
        input_C=shape[1],
        device=gpu,
        params_M=params / 1e6,
        latency_CPU_median_ms=median_ms,
        latency_CPU_mean_ms=float(np.mean(cpu_ms)),
        latency_CPU_p95_ms=float(
            np.percentile(cpu_ms, 95)
        ),
        latency_CUDA_median_ms=float(
            np.median(gpu_ms)
        ),
        throughput_samples_s=(
            args.batch_size * 1000 / median_ms
        ),
        memory_baseline_allocated_MB=(
            baseline_alloc / 1024**2
        ),
        memory_peak_allocated_MB=peak_mb,
        memory_incremental_peak_MB=max(
            0.0,
            peak_mb - baseline_alloc / 1024**2
        ),
        memory_peak_allocated_std_MB=(
            float(np.std(peaks, ddof=1))
            if len(peaks) > 1 else 0.0
        ),
        warmup=args.warmup,
        repeat=args.repeat,
        memory_repeats=args.memory_repeats,
        **flops
    )

    print(
        '[OK] {dataset}/{model} ratio={ratio:.0%} '
        'B={batch_size} Params={params_M:.3f}M '
        'CPU={latency_CPU_median_ms:.3f}ms '
        'GPU={latency_CUDA_median_ms:.3f}ms '
        'Peak={memory_peak_allocated_MB:.1f}MB'
        .format(**result),
        flush=True
    )
    return result


def make_stage_parts(dataset, backbone, reference, module):
    import torch
    from evamc import masking as old
    from evamc import repair_apava_ptb as expand
    from evamc import train_topk as mcdt

    def run(x, mask, record=False):
        events = (
            [
                torch.cuda.Event(enable_timing=True)
                for _ in range(6)
            ] if record else None
        )

        if events:
            events[0].record()

        if dataset in ('ADFTD', 'PTB-XL'):
            base = old.get_base(
                dataset, backbone, x, mask
            )[1]
        else:
            base = expand.forward_logits(
                backbone, dataset,
                x, mask, x, False
            )

        if events:
            events[1].record()

        if dataset in ('ADFTD', 'PTB-XL'):
            xr, _ = reference.repair(x, mask)
        else:
            xr, _ = reference(x, mask)

        if events:
            events[2].record()

        if dataset in ('ADFTD', 'PTB-XL'):
            repaired = mcdt.classify(
                dataset, backbone, x, mask, xr
            )
        else:
            repaired = expand.forward_logits(
                backbone, dataset,
                x, mask, xr, True
            )

        if events:
            events[3].record()

        delta = module(
            x, mask, base, repaired
        )

        if events:
            events[4].record()

        if dataset in ('ADFTD', 'PTB-XL'):
            final = mcdt.classify(
                dataset, backbone,
                x, mask, xr + delta
            )
        else:
            final = expand.forward_logits(
                backbone, dataset,
                x, mask, xr + delta, True
            )

        if events:
            events[5].record()

        return final, events

    return run


def run_stage(args):
    import numpy as np
    import torch
    from evamc import backbone as ad
    from evamc import masking as old
    from evamc import protocol as official
    from evamc.evaluate import load_evidence

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')

    if args.dataset in ('ADFTD', 'PTB-XL'):
        backbone, loader, device = old.load(
            args.dataset, args.seed, 'VAL'
        )
    else:
        backbone, loader, device = ad.load_model(
            args.dataset, args.seed, 0, 'VAL'
        )

    backbone = (
        backbone.to('cuda:0')
        .eval().requires_grad_(False)
    )

    sample = next(iter(loader))[0].float().to('cuda:0')

    reference, topk = official.build_adapters(
        args.dataset, args.seed,
        backbone, loader, sample.device
    )

    del topk

    reference = (
        reference.to('cuda:0')
        .eval().requires_grad_(False)
    )

    module = load_evidence(
        args.dataset,
        args.seed,
        'EvidenceMargin',
        backbone,
        loader,
        sample.device
    )

    module = (
        module.to('cuda:0')
        .eval().requires_grad_(False)
    )

    n = (
        args.batch_size + len(sample) - 1
    ) // len(sample)

    x = sample.repeat(
        n, 1, 1
    )[:args.batch_size].contiguous()

    generator = torch.Generator(device='cpu')
    generator.manual_seed(args.mask_seed)

    xm, mask = official.apply_test_mask(
        x, args.ratio, generator
    )

    fn = make_stage_parts(
        args.dataset, backbone, reference, module
    )

    gpu_stage = []
    cpu_total = []

    with torch.inference_mode():
        for _ in range(args.warmup):
            output, _ = fn(xm, mask)

        torch.cuda.synchronize()

        if (
            output.shape[0] != args.batch_size
            or not torch.isfinite(output).all()
        ):
            raise RuntimeError('Bad staged model output')

        del output

        for _ in range(args.stage_repeat):
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            output, events = fn(
                xm, mask, record=True
            )

            torch.cuda.synchronize()

            cpu_total.append(
                (time.perf_counter() - t0) * 1000
            )

            gpu_stage.append([
                events[i].elapsed_time(events[i + 1])
                for i in range(5)
            ])

            del output, events

    gpu_stage = np.asarray(gpu_stage)

    result = dict(
        kind='stage',
        status='OK',
        dataset=args.dataset,
        model='EvA-MC',
        seed=args.seed,
        ratio=args.ratio,
        mask_seed=args.mask_seed,
        batch_size=args.batch_size,
        input_T=sample.shape[1],
        input_C=sample.shape[2],
        staged_e2e_CPU_median_ms=float(
            np.median(cpu_total)
        ),
        staged_total_CUDA_median_ms=float(
            np.median(gpu_stage.sum(axis=1))
        ),
        backbone_params_M=sum(
            p.numel() for p in backbone.parameters()
        ) / 1e6,
        repair_params_M=sum(
            p.numel() for p in reference.parameters()
        ) / 1e6,
        dec_params_M=sum(
            p.numel() for p in module.parameters()
        ) / 1e6,
        stage_repeat=args.stage_repeat
    )

    for i, name in enumerate(STAGES):
        result[
            'stage_' + name + '_CUDA_mean_ms'
        ] = float(np.mean(gpu_stage[:, i]))

        result[
            'stage_' + name + '_CUDA_std_ms'
        ] = (
            float(np.std(gpu_stage[:, i], ddof=1))
            if len(gpu_stage) > 1 else 0.0
        )

        result[
            'stage_' + name + '_CUDA_pct'
        ] = float(
            np.mean(
                gpu_stage[:, i]
                / gpu_stage.sum(axis=1)
            ) * 100
        )

    print(
        '[OK STAGE] {dataset} ratio={ratio:.0%} '
        'B={batch_size} '
        'stageGPU={staged_total_CUDA_median_ms:.3f}ms'
        .format(**result),
        flush=True
    )

    return result


def job_path(root, phase, dataset, model, ratio, batch):
    return (
        root / 'jobs' / phase / dataset / model
        / f'r{round(ratio * 100)}_b{batch}.json'
    )


def run_worker(args):
    target = job_path(
        Path(args.outdir),
        args.phase, args.dataset, args.model,
        args.ratio, args.batch_size
    )
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        if args.phase == 'model':
            result = run_cost(args)
        else:
            result = run_stage(args)
    except Exception as exc:
        result = dict(
            kind=args.phase,
            status='FAILED',
            dataset=args.dataset,
            model=args.model,
            seed=args.seed,
            ratio=args.ratio,
            batch_size=args.batch_size,
            error=repr(exc),
            traceback=traceback.format_exc()[-6000:]
        )
        print(
            result['traceback'],
            file=sys.stderr,
            flush=True
        )

    temp = target.with_suffix('.json.tmp')
    temp.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding='utf-8'
    )
    temp.replace(target)

    if result['status'] != 'OK':
        sys.exit(2)


def run_all(args):
    import pandas as pd

    root = Path(args.outdir)
    root.mkdir(parents=True, exist_ok=True)

    jobs = [
        ('model', dataset, model, ratio, batch)
        for dataset in DATASETS
        for model in MODELS
        for ratio in args.ratios
        for batch in args.batch_sizes
    ]

    jobs += [
        ('stage', dataset, 'EvA-MC', ratio, batch)
        for dataset in DATASETS
        for ratio in args.ratios
        for batch in args.batch_sizes
    ]

    successful = 0
    failed_count = 0

    for index, (phase, dataset, model, ratio, batch) in enumerate(
        jobs, 1
    ):
        result_path = job_path(
            root, phase, dataset, model, ratio, batch
        )

        if result_path.is_file() and not args.force:
            try:
                old = json.loads(
                    result_path.read_text(encoding='utf-8')
                )
                if old.get('status') == 'OK':
                    successful += 1
                    print(
                        f'[{index}/{len(jobs)}] SKIP '
                        f'{phase} {dataset}/{model} '
                        f'{ratio:.0%} B={batch}',
                        flush=True
                    )
                    continue
            except Exception:
                pass

        print(
            f'[{index}/{len(jobs)}] START '
            f'{phase} {dataset}/{model} '
            f'{ratio:.0%} B={batch}',
            flush=True
        )

        logfile = (
            root / 'logs'
            / f'{phase}_{dataset}_{model}_'
              f'r{round(ratio*100)}_b{batch}.log'
        )
        logfile.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, '-u',
            str(Path(__file__).resolve()),
            '--worker',
            '--phase', phase,
            '--dataset', dataset,
            '--model', model,
            '--seed', str(args.seed),
            '--ratio', str(ratio),
            '--batch-size', str(batch),
            '--warmup', str(args.warmup),
            '--repeat', str(args.repeat),
            '--stage-repeat', str(args.stage_repeat),
            '--memory-repeats', str(args.memory_repeats),
            '--mask-seed', str(args.mask_seed),
            '--vendor-root', args.vendor_root,
            '--external-root', args.external_root,
            '--outdir', str(root)
        ]

        env = os.environ.copy()
        env['PYTHONPATH'] = (
            str(Path.cwd())
            + os.pathsep
            + env.get('PYTHONPATH', '')
        )
        env['OMP_NUM_THREADS'] = '4'
        env['MKL_NUM_THREADS'] = '4'

        with logfile.open(
            'w', encoding='utf-8'
        ) as output_file:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env
            )

            for line in process.stdout:
                print(line, end='', flush=True)
                output_file.write(line)
                output_file.flush()

            code = process.wait()

        if code == 0:
            successful += 1
        else:
            failed_count += 1
            print(
                f'[FAILED JOB] {phase} '
                f'{dataset}/{model} '
                f'{ratio:.0%} B={batch}',
                flush=True
            )

        if index % 10 == 0:
            print(
                f'PROGRESS {index}/{len(jobs)} '
                f'OK={successful} FAILED={failed_count}',
                flush=True
            )

    records = []

    for phase, dataset, model, ratio, batch in jobs:
        path = job_path(
            root, phase, dataset, model, ratio, batch
        )

        if path.is_file():
            try:
                row = json.loads(
                    path.read_text(encoding='utf-8')
                )
            except Exception as exc:
                row = dict(
                    kind=phase, status='FAILED',
                    dataset=dataset, model=model,
                    ratio=ratio, batch_size=batch,
                    error=repr(exc)
                )
        else:
            row = dict(
                kind=phase, status='FAILED',
                dataset=dataset, model=model,
                ratio=ratio, batch_size=batch,
                error='No result JSON'
            )

        records.append(row)

    frame = pd.DataFrame(records)

    # All jobs can succeed, leaving no error column.
    if 'error' not in frame.columns:
        frame['error'] = ''

    frame.to_csv(root / 'all_jobs.csv', index=False)

    model_rows = frame[
        (frame.kind == 'model')
        & (frame.status == 'OK')
    ]
    model_rows.to_csv(
        root / 'efficiency_summary.csv',
        index=False
    )

    stage_rows = frame[
        (frame.kind == 'stage')
        & (frame.status == 'OK')
    ]
    stage_rows.to_csv(
        root / 'eva_stage_summary.csv',
        index=False
    )

    failures = frame[frame.status != 'OK'][
        ['kind', 'dataset', 'model',
         'ratio', 'batch_size', 'error']
    ]
    failures.to_csv(
        root / 'failed_jobs.csv', index=False
    )

    with (
        root / 'failed_jobs.txt'
    ).open('w', encoding='utf-8') as f:
        for row in failures.itertuples(index=False):
            f.write(
                f'{row.kind}\t{row.dataset}\t'
                f'{row.model}\t{row.ratio}\t'
                f'{row.batch_size}\t{row.error}\n'
            )

    print('\n========== ALL FINISHED ==========')
    print('Total jobs:', len(frame))
    print('Successful:', int((frame.status == 'OK').sum()))
    print('Failed:', len(failures))
    print('Main:', root / 'efficiency_summary.csv')
    print('Stages:', root / 'eva_stage_summary.csv')
    print('Failures:', root / 'failed_jobs.txt')
    print(
        'FLOPs/MACs are counted for supported '
        'operators only; not complete model costs.'
    )

    if len(failures):
        sys.exit(2)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--worker', action='store_true')
    parser.add_argument(
        '--phase', choices=['model', 'stage'],
        default='model'
    )
    parser.add_argument(
        '--model', choices=MODELS, default='TeCh'
    )
    parser.add_argument(
        '--dataset', choices=DATASETS, default='APAVA'
    )

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ratio', type=float, default=0.5)
    parser.add_argument(
        '--ratios', nargs='+', type=float,
        default=[0.1, 0.3, 0.5, 0.7]
    )
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument(
        '--batch-sizes', nargs='+', type=int,
        default=[1, 32]
    )

    parser.add_argument(
        '--mask-seed', type=int, default=2026
    )
    parser.add_argument(
        '--warmup', type=int, default=30
    )
    parser.add_argument(
        '--repeat', type=int, default=100
    )
    parser.add_argument(
        '--memory-repeats', type=int, default=5
    )
    parser.add_argument(
        '--stage-repeat', type=int, default=60
    )
    parser.add_argument(
        '--force', action='store_true'
    )

    parser.add_argument(
        '--vendor-root',
        default=str(
            Path.home() / 'sf/CDC_Baselines_Sources'
        )
    )
    parser.add_argument(
        '--external-root',
        default='logs/CDC_EXTERNAL_RETRAIN_V1'
    )
    parser.add_argument(
        '--outdir',
        default='logs/EvA_MC_EFFICIENCY_COMPLETE_V3'
    )

    args = parser.parse_args()

    if args.worker:
        run_worker(args)
    else:
        run_all(args)


if __name__ == '__main__':
    main()
