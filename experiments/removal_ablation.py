"""Controlled removal study for frozen TeCh + Repair + EvidenceResidual.
Run as: python -m experiments.removal_ablation --mode train ...
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evamc import backbone as ad
from evamc import repair_apava_ptb as tr
from evamc import train_topk as md
from evamc import train_apava_ptb as aptrain
from evamc import train_adftd_ptbxl as adtrain
from evamc import masking as msci
from evamc import protocol as official
from evamc.train_adftd_ptbxl import EvidenceResidual

_ORIGINAL_TR = tr.forward_logits
_ORIGINAL_MD = md.classify


def channel_rep(model, xm, mask, ablation):
    # Preserve the frozen backbone and token extraction; only ablate pooling.
    with torch.no_grad():
        tokens = ad.get_channel_tokens(model, xm, mask)
        if ablation == 'wo_osp':
            if tokens.ndim != 3 or tokens.shape[1] != mask.shape[1]:
                raise RuntimeError('Expected channel tokens [B,C,D]; inspect get_channel_tokens before continuing.')
            channel = tokens.mean(dim=1)
            expected = ad.observed_set_pool(tokens, mask)
            if channel.shape != expected.shape:
                raise RuntimeError(f'Unmasked pooling shape {channel.shape} != OSP shape {expected.shape}')
        else:
            channel = ad.observed_set_pool(tokens, mask)
    return channel


def fused_logits(model, xm, mask, temporal_input, ablation):
    channel = channel_rep(model, xm, mask, ablation)
    temporal = model.temporal_encoder(temporal_input).mean(dim=1)
    q = mask.float().mean(dim=1, keepdim=True).to(temporal.dtype)
    z = channel + (temporal if ablation == 'wo_rbr' else q * temporal)
    return model.projector(z)


def forward_apava(model, dataset, xm, mask, xr, use_repair, ablation):
    if dataset != 'APAVA':
        raise ValueError(dataset)
    return fused_logits(model, xm, mask, xr if use_repair else xm, ablation)


def classify_adftd(dataset, model, xm, mask, xr, ablation):
    if dataset != 'ADFTD':
        raise ValueError(dataset)
    return fused_logits(model, xm, mask, xr, ablation)


def install(dataset, ablation):
    tr.forward_logits = _ORIGINAL_TR
    md.classify = _ORIGINAL_MD
    if dataset == 'APAVA':
        tr.forward_logits = lambda model, ds, xm, mask, xr, use_repair: forward_apava(
            model, ds, xm, mask, xr, use_repair, ablation)
    elif dataset == 'ADFTD':
        md.classify = lambda ds, model, xm, mask, xr: classify_adftd(
            ds, model, xm, mask, xr, ablation)
    else:
        raise ValueError(f'Only dual-branch datasets supported: {dataset}')


def train_one(args):
    install(args.dataset, args.ablation)
    root = Path(args.train_root) / args.ablation
    ckpt = root / args.dataset / f'seed{args.seed}' / 'EvidenceMargin_best.pth'
    if ckpt.exists():
        raise FileExistsError(f'Existing checkpoint; will not overwrite: {ckpt}')
    args.variant = 'EvidenceMargin'
    args.outdir = str(root)
    if args.dataset == 'APAVA':
        aptrain.train(args)
    else:
        adtrain.train(args)
    if not ckpt.is_file():
        raise RuntimeError(f'Training finished without expected checkpoint: {ckpt}')
    print('TRAIN FINISHED', args.dataset, args.ablation, args.seed, str(ckpt), flush=True)


@torch.inference_mode()
def test_one(args, dataset, seed):
    install(dataset, args.ablation)
    model, loader, device = official.load_test(dataset, seed)
    model.eval().requires_grad_(False)
    reference, topk = official.build_adapters(dataset, seed, model, loader, device)
    checkpoint = Path(args.train_root) / args.ablation / dataset / f'seed{seed}' / 'EvidenceMargin_best.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(str(checkpoint))
    x0 = next(iter(loader))[0].float().to(device)
    mask0 = torch.ones(x0.shape[0], x0.shape[-1], dtype=torch.bool, device=device)
    nclasses = (tr.forward_logits(model, dataset, x0, mask0, x0, False).shape[-1]
                if dataset == 'APAVA' else md.classify(dataset, model, x0, mask0, x0).shape[-1])
    module = EvidenceResidual(x0.shape[-1], nclasses, conditioned=True,
                              limit=args.residual_limit).to(device)
    module.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    module.eval().requires_grad_(False)
    records = []
    for ratio in args.ratios:
        for mask_seed in args.mask_seeds:
            generator = torch.Generator(device='cpu')
            generator.manual_seed(mask_seed)
            all_y, all_probs = [], []
            for batch in loader:
                x = batch[0].float().to(device)
                y = batch[1].to(device)
                xm, mask = official.apply_test_mask(x, ratio, generator)
                if dataset == 'APAVA':
                    xr, _ = reference(xm, mask)
                    base = tr.forward_logits(model, dataset, xm, mask, xm, False)
                    repaired = tr.forward_logits(model, dataset, xm, mask, xr, True)
                else:
                    xr, _ = reference.repair(xm, mask)
                    _, base = msci.get_base(dataset, model, xm, mask)
                    repaired = md.classify(dataset, model, xm, mask, xr)
                delta = module(xm, mask, base, repaired)
                if torch.any(delta.masked_select(mask[:, None, :]) != 0):
                    raise AssertionError('EvidenceResidual changed observed channels')
                candidate = (tr.forward_logits(model, dataset, xm, mask, xr + delta, True)
                             if dataset == 'APAVA' else md.classify(dataset, model, xm, mask, xr + delta))
                label = official.get_labels(dataset, y, candidate.shape[-1], device)
                all_y.append(label.cpu().numpy())
                all_probs.append(torch.softmax(candidate, dim=-1).cpu().numpy())
            row = dict(dataset=dataset, seed=seed, method=args.ablation,
                       ratio=ratio, mask_seed=mask_seed)
            row.update(official.calculate_metrics(np.concatenate(all_y), np.concatenate(all_probs)))
            records.append(row)
        print(f'{dataset} seed={seed} {args.ablation} ratio={ratio:.0%} TEST done', flush=True)
    del model, loader, reference, topk, module
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(records)


def test_all(args):
    root = Path(args.test_root) / args.ablation
    root.mkdir(parents=True, exist_ok=True)
    paths=[]
    for dataset in args.datasets:
        (root / dataset).mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            path = root / dataset / f'seed{seed}.csv'
            paths.append(path)
            if path.is_file():
                print('SKIP existing result:', path, flush=True)
                continue
            print('START TEST', dataset, args.ablation, seed, flush=True)
            df = test_one(args, dataset, seed)
            tmp=path.with_suffix('.tmp')
            df.to_csv(tmp, index=False)
            tmp.replace(path)
    raw=pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    raw.to_csv(root/'test_raw.csv', index=False)
    fields=['MacroF1', 'Accuracy', 'AUROC']
    by_seed=raw.groupby(['dataset','method','ratio','seed'], as_index=False)[fields].mean()
    by_seed.to_csv(root/'test_by_trainseed.csv', index=False)
    summary=by_seed.groupby(['dataset','method','ratio'])[fields].agg(['mean','std'])
    summary.columns=[f'{m}_{stat}' for m,stat in summary.columns]
    summary=summary.reset_index()
    summary.to_csv(root/'test_summary.csv',index=False)
    print('\n===== REMOVAL ABLATION TEST =====')
    print(summary[['dataset','method','ratio','MacroF1_mean','MacroF1_std']].to_string(index=False))
    print('Result:', root/'test_summary.csv')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode', required=True, choices=['train','test'])
    parser.add_argument('--dataset', choices=['APAVA','ADFTD'], default='APAVA')
    parser.add_argument('--datasets', nargs='+', choices=['APAVA','ADFTD'], default=['APAVA','ADFTD'])
    parser.add_argument('--ablation', required=True, choices=['wo_osp','wo_rbr'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42,43,44,45,46])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--margin-weight', type=float, default=0.1)
    parser.add_argument('--residual-limit', type=float, default=0.5)
    parser.add_argument('--ratios', type=float, nargs='+', default=[0.5,0.7])
    parser.add_argument('--mask-seeds', type=int, nargs='+', default=[2026,2027,2028,2029,2030])
    parser.add_argument('--train-root', default='logs/REMOVAL_ABLATION_TRAIN')
    parser.add_argument('--test-root', default='logs/REMOVAL_ABLATION_TEST')
    args=parser.parse_args()
    if args.mode == 'train':
        train_one(args)
    else:
        test_all(args)


if __name__ == '__main__':
    main()
