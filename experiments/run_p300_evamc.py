"""P300 standalone experiment; run from the EvA-MC project root.
Uses repository models.TeCh.Model; original source definitions copied verbatim below
so unrelated dataset loaders/checkpoints are not imported.
"""
import argparse, random, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'experiments' else Path(__file__).resolve().parent))
from models.TeCh import Model

# From experiments/train_repair_only.py
class ChannelRepair(nn.Module):
    """根据有效通道及掩码预测缺失通道，只替换缺失位置。"""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, 1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, 9, padding=4),
            nn.GELU(),
            nn.Conv1d(hidden, channels, 1),
        )

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, mask):
        b, t, c = x.shape

        availability = mask[:, :, None].to(
            x.dtype
        ).expand(b, c, t)

        inp = torch.cat(
            [x.transpose(1, 2), availability],
            dim=1
        )

        predicted = self.net(inp).transpose(1, 2)

        missing = (~mask)[:, None, :].to(x.dtype)

        repaired = x + missing * predicted
        return repaired, predicted

# From experiments/train_cdc_evidence.py
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def evidence_logits(s):
    s = s.detach()
    return torch.tanh(s - s.mean(dim=-1, keepdim=True))

class EvidenceResidual(nn.Module):
    """Patient-signal residual, optionally conditioned on observed logits.

    Unlike TopK, there is no attention, donor selection or generic gate.
    At inference only the actually observed signals and predicted logits are used.
    """

    def __init__(self, channels, classes, conditioned=True, hidden=64, limit=0.5):
        super().__init__()
        self.conditioned = conditioned
        self.limit = limit
        self.encoder = nn.Sequential(
            nn.Conv1d(channels * 2, hidden, 1), nn.GELU(),
            nn.Conv1d(hidden, hidden, 9, padding=4), nn.GELU(),
        )
        self.conditioner = nn.Sequential(
            nn.Linear(3 * classes + 1, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * hidden),
        )
        self.output = nn.Conv1d(hidden, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, xm, mask, base_logits, repair_logits):
        b, t, c = xm.shape
        if mask.shape != (b, c) or mask.dtype != torch.bool:
            raise ValueError("mask must be bool [B,C], True=observed")
        availability = mask[:, :, None].to(xm.dtype).expand(b, c, t)
        h = self.encoder(torch.cat([xm.transpose(1, 2), availability], dim=1))
        if self.conditioned:
            features = torch.cat([
                evidence_logits(base_logits), evidence_logits(repair_logits),
                evidence_logits(repair_logits - base_logits),
                mask.float().mean(dim=1, keepdim=True),
            ], dim=1)
            gamma, beta = self.conditioner(features).chunk(2, dim=1)
            h = h * (1 + 0.1 * torch.tanh(gamma[:, :, None])) + beta[:, :, None]
        delta = self.limit * torch.tanh(self.output(h))
        return (delta * (~mask)[:, :, None].to(xm.dtype)).transpose(1, 2)

def margin_loss(full_logits, repair_logits, candidate_logits, y):
    """Target: recover margin removed by masking, on teacher-correct samples.

    Full-view logits are used ONLY during training and detached throughout.
    """
    with torch.no_grad():
        full = full_logits.detach()
        rep = repair_logits.detach()
        rival_scores = rep.clone()
        rival_scores.scatter_(1, y[:, None], -torch.inf)
        rival = rival_scores.argmax(dim=1, keepdim=True)
        yi = y[:, None]
        mf = full.gather(1, yi) - full.gather(1, rival)
        mr = rep.gather(1, yi) - rep.gather(1, rival)
        target_gain = (mf - mr).clamp(min=0, max=2.0)
        valid = ((full.argmax(1) == y)[:, None] & (target_gain > 0)).float()
    mc = candidate_logits.gather(1, yi) - candidate_logits.gather(1, rival)
    actual_gain = mc - mr
    loss = (F.relu(target_gain - actual_gain) * valid).sum() / valid.sum().clamp(min=1)
    return loss, valid.mean().item()

# From experiments/train_msci_probe.py
def random_missing(x, generator):
    B, T, C = x.shape
    rates = torch.tensor(
        [0.1, 0.3, 0.5, 0.7]
    )

    selected = torch.randint(
        len(rates), (B,), generator=generator
    )
    k = (rates[selected] * C + 0.5).long()
    k = k.clamp(1, C - 1)

    scores = torch.rand(
        B, C, generator=generator
    )
    rank = scores.argsort(dim=1).argsort(dim=1)

    mask = (rank >= k[:, None]).to(x.device)

    return x * mask[:, None, :].to(x.dtype), mask

# From experiments/train_sa_mscr_pool_apava.py
def get_channel_tokens(
    model,
    x,
    channel_mask,
):
    embedded = model.channel_encoder[0](
        x
    )

    tokens = model.channel_encoder[1](
        embedded,
        token_mask=channel_mask
    )

    return tokens

def mca_pool(
    tokens,
    mask,
):
    if mask is None:
        return tokens.mean(
            dim=1
        )

    mask_f = mask.to(
        dtype=tokens.dtype
    ).unsqueeze(-1)

    return (
        (tokens * mask_f).sum(dim=1)
        /
        mask_f.sum(dim=1).clamp_min(1.0)
    )

RATIOS = [0.1, 0.3, 0.5, 0.7]
VAL_RATIOS = [0.3, 0.5, 0.7]
VAL_SEEDS = [4101, 4102, 4103]
METRICS = ['MacroF1', 'Accuracy', 'AUROC']
DEFAULT_DATA = 'dataset/P300_EvAMC_prepared/P300_EvAMC/P300_event_dataset.npz'

def dual(model, xm, mask, xr):
    # Same APAVA dual-branch route as train_repair_expand.forward_logits.
    with torch.no_grad():
        hc = mca_pool(get_channel_tokens(model, xm, mask), mask)
    ht = model.temporal_encoder(xr).mean(dim=1)
    return model.projector(hc + mask.float().mean(1, keepdim=True).to(ht.dtype) * ht)

def read_data(path):
    with np.load(path, allow_pickle=False) as d:
        splits = {s: (torch.from_numpy(d[f'X_{s}'].astype(np.float32)), torch.from_numpy(d[f'y_{s}'].astype(np.int64))) for s in ('train','val','test')}
        masks = d['mask_test'].copy()
        seeds = d['mask_seeds'].tolist(); ratios = d['missing_ratios'].tolist()
    assert seeds == list(range(2026,2031)) and np.allclose(ratios,RATIOS)
    assert masks.shape == (5,4,len(splits['test'][0]),20)
    assert np.isin(masks,[0,1]).all()
    assert np.array_equal(masks.sum(-1),np.broadcast_to(np.array([18,14,10,6])[None,:,None],masks.shape[:-1]))
    for s,n in [('train',3000),('val',600),('test',1500)]:
        x,y=splits[s]; assert x.shape==(n,200,20) and y.shape==(n,)
        assert torch.isfinite(x).all() and set(y.unique().tolist())=={0,1}
        print(f'[DATA] {s} {tuple(x.shape)} labels={torch.bincount(y).tolist()}',flush=True)
    return splits,torch.from_numpy(masks.astype(bool))

def make_mask(n,ratio,seed):
    g=torch.Generator().manual_seed(seed)
    k=int(20*ratio+0.5)
    return torch.rand(n,20,generator=g).argsort(1).argsort(1)>=k

def build_model(args):
    # APAVA backbone width, layer counts, patch length and dropout; no temporal
    # reversal or other augmentation for event-locked ERP signals.
    return Model(SimpleNamespace(seq_len=200,enc_in=20,num_class=2,d_model=256,
                v_layer=6,t_layer=6,patch_len=1,dropout=0.,augmentations='none'))

def metrics(y,p):
    y=y.numpy(); p=p.numpy(); pred=p.argmax(1)
    return dict(MacroF1=100*f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),
                Accuracy=100*accuracy_score(y,pred),AUROC=100*roc_auc_score(y,p[:,1]),
                TargetRecall=100*((pred[y==1]==1).mean()))

def freeze(m):
    m.eval().requires_grad_(False); return m

def load_best(m,path,dev):
    m.load_state_dict(torch.load(path,map_location=dev,weights_only=True)); return m

@torch.no_grad()
def evaluate(model,repair,dec,split,mask,bs,dev,methods):
    x,y=split; probs={k:[] for k in methods}
    model.eval()
    if repair is not None: repair.eval()
    if dec is not None: dec.eval()
    for start in range(0,len(y),bs):
        a=x[start:start+bs].to(dev); m=mask[start:start+bs].to(dev)
        xm=a*m[:,None,:].to(a.dtype)
        out={}
        if 'TeCh' in methods: out['TeCh']=model(xm)
        if any(k!='TeCh' for k in methods):
            base=dual(model,xm,m,xm); out['Base']=base
            if repair is not None:
                xr,_=repair(xm,m); rep=dual(model,xm,m,xr); out['Repair']=rep
                if dec is not None:
                    delta=dec(xm,m,base,rep)
                    assert torch.count_nonzero(delta*m[:,None,:])==0
                    out['EvA-MC']=dual(model,xm,m,xr+delta)
        for k in methods: probs[k].append(out[k].softmax(1).cpu())
    return {k:metrics(y,torch.cat(v)) for k,v in probs.items()}

def val_score(model,repair,dec,split,bs,dev,stage):
    if stage=='TeCh':
        return evaluate(model,None,None,split,torch.ones(len(split[1]),20,dtype=torch.bool),bs,dev,['TeCh'])['TeCh']['MacroF1']
    method='Repair' if stage=='Repair' else 'EvA-MC'
    return float(np.mean([evaluate(model,repair,dec,split,make_mask(len(split[1]),r,s),bs,dev,[method])[method]['MacroF1'] for r in VAL_RATIOS for s in VAL_SEEDS]))

def train_stage(stage,model,repair,dec,splits,args,seed,dev,out):
    module={'TeCh':model,'Repair':repair,'DEC':dec}[stage]
    epochs={'TeCh':args.backbone_epochs,'Repair':args.repair_epochs,'DEC':args.dec_epochs}[stage]
    lr=1e-4 if stage=='TeCh' else 1e-3
    opt=torch.optim.Adam(module.parameters(),lr=lr) if stage=='TeCh' else torch.optim.AdamW(module.parameters(),lr=lr,weight_decay=1e-4)
    # Same class-balanced classification objective for all stages. No test statistics.
    counts=torch.bincount(splits['train'][1],minlength=2).float()
    weight=(counts.sum()/(2*counts)).to(dev)
    loss_fn=nn.CrossEntropyLoss(weight=weight)
    path=out/f'{stage}_best.pth'; history=[]; best=-float('inf'); stale=0
    if args.resume and path.exists() and (out/f'{stage}_history.csv').exists():
        print(f'[RESUME] {path}',flush=True); return load_best(module,path,dev)
    for ep in range(1,epochs+1):
        epochseed=seed*1000+ep; set_seed(epochseed)
        g=torch.Generator().manual_seed(epochseed)
        loader=DataLoader(TensorDataset(*splits['train']),batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(epochseed),num_workers=0)
        module.train(); losses=[]
        if stage!='TeCh': model.eval()
        if stage=='DEC': repair.eval()
        for step,(x,y) in enumerate(loader,1):
            x=x.to(dev); y=y.to(dev); opt.zero_grad(set_to_none=True)
            if stage=='TeCh': loss=loss_fn(model(x),y)
            else:
                xm,m=random_missing(x,g)
                if stage=='Repair':
                    xr,_=repair(xm,m); loss=loss_fn(dual(model,xm,m,xr),y)
                else:
                    with torch.no_grad():
                        xr,_=repair(xm,m); base=dual(model,xm,m,xm); rep=dual(model,xm,m,xr)
                        full=dual(model,x,torch.ones_like(m),x)
                    delta=dec(xm,m,base,rep); cand=dual(model,xm,m,xr+delta)
                    lm,_=margin_loss(full,rep,cand,y); loss=loss_fn(cand,y)+0.1*lm
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss: {stage}')
            loss.backward(); nn.utils.clip_grad_norm_(module.parameters(),5.0); opt.step()
            losses.append(loss.item())
            if step==1 or step%10==0 or step==len(loader):
                print(f'[{stage}] seed={seed} epoch={ep}/{epochs} batch={step}/{len(loader)} loss={loss.item():.4f}',flush=True)
        score=val_score(model,repair,dec,splits['val'],args.batch_size,dev,stage)
        history.append(dict(epoch=ep,loss=np.mean(losses),VAL_MacroF1=score))
        print(f'[{stage}] seed={seed} epoch={ep}/{epochs} VAL-MacroF1={score:.3f}',flush=True)
        if score>best:
            best=score; stale=0; torch.save(module.state_dict(),path)
        else: stale+=1
        if stage=='TeCh' and stale>=args.patience: break
    pd.DataFrame(history).to_csv(out/f'{stage}_history.csv',index=False)
    return load_best(module,path,dev)

def smoke(splits,args,dev):
    set_seed(42); model=build_model(args).to(dev); repair=ChannelRepair(20).to(dev); dec=EvidenceResidual(20,2,conditioned=True,limit=0.5).to(dev)
    x=splits['train'][0][:4].to(dev); y=splits['train'][1][:4].to(dev)
    z=model(x); assert z.shape==(4,2); F.cross_entropy(z,y).backward()
    freeze(model); xm,m=random_missing(x,torch.Generator().manual_seed(42))
    xr,_=repair(xm,m); F.cross_entropy(dual(model,xm,m,xr),y).backward()
    assert repair.net[-1].weight.grad is not None and torch.isfinite(repair.net[-1].weight.grad).all()
    freeze(repair)
    with torch.no_grad():
        xr,_=repair(xm,m); base=dual(model,xm,m,xm); rep=dual(model,xm,m,xr); full=dual(model,x,torch.ones_like(m),x)
    delta=dec(xm,m,base,rep); assert torch.count_nonzero(delta*m[:,None,:])==0
    cand=dual(model,xm,m,xr+delta); lm,_=margin_loss(full,rep,cand,y); (F.cross_entropy(cand,y)+0.1*lm).backward()
    assert dec.output.weight.grad is not None and torch.isfinite(dec.output.weight.grad).all()
    print('[PASS] TeCh / Repair / DEC forward + backward; observed channels unchanged. No test inference.',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default=DEFAULT_DATA); p.add_argument('--outdir',default='logs/P300_EVAMC_V1'); p.add_argument('--seeds',type=int,nargs='+',default=[42]); p.add_argument('--batch-size',type=int,default=128); p.add_argument('--backbone-epochs',type=int,default=40); p.add_argument('--patience',type=int,default=20); p.add_argument('--repair-epochs',type=int,default=5); p.add_argument('--dec-epochs',type=int,default=5); p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu'); p.add_argument('--smoke',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds): p.error('duplicate seeds')
    dev=torch.device(a.device); print('[DEVICE]',dev,flush=True)
    splits,masks=read_data(a.data)
    if a.smoke: smoke(splits,a,dev); return
    root=Path(a.outdir); root.mkdir(parents=True,exist_ok=True)
    config={k:v for k,v in vars(a).items() if k not in ('seeds','resume','smoke','device')}
    config.update(data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),weighted_ce=True,augmentation='none',backbone='APAVA dual branch d=256, 6+6 layers',dec_margin_weight=.1,dec_residual_limit=.5)
    config_file=root/'protocol.json'
    if config_file.exists() and json.loads(config_file.read_text())!=config: raise RuntimeError('Protocol differs from existing run; use a new --outdir')
    config_file.write_text(json.dumps(config,indent=2))
    for seed in a.seeds:
        out=root/f'seed{seed}'; out.mkdir(exist_ok=True); set_seed(seed)
        model=build_model(a).to(dev)
        train_stage('TeCh',model,None,None,splits,a,seed,dev,out); freeze(model)
        set_seed(seed); repair=ChannelRepair(20).to(dev)
        train_stage('Repair',model,repair,None,splits,a,seed,dev,out); freeze(repair)
        set_seed(seed); dec=EvidenceResidual(20,2,conditioned=True,limit=.5).to(dev)
        train_stage('DEC',model,repair,dec,splits,a,seed,dev,out); freeze(dec)
        rows=[]
        for j,r in enumerate(RATIOS):
            for i,s in enumerate(range(2026,2031)):
                values=evaluate(model,repair,dec,splits['test'],masks[i,j],a.batch_size,dev,['TeCh','Base','Repair','EvA-MC'])
                for method,v in values.items(): rows.append(dict(dataset='P300',seed=seed,ratio=r,mask_seed=s,method=method,**v))
            print(f'[TEST] seed={seed} ratio={r:.0%} done',flush=True)
        pd.DataFrame(rows).to_csv(out/'test_raw.csv',index=False)
    raw=pd.concat([pd.read_csv(root/f'seed{s}'/'test_raw.csv') for s in a.seeds],ignore_index=True)
    assert len(raw)==len(a.seeds)*4*5*4
    raw.to_csv(root/'test_raw.csv',index=False)
    per=raw.groupby(['method','ratio','seed'],as_index=False)[METRICS+['TargetRecall']].mean(); per.to_csv(root/'test_by_trainseed.csv',index=False)
    summary=per.groupby(['method','ratio'])[METRICS+['TargetRecall']].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.reset_index(); summary.to_csv(root/'test_summary.csv',index=False)
    print(f'\n[SUMMARY] seeds={a.seeds}; one seed has undefined SD.\n'+summary.round(3).to_string(index=False),flush=True)
    print('[SAVED]',root,flush=True)

if __name__=='__main__': main()
