"""Train two-stream model. POC single domain or merged multi domain."""
import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from dataset import (PairsDataset, build_class_map, compute_hsi_stats,
                     filter_shared, list_pairs, save_class_map, save_stats)
from model import TwoStream

try:
    import wandb
except ImportError:
    wandb = None

DATA_ROOT = '/mnt/d/diff_resolution/output_dual_256'


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def split_items(items, seed=42):
    labels = [c for _, _, c in items]
    tr, te = train_test_split(items, test_size=0.2, stratify=labels, random_state=seed)
    tr_lab = [c for _, _, c in tr]
    tr, va = train_test_split(tr, test_size=0.125, stratify=tr_lab, random_state=seed)  # 0.125 of 0.8 = 0.1
    return tr, va, te


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss(reduction='sum')
    for rgb, hsi, y in loader:
        rgb, hsi, y = rgb.to(device), hsi.to(device), y.to(device)
        logits = model(rgb, hsi)
        loss_sum += ce(logits, y).item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    ys, ps = [], []
    for rgb, hsi, y in loader:
        rgb, hsi = rgb.to(device), hsi.to(device)
        logits = model(rgb, hsi)
        ps.append(logits.argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domains', nargs='+', default=['MaiLiao_6'])
    ap.add_argument('--exp', default='poc_m6')
    ap.add_argument('--mode', default='both', choices=['both', 'rgb', 'hsi'])
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--lam', type=float, default=0.02, help='fusion L2 lambda')
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no_wandb', action='store_true', help='disable wandb (on by default)')
    ap.add_argument('--wandb_project', default='two-stream-rgb-hsi')
    ap.add_argument('--wandb_entity', default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path('runs') / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)

    items, c2d = list_pairs(DATA_ROOT, args.domains)
    min_count = 2 if len(args.domains) >= 2 else 1
    if min_count > 1:
        n0 = len(items)
        items, kept = filter_shared(items, c2d, min_count)
        print(f'[filter] kept {len(kept)} classes shared by >= {min_count} domains: {sorted(kept)}')
        print(f'[filter] pairs {n0} -> {len(items)}')
    cmap = build_class_map(items)
    save_class_map(cmap, out_dir / 'class_map.json')
    print(f'[data] {len(items)} pairs, {len(cmap)} classes from {args.domains}')

    tr, va, te = split_items(items, args.seed)
    mean, std = compute_hsi_stats(tr)
    save_stats(mean, std, out_dir / 'stats.npz')
    print(f'[split] train={len(tr)} val={len(va)} test={len(te)}')

    tr_ds = PairsDataset(tr, cmap, mean, std, augment=True)
    va_ds = PairsDataset(va, cmap, mean, std, augment=False)
    te_ds = PairsDataset(te, cmap, mean, std, augment=False)
    tr_dl = DataLoader(tr_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=False)
    va_dl = DataLoader(va_ds, args.batch, shuffle=False, num_workers=args.workers)
    te_dl = DataLoader(te_ds, args.batch, shuffle=False, num_workers=args.workers)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TwoStream(num_classes=len(cmap), mode=args.mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    use_wandb = (not args.no_wandb) and (wandb is not None)
    if use_wandb:
        cfg = dict(vars(args))
        cfg.update(num_classes=len(cmap), n_train=len(tr), n_val=len(va), n_test=len(te),
                   device=device, n_params=sum(p.numel() for p in model.parameters()))
        wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                   name=args.exp, config=cfg, dir=str(out_dir))

    log_path = out_dir / 'log.csv'
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr'])

    best_va = -1.0
    wait = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tl = tc = tn = 0
        for rgb, hsi, y in tr_dl:
            rgb, hsi, y = rgb.to(device), hsi.to(device), y.to(device)
            logits = model(rgb, hsi)
            loss = ce(logits, y)
            if args.mode == 'both':
                loss = loss + args.lam * model.fusion_l2()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * y.size(0)
            tc += (logits.argmax(1) == y).sum().item()
            tn += y.size(0)
        sched.step()
        tr_loss, tr_acc = tl / tn, tc / tn
        va_loss, va_acc = evaluate(model, va_dl, device)
        lr = opt.param_groups[0]['lr']
        print(f'ep {ep:3d} | tr loss {tr_loss:.4f} acc {tr_acc:.4f} | va loss {va_loss:.4f} acc {va_acc:.4f} | lr {lr:.2e}')
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([ep, tr_loss, tr_acc, va_loss, va_acc, lr])
        if use_wandb:
            wandb.log({'epoch': ep, 'train/loss': tr_loss, 'train/acc': tr_acc,
                       'val/loss': va_loss, 'val/acc': va_acc, 'lr': lr})

        if va_acc > best_va:
            best_va = va_acc
            wait = 0
            torch.save({'model': model.state_dict(), 'classes': cmap, 'args': vars(args)}, out_dir / 'best.pt')
        else:
            wait += 1
            if wait >= args.patience:
                print(f'[early stop] no val_acc improvement {args.patience} epochs')
                break

    ckpt = torch.load(out_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    te_loss, te_acc = evaluate(model, te_dl, device)
    print(f'[test] loss {te_loss:.4f} acc {te_acc:.4f} (best val {best_va:.4f})')
    y_true, y_pred = collect(model, te_dl, device)
    names = [n for n, _ in sorted(cmap.items(), key=lambda x: x[1])]
    report = classification_report(y_true, y_pred, labels=list(range(len(names))),
                                   target_names=names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    print(report)
    with open(out_dir / 'test.txt', 'w') as f:
        f.write(f'test_loss={te_loss:.4f}\ntest_acc={te_acc:.4f}\nbest_val_acc={best_va:.4f}\n\n')
        f.write(report + '\n\nconfusion_matrix (rows=true, cols=pred):\n')
        f.write('labels: ' + ' '.join(names) + '\n')
        f.write(np.array2string(cm))
    if use_wandb:
        wandb.summary['best_val_acc'] = best_va
        wandb.summary['test_loss'] = te_loss
        wandb.summary['test_acc'] = te_acc
        wandb.log({'test/confusion_matrix': wandb.plot.confusion_matrix(
            y_true=y_true, preds=y_pred, class_names=names)})
        wandb.save(str(out_dir / 'class_map.json'))
        wandb.save(str(out_dir / 'stats.npz'))
        wandb.finish()


if __name__ == '__main__':
    main()
