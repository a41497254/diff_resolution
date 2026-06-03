"""Train two-stream model. Single split, or Stratified K-fold CV via --folds."""
import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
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
    """Val metrics on the fusion head (used for early stop / best selection)."""
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss(reduction='sum')
    for rgb, hsi, y in loader:
        rgb, hsi, y = rgb.to(device), hsi.to(device), y.to(device)
        _, _, lf = model(rgb, hsi)
        loss_sum += ce(lf, y).item()
        correct += (lf.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def decision_weights(model, loader, device, K):
    """Per-class training accuracy per head -> decision weights u (K,3). Paper eq.8."""
    model.eval()
    ys, ph, pr, pf = [], [], [], []
    for rgb, hsi, y in loader:
        rgb, hsi = rgb.to(device), hsi.to(device)
        lh, lr, lf = model(rgb, hsi)
        ph.append(lh.argmax(1).cpu()); pr.append(lr.argmax(1).cpu()); pf.append(lf.argmax(1).cpu())
        ys.append(y)
    ys, ph, pr, pf = (torch.cat(x) for x in (ys, ph, pr, pf))
    a = torch.zeros(K, 3)
    for i in range(K):
        m = ys == i
        if m.sum() == 0:
            continue
        a[i, 0] = (ph[m] == i).float().mean()
        a[i, 1] = (pr[m] == i).float().mean()
        a[i, 2] = (pf[m] == i).float().mean()
    u = (a + 1e-5) / (a.sum(1, keepdim=True) + 1e-5)
    return u.to(device)


@torch.no_grad()
def eval_all(model, loader, device, u):
    """Test all 4 outputs: hsi / rgb / fusion heads + weighted decision fusion."""
    model.eval()
    ys, Ph, Pr, Pf, Pd = [], [], [], [], []
    for rgb, hsi, y in loader:
        rgb, hsi = rgb.to(device), hsi.to(device)
        lh, lr, lf = model(rgb, hsi)
        O = u[:, 0] * lh.softmax(1) + u[:, 1] * lr.softmax(1) + u[:, 2] * lf.softmax(1)
        Ph.append(lh.argmax(1).cpu()); Pr.append(lr.argmax(1).cpu())
        Pf.append(lf.argmax(1).cpu()); Pd.append(O.argmax(1).cpu())
        ys.append(y)
    y = torch.cat(ys).numpy()
    ph, pr, pf, pd = (torch.cat(x).numpy() for x in (Ph, Pr, Pf, Pd))
    acc = lambda p: float((p == y).mean())
    return {'hsi': acc(ph), 'rgb': acc(pr), 'fusion': acc(pf), 'decision': acc(pd),
            'y': y, 'pred_fusion': pf, 'pred_decision': pd}


def run_split(tr, va, te, cmap, args, device, out_dir, tag, use_wandb):
    """Train + eval one split. Returns (best_val_acc, test_loss, test_acc)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mean, std = compute_hsi_stats(tr)
    save_stats(mean, std, out_dir / 'stats.npz')
    print(f'[{tag}] train={len(tr)} val={len(va)} test={len(te)}')

    tr_ds = PairsDataset(tr, cmap, mean, std, augment=True)
    va_ds = PairsDataset(va, cmap, mean, std, augment=False)
    te_ds = PairsDataset(te, cmap, mean, std, augment=False)
    tre_ds = PairsDataset(tr, cmap, mean, std, augment=False)   # clean train pass for decision weights
    tr_dl = DataLoader(tr_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=False)
    va_dl = DataLoader(va_ds, args.batch, shuffle=False, num_workers=args.workers)
    te_dl = DataLoader(te_ds, args.batch, shuffle=False, num_workers=args.workers)
    tre_dl = DataLoader(tre_ds, args.batch, shuffle=False, num_workers=args.workers)

    model = TwoStream(num_classes=len(cmap), fusion=args.fusion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss()

    if use_wandb:
        cfg = dict(vars(args))
        cfg.update(num_classes=len(cmap), n_train=len(tr), n_val=len(va), n_test=len(te),
                   device=device, tag=tag, n_params=sum(p.numel() for p in model.parameters()))
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=tag,
                   group=args.exp, config=cfg, dir=str(out_dir), reinit=True)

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
            lh, lr, lf = model(rgb, hsi)
            loss = ce(lf, y) + args.lam_aux * (ce(lh, y) + ce(lr, y))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * y.size(0)
            tc += (lf.argmax(1) == y).sum().item()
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
    u = decision_weights(model, tre_dl, device, len(cmap))
    res = eval_all(model, te_dl, device, u)
    print(f'[{tag}] test acc | hsi {res["hsi"]:.4f} rgb {res["rgb"]:.4f} '
          f'fusion {res["fusion"]:.4f} decision {res["decision"]:.4f} (best val {best_va:.4f})')
    names = [n for n, _ in sorted(cmap.items(), key=lambda x: x[1])]
    labels = list(range(len(names)))
    rep_f = classification_report(res['y'], res['pred_fusion'], labels=labels,
                                  target_names=names, digits=4, zero_division=0)
    rep_d = classification_report(res['y'], res['pred_decision'], labels=labels,
                                  target_names=names, digits=4, zero_division=0)
    cm_d = confusion_matrix(res['y'], res['pred_decision'], labels=labels)
    with open(out_dir / 'test.txt', 'w') as f:
        f.write(f'best_val_acc={best_va:.4f}\n')
        f.write(f'test_acc hsi={res["hsi"]:.4f} rgb={res["rgb"]:.4f} '
                f'fusion={res["fusion"]:.4f} decision={res["decision"]:.4f}\n\n')
        f.write('[fusion head]\n' + rep_f + '\n\n[decision fusion]\n' + rep_d + '\n')
        f.write('\ndecision confusion_matrix (rows=true, cols=pred):\n')
        f.write('labels: ' + ' '.join(names) + '\n')
        f.write(np.array2string(cm_d))
    if use_wandb:
        wandb.summary['best_val_acc'] = best_va
        for k in ('hsi', 'rgb', 'fusion', 'decision'):
            wandb.summary[f'test_acc_{k}'] = res[k]
        wandb.log({'test/confusion_matrix': wandb.plot.confusion_matrix(
            y_true=res['y'], preds=res['pred_decision'], class_names=names)})
        wandb.finish()
    return best_va, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domains', nargs='+', default=['MaiLiao_6'])
    ap.add_argument('--exp', default='poc_m6')
    ap.add_argument('--fusion', default='concat', choices=['concat', 'sum', 'max'])
    ap.add_argument('--folds', type=int, default=1, help='>1 = Stratified K-fold CV')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--lam_aux', type=float, default=0.01, help='aux loss weight on hsi/rgb heads')
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no_wandb', action='store_true', help='disable wandb (on by default)')
    ap.add_argument('--wandb_project', default='two-stream-rgb-hsi')
    ap.add_argument('--wandb_entity', default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    out_root = Path('runs') / args.exp
    out_root.mkdir(parents=True, exist_ok=True)

    items, c2d = list_pairs(DATA_ROOT, args.domains)
    min_count = 2 if len(args.domains) >= 2 else 1
    if min_count > 1:
        n0 = len(items)
        items, kept = filter_shared(items, c2d, min_count)
        print(f'[filter] kept {len(kept)} classes shared by >= {min_count} domains: {sorted(kept)}')
        print(f'[filter] pairs {n0} -> {len(items)}')
    cmap = build_class_map(items)
    save_class_map(cmap, out_root / 'class_map.json')
    print(f'[data] {len(items)} pairs, {len(cmap)} classes from {args.domains}')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_wandb = (not args.no_wandb) and (wandb is not None)

    if args.folds <= 1:
        tr, va, te = split_items(items, args.seed)
        run_split(tr, va, te, cmap, args, device, out_root, args.exp, use_wandb)
        return

    labels = [c for _, _, c in items]
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows = []
    for i, (trv_idx, te_idx) in enumerate(skf.split(np.arange(len(items)), labels)):
        trv = [items[j] for j in trv_idx]
        te = [items[j] for j in te_idx]
        tr, va = train_test_split(trv, test_size=0.125, stratify=[c for _, _, c in trv],
                                  random_state=args.seed)
        best_va, res = run_split(tr, va, te, cmap, args, device,
                                 out_root / f'fold{i}', f'{args.exp}_f{i}', use_wandb)
        rows.append([i, best_va, res['hsi'], res['rgb'], res['fusion'], res['decision']])

    arr = np.array([r[1:] for r in rows])          # (folds, 5): val,hsi,rgb,fusion,decision
    mean, std = arr.mean(0), arr.std(0)
    cols = ['best_val_acc', 'hsi', 'rgb', 'fusion', 'decision']
    print(f'[CV] {args.folds}-fold | ' + ' | '.join(
        f'{c} {mean[j]:.4f}+/-{std[j]:.4f}' for j, c in enumerate(cols)))
    with open(out_root / 'cv_summary.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['fold'] + cols)
        w.writerows(rows)
        w.writerow(['mean'] + list(mean))
        w.writerow(['std'] + list(std))


if __name__ == '__main__':
    main()
