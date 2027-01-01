"""Training loop: loss-weighted cubes, AdamW on one learning-rate curve, moving average of the weights,
validation on val plots, per-epoch checkpoints, atomic saves."""
import copy
import csv
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from src.data import SYNTHETIC, Plots, Cubes, Sampler, iter_batches, near_miss, prefetch
from src.loss import segmentation_loss
from src.model import Block
from src.stream import predict_plot, amp_for, CORE, CAP

SEED = 141190
LR_START_DIV = 25          # the curve starts at lr / 25
LR_FINAL_DIV = 1e4         # and ends at lr / 25 / 1e4
WARM_FRACTION = 0.10
BETA_RANGE = (0.85, 0.95)  # beta1 goes down during warm-up and back up
WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
AVERAGE_MAX = 0.999
UNIFORM_FRACTION = 0.10    # first and last share of the epochs: cubes drawn uniformly within a site
VAL_CUBES = 60             # validation cubes per plot, the same ones every epoch
MAX_BAD_RUN = 20           # consecutive skipped batches before the run stops
LOG_EVERY = 25             # batches between progress lines
OUTPUT_EVERY = 10          # epochs between written val and eval plots
WOOD_FLOOR = 32.0          # soft wood-union floor in _score_cubes (~64 cm of twig)
FN_FLOOR = 0.25            # keeps cold true wood (p_wood ~ 0.01) near uniform weight instead of 1/3
TARGET_STEP_POINTS = CAP * 8
BATCH_UNIT = 16384         # granularity when sizing batch points to GPU VRAM
GB_PER_UNIT = 2.3          # measured ~4.9 GB for 32,768 pts (~0.5 GB fixed + ~2.2 GB per 16k pts)
VRAM_FRACTION = 0.68       # target ~68% of VRAM to leave safe headroom for dense cubes and compile


@dataclass
class Config:
    name: str
    root: str
    epochs: int
    cubes: int
    points: int
    accumulate: int
    lr: float
    width: int
    wandb: bool
    compile: bool = False


def auto_batch(device, vram_gb=None):
    """Pick (points, accumulate) to fill ~68% of GPU VRAM while keeping effective step size near
    TARGET_STEP_POINTS. Individual cubes remain capped at CAP (32,768); larger `points` packs more cubes."""
    dev = torch.device(device)
    if vram_gb is None:
        if dev.type != 'cuda':
            return CAP, TARGET_STEP_POINTS // CAP
        vram_gb = torch.cuda.get_device_properties(dev).total_memory / 2 ** 30
    usable_gb = max(0.0, VRAM_FRACTION * vram_gb - 0.5)
    units = max(1, int(usable_gb // GB_PER_UNIT))
    points = min(TARGET_STEP_POINTS, units * BATCH_UNIT)
    accumulate = max(1, round(TARGET_STEP_POINTS / points))
    return points, accumulate


def schedule(progress, lr):
    """Learning rate and beta1 at progress in 0..1 of the run: cosine up over the warm-up, cosine down after."""
    progress = min(max(progress, 0.0), 1.0)
    if progress < WARM_FRACTION:
        t = progress / WARM_FRACTION
        return _cos(lr / LR_START_DIV, lr, t), _cos(BETA_RANGE[1], BETA_RANGE[0], t)
    t = (progress - WARM_FRACTION) / (1 - WARM_FRACTION)
    return _cos(lr, lr / LR_START_DIV / LR_FINAL_DIV, t), _cos(BETA_RANGE[0], BETA_RANGE[1], t)


def _cos(start, end, t):
    """Cosine from start (t = 0) to end (t = 1)."""
    return end + (start - end) * (1 + math.cos(math.pi * t)) / 2


def _plot_files(root, split):
    """Sorted (path, site) of every .ply under data/<split>, sub-folders included (links to files
    followed). The site is the plot's sub-folder, or the plot's own name for a plot directly in the split."""
    base = os.path.join(root, 'data', split)
    found = []
    for folder, _, names in os.walk(base, followlinks=True):
        rel = os.path.relpath(folder, base)
        for name in names:
            if name.endswith('.ply'):
                stem = os.path.splitext(name)[0]
                site = stem if rel == '.' else rel.replace(os.sep, '/')
                found.append((os.path.join(folder, name), site))
    if split != 'eval' and not found:
        raise ValueError(f"no .ply plots in data/{split}")
    seen = {}
    for path, _ in sorted(found):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in seen:
            raise ValueError(f"two plots named {stem} in data/{split}: {seen[stem]} and {path}")
        seen[stem] = path
    return sorted(found)


def _plots(root, split):
    found = _plot_files(root, split)
    return Plots([path for path, _ in found], labelled=True, sites=[site for _, site in found])


def _atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Trainer:
    def __init__(self, cfg, model, resume=False):
        self.cfg = cfg
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.average = copy.deepcopy(self.model).eval()
        self.average.requires_grad_(False)
        self.amp_on, self.amp_dtype = amp_for(self.device)
        self.scaler = torch.amp.GradScaler('cuda') if self.amp_on and self.amp_dtype == torch.float16 else None
        self.train_plots = _plots(cfg.root, 'train')
        self.val_plots = _plots(cfg.root, 'val')
        self.shown = {split: [path for path, _ in _plot_files(cfg.root, split)] for split in ('val', 'eval')}
        self.plot_of_home = torch.as_tensor(self.val_plots.home_plot, device=self.device)
        self.capacity = min(CAP, cfg.points)
        self.val_cubes = Cubes(self.val_plots, np.zeros((len(self.val_plots), 3), np.int64),
                               self.capacity).per_plot(VAL_CUBES, SEED)
        os.makedirs(os.path.join(cfg.root, 'model'), exist_ok=True)
        self.out_dir = os.path.join(cfg.root, 'results', cfg.name)
        self.model_path = os.path.join(cfg.root, 'model', cfg.name + '.pth')
        self.last_path = os.path.join(cfg.root, 'model', cfg.name + '-last.pth')
        self.optimizer = torch.optim.AdamW(self.model.parameter_groups(WEIGHT_DECAY), lr=cfg.lr,
                                           fused=self.device.type == 'cuda')
        self.epoch, self.steps, self.best, self.skipped, self.bad_run = 0, 0, -1.0, 0, 0
        self.draws = cfg.cubes  # cubes drawn per epoch
        self.sampler = Sampler(self.train_plots, self.draws)
        self.table_shown = False
        self.current_lr = schedule(0.0, cfg.lr)[0]
        self.writer = None
        if resume:
            if not os.path.exists(self.last_path):
                raise FileNotFoundError(f"--resume: {self.last_path} does not exist")
            self._load(self.last_path)
        if cfg.compile and self.device.type == 'cuda':
            for net in (self.model, self.average):
                for module in net.modules():
                    if isinstance(module, Block):
                        module.compile(dynamic=True)
        if cfg.wandb:
            import wandb
            wandb.init(project='pointstowood', name=cfg.name, config=vars(cfg))

    def _cut(self, epoch):
        rng = np.random.default_rng(SEED + epoch)
        offsets = rng.integers(0, CORE, size=(len(self.train_plots), 3))
        return Cubes(self.train_plots, offsets, self.capacity)

    def _progress(self, used):
        return (self.epoch + used / self.draws) / self.cfg.epochs

    # ------------------------------------------------------------------ training

    def fit(self, stop_epoch=None):
        """Train until `stop_epoch` epochs are done (default cfg.epochs). Saves after every epoch."""
        stop = self.cfg.epochs if stop_epoch is None else stop_epoch
        try:
            while self.epoch < stop:
                t0 = time.time()
                stats = self._train_epoch()
                val = self.validate()
                self._report(stats, val, time.time() - t0)
                self.epoch += 1
                if val['iou_refl'] > self.best:
                    self.best = val['iou_refl']
                    _atomic_save({'model': self.average.state_dict(), 'width': self.cfg.width}, self.model_path)
                _atomic_save(self._state(), self.last_path)
                if self.epoch % OUTPUT_EVERY == 0 or self.epoch == self.cfg.epochs:
                    self._write_outputs()
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None

    def _train_epoch(self):
        torch.manual_seed(SEED + self.epoch)  # augmentation and dropout repeat on a resumed run
        cubes = self._cut(self.epoch)
        rng = np.random.default_rng(SEED + 10_000 + self.epoch)
        progress = (self.epoch + 0.5) / self.cfg.epochs
        uniform = progress < UNIFORM_FRACTION or progress > 1 - UNIFORM_FRACTION
        order = self.sampler.draw(cubes, uniform, rng)
        if not self.table_shown:
            self._print_sites(cubes)
            self.table_shown = True
        scores = torch.zeros(3, self.train_plots.n_home, dtype=torch.float64, device=self.device)
        self.model.train()
        totals = {k: torch.zeros((), dtype=torch.float64, device=self.device)
                  for k in ('total', 'bce', 'overlap', 'contrast')}
        on_gpu = self.device.type == 'cuda'
        batches = iter_batches(cubes, order, self.cfg.points, train=True, pin=on_gpu)
        group, group_losses, n_batches, used = 0, [], 0, 0
        for batch in (prefetch(batches) if on_gpu else batches):
            batch = batch.to(self.device)
            used += len(batch.home)
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_on):
                logits = self.model(batch)
            total, parts = segmentation_loss(logits, batch.y, batch.core, self.model.contrast,
                                             batch=batch.batch, n_cubes=len(batch.home))
            self._score_cubes(logits.detach(), batch, scores)
            (self.scaler.scale(total) if self.scaler else total).backward()
            for k, v in parts.items():
                totals[k] += v
            totals['total'] += total.detach()
            group_losses.append(total.detach())
            group += 1
            n_batches += 1
            if group == self.cfg.accumulate:
                self._step(group, group_losses, self._progress(used))
                group, group_losses = 0, []
            if n_batches % LOG_EVERY == 0:
                print(f"  step {self.steps} batch {n_batches} loss {totals['total'].item() / n_batches:.4f}",
                      flush=True)
        if group:
            self._step(group, group_losses, self._progress(used))
        self.sampler.update(*scores.cpu())
        self.model.contrast = None
        return {k: (v / max(n_batches, 1)).item() for k, v in totals.items()} | {'batches': n_batches}

    def _score_cubes(self, logits, batch, scores):
        """Adds to each home cell's sums: soft wood-union near-miss score, wood-union error, and 1.
        Skips cubes whose home < 0 (polluted by mix_cubes or destructive reflectance/wood-drop aug)."""
        p_wood = torch.sigmoid(logits.float())
        wood = batch.y > 0.5
        chance = torch.where(wood, p_wood, 1.0 - p_wood)
        nm = near_miss(chance)
        nm = torch.where(wood, torch.maximum(nm, FN_FLOOR * (1.0 - chance)), nm)
        union = torch.where(wood, 1.0, p_wood) * batch.core
        per_cube = torch.zeros(4, len(batch.home), device=logits.device)
        per_cube.index_add_(1, batch.batch,
                            torch.stack([union * nm, union * (1.0 - chance), union, batch.core.float()]))
        valid = (per_cube[3] > 0) & (batch.home >= 0)
        denom = per_cube[2] + WOOD_FLOOR
        out = torch.stack([per_cube[0] / denom, per_cube[1] / denom, torch.ones_like(denom)]) * valid
        scores.index_add_(1, batch.home.clamp(min=0), out.double())

    def _step(self, group, losses, progress):
        """One optimiser step over `group` accumulated batches, at the learning rate of `progress`.
        A non-finite loss drops the group. Without a scaler a non-finite gradient does too; with one,
        the scaler skips those steps itself."""
        params = [p for g in self.optimizer.param_groups for p in g['params'] if p.grad is not None]
        ok = torch.isfinite(torch.stack(losses)).all()
        if self.scaler is None:
            ok = ok & torch.stack([torch.isfinite(p.grad).all() for p in params]).all()
        if not bool(ok):  # one read per optimiser step
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped += group
            self.bad_run += group
            if self.bad_run > MAX_BAD_RUN:
                raise RuntimeError(f"more than {MAX_BAD_RUN} non-finite batches in a row; stopping")
            return
        self.bad_run = 0
        lr, beta1 = schedule(progress, self.cfg.lr)
        for g in self.optimizer.param_groups:
            g['lr'] = lr
            g['betas'] = (beta1, 0.999)
        self.current_lr = lr
        if self.scaler:
            self.scaler.unscale_(self.optimizer)
        torch._foreach_div_([p.grad for p in params], float(group))
        torch.nn.utils.clip_grad_norm_(params, CLIP_NORM)
        if self.scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        decay = min(AVERAGE_MAX, (1 + self.steps) / (10 + self.steps))
        torch._foreach_lerp_(list(self.average.parameters()), list(self.model.parameters()), 1.0 - decay)

    # ------------------------------------------------------------------ validation and outputs

    @torch.no_grad()
    def validate(self):
        """Per plot IoU, precision, recall, F1 and balanced accuracy on core points: with reflectance,
        then with it set to 0."""
        self.average.eval()
        result = {}
        for with_refl in (True, False):
            n = len(self.val_plots)
            tp = torch.zeros(n, dtype=torch.float64, device=self.device)
            fp, fn, tn = torch.zeros_like(tp), torch.zeros_like(tp), torch.zeros_like(tp)
            order = np.arange(len(self.val_cubes))
            for batch in iter_batches(self.val_cubes, order, self.cfg.points, train=False):
                batch = batch.to(self.device)
                if not with_refl:
                    batch.reflectance = torch.zeros_like(batch.reflectance)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_on):
                    logits = self.average(batch)
                pred, truth, core = logits.float() > 0, batch.y > 0.5, batch.core
                plot = self.plot_of_home[batch.home[batch.batch]]
                tp.index_add_(0, plot, (pred & truth & core).double())
                fp.index_add_(0, plot, (pred & ~truth & core).double())
                fn.index_add_(0, plot, (~pred & truth & core).double())
                tn.index_add_(0, plot, (~pred & ~truth & core).double())
            rec = tp / (tp + fn).clamp(min=1)
            tnr = tn / (tn + fp).clamp(min=1)
            result['refl' if with_refl else 'norefl'] = {
                'iou': (tp / (tp + fp + fn).clamp(min=1)).cpu().numpy(),
                'prec': (tp / (tp + fp).clamp(min=1)).cpu().numpy(),
                'rec': rec.cpu().numpy(),
                'f1': (2 * tp / (2 * tp + fp + fn).clamp(min=1)).cpu().numpy(),
                'bal_acc': (0.5 * (rec + tnr)).cpu().numpy()}
        site = np.array([p.site for p in self.val_plots.plots])

        def mean(vals):
            """Mean over the sites of each site's mean: every site has the same say, as in training."""
            return float((np.bincount(site, weights=vals) / np.bincount(site)).mean())

        return {'plots': [p.name for p in self.val_plots.plots],
                'iou_refl': mean(result['refl']['iou']),
                'iou_norefl': mean(result['norefl']['iou']),
                'f1_refl': mean(result['refl']['f1']),
                'bal_acc_refl': mean(result['refl']['bal_acc']),
                'f1_norefl': mean(result['norefl']['f1']),
                'bal_acc_norefl': mean(result['norefl']['bal_acc']),
                **result}

    def _print_sites(self, cubes):
        plots = self.train_plots
        print(f"training sites: {len(plots.site_names)}, plots {len(plots)}, cubes per epoch {self.draws}")
        print(f"  {'site':<28}{'plots':>6}{'cubes':>9}{'with brightness':>17}", flush=True)
        for s, name in enumerate(plots.site_names):
            mine = cubes.site == s
            n_plots = sum(p.site == s for p in plots.plots)
            bright = np.mean(cubes.bright[mine]) if mine.any() else 0.0
            bright = 'made up' if name == SYNTHETIC else f'{100 * bright:.0f} %'
            print(f"  {name:<28}{n_plots:6d}{int(mine.sum()):9d}{bright:>17}", flush=True)

    def _report(self, stats, val, seconds):
        lr = self.current_lr
        print(f"epoch {self.epoch + 1}/{self.cfg.epochs} lr {lr:.2e} loss {stats['total']:.4f} "
              f"bce {stats['bce']:.4f} overlap {stats['overlap']:.4f} contrast {stats['contrast']:.4f} "
              f"batches {stats['batches']} steps {self.steps} skipped {self.skipped} {seconds:.0f}s"
              + (f" WARNING: {self.skipped} batches skipped so far" if self.skipped else ""), flush=True)
        print(f"  {'plot':<14}{'IoU':>7}{'prec':>7}{'rec':>7}   {'IoU no refl':>12}", flush=True)
        r, n = val['refl'], val['norefl']
        for i, name in enumerate(val['plots']):
            print(f"  {name:<14}{r['iou'][i]:7.3f}{r['prec'][i]:7.3f}{r['rec'][i]:7.3f}   {n['iou'][i]:12.3f}",
                  flush=True)
        print(f"  site mean: IoU {val['iou_refl']:.3f}  F1 {val['f1_refl']:.3f}  "
              f"bal_acc {val['bal_acc_refl']:.3f}   IoU no refl {val['iou_norefl']:.3f}", flush=True)
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, 'history.csv')
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(['epoch', 'lr', 'loss', 'bce', 'overlap', 'contrast', 'batches', 'skipped',
                            'iou_refl', 'iou_norefl', 'seconds', 'f1_refl', 'bal_acc_refl'])
            w.writerow([self.epoch + 1, f"{lr:.6g}", f"{stats['total']:.5f}", f"{stats['bce']:.5f}",
                        f"{stats['overlap']:.5f}", f"{stats['contrast']:.5f}", stats['batches'], self.skipped,
                        f"{val['iou_refl']:.5f}", f"{val['iou_norefl']:.5f}", f"{seconds:.1f}",
                        f"{val['f1_refl']:.5f}", f"{val['bal_acc_refl']:.5f}"])
        if self.writer is None:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(os.path.join(self.out_dir, 'tb'))
            except ImportError:
                pass
        if self.writer is not None:
            step = self.epoch + 1
            self.writer.add_scalar('loss', stats['total'], step)
            self.writer.add_scalar('val/wood_iou', val['iou_refl'], step)
            self.writer.add_scalar('val/wood_f1', val['f1_refl'], step)
            self.writer.add_scalar('val/balanced_accuracy', val['bal_acc_refl'], step)
            self.writer.flush()
        if self.cfg.wandb:
            import wandb
            wandb.log({'loss': stats['total'], 'iou_refl': val['iou_refl'], 'iou_norefl': val['iou_norefl'],
                       'lr': lr}, step=self.epoch + 1)

    def _write_outputs(self):
        """Classified copies of the val and eval plots, for looking at."""
        for split, paths in self.shown.items():
            folder = os.path.join(self.out_dir, split)
            os.makedirs(folder, exist_ok=True)
            for path in paths:
                name = os.path.splitext(os.path.basename(path))[0]
                predict_plot(path, os.path.join(folder, name + '-ptw.ply'), self.average, self.device)

    # ------------------------------------------------------------------ state

    def _state(self):
        return {'model': self.average.state_dict(), 'width': self.cfg.width,
                'live': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'scaler': self.scaler.state_dict() if self.scaler else None,
                'epoch': self.epoch, 'steps': self.steps, 'plots': self._plot_list(),
                'n_home': self.train_plots.n_home, 'memory': self.sampler.memory,
                'best': self.best, 'skipped': self.skipped}

    def _plot_list(self):
        """(site, name) of every training plot, in order: the sampler memory is tied to it."""
        return [(self.train_plots.site_names[p.site], p.name) for p in self.train_plots.plots]

    def _load(self, path):
        state = torch.load(path, map_location=self.device)
        if [tuple(p) for p in state['plots']] != self._plot_list() or state['n_home'] != self.train_plots.n_home:
            raise ValueError(f"--resume: the training plots or their home cells changed since {path}; "
                             "the sampler memory does not fit them")
        self.model.load_state_dict(state['live'])
        self.average.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        if self.scaler and state['scaler']:
            self.scaler.load_state_dict(state['scaler'])
        self.epoch, self.steps = state['epoch'], state['steps']
        self.best, self.skipped = state['best'], state['skipped']
        self.sampler.memory = state['memory'].cpu()
