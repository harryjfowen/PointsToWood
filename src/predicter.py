"""Model loading for prediction and for distillation (checkpoint -> network)."""
import os
from collections import OrderedDict

import torch


def _load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    raw_state = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    adjusted_state_dict = OrderedDict()
    for key, value in raw_state.items():
        if key.startswith('module.'):
            key = key[7:]
        adjusted_state_dict[key] = value
    return checkpoint, adjusted_state_dict


def _coerce_stage_kernel_points(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        values = [int(v) for v in value.detach().cpu().view(-1).tolist()]
    elif isinstance(value, (list, tuple)):
        values = [int(v) for v in value]
    else:
        values = [int(value)]

    if len(values) == 1:
        values = values * 3
    elif len(values) != 3:
        raise ValueError(f"Invalid kernel spec in checkpoint: {values}")

    return tuple(values)


def _format_stage_kernel_points(stage_kernel_points):
    if stage_kernel_points is None:
        return "?"
    if stage_kernel_points[0] == stage_kernel_points[1] == stage_kernel_points[2]:
        return str(stage_kernel_points[0])
    return "/".join(str(k) for k in stage_kernel_points)


def _infer_model_config(model_name, checkpoint, state_dict):
    name = (model_name or "").lower()
    saved_cfg = checkpoint.get('model_config', {}) if isinstance(checkpoint, dict) else {}
    distill_cfg = checkpoint.get('distill_config', {}) if isinstance(checkpoint, dict) else {}

    def _count_stage_blocks(stage_prefix: str) -> int:
        block_ids = set()
        prefix = f'{stage_prefix}.residual_blocks.'
        for key in state_dict.keys():
            if not key.startswith(prefix):
                continue
            suffix = key[len(prefix):]
            block_id = suffix.split('.', 1)[0]
            if block_id.isdigit():
                block_ids.add(int(block_id))
        return len(block_ids)

    seg0 = None
    for key in ('seg_head.input_proj.0.weight', 'seg_head.compress.0.weight', 'seg_head.0.weight'):
        candidate = state_dict.get(key, None)
        if isinstance(candidate, torch.Tensor) and candidate.ndim == 3 and candidate.shape[1] % 3 == 0:
            seg0 = candidate
            break
    if seg0 is not None:
        c_base = int(seg0.shape[1] // 3)
    else:
        c_base = int(saved_cfg.get('c_base', distill_cfg.get('student_c', 128 if ('eu' in name or 'global' in name) else 16)))

    sa1_count = _count_stage_blocks('sa1_module')
    sa2_count = _count_stage_blocks('sa2_module')
    sa3_count = _count_stage_blocks('sa3_module')

    if 'model_family' in saved_cfg:
        model_family = str(saved_cfg['model_family'])
    elif sa1_count >= 4 or sa2_count >= 6 or sa3_count >= 2:
        model_family = 'full'
    elif sa1_count > 0 or sa2_count > 0 or sa3_count > 0:
        model_family = 'light'
    else:
        model_family = 'full' if (('eu' in name or 'global' in name) and c_base >= 64) else 'light'

    stage_kernel_points = _coerce_stage_kernel_points(saved_cfg.get('stage_kernel_points'))
    if stage_kernel_points is None:
        inferred_stage_kernel_points = []
        for stage_name in ('sa1_module', 'sa2_module', 'sa3_module'):
            k_tensor = state_dict.get(f'{stage_name}.conv.kernel_points', None)
            if not isinstance(k_tensor, torch.Tensor):
                inferred_stage_kernel_points = []
                break
            inferred_stage_kernel_points.append(int(k_tensor.shape[0]))
        if len(inferred_stage_kernel_points) == 3:
            stage_kernel_points = tuple(inferred_stage_kernel_points)
        else:
            stage_kernel_points = _coerce_stage_kernel_points(
                saved_cfg.get('num_kernel_points', distill_cfg.get('student_kernels', [16, 16, 16]))
            )

    num_kernel_points = int(stage_kernel_points[0])

    has_kernel_dirs = any(k.endswith('conv.kernel_dirs') for k in state_dict.keys())
    learnable_kernels = bool(saved_cfg.get('learnable_kernels', not has_kernel_dirs))
    if 'learnable_kernels' not in saved_cfg and 'student_learnable_kernels' in distill_cfg and model_family == 'light':
        learnable_kernels = bool(distill_cfg['student_learnable_kernels'])

    spatial_mix_lite = bool(saved_cfg.get('spatial_mix_lite', any('spatial_mix_scale' in k for k in state_dict.keys())))
    flash_dim = saved_cfg.get('flash_dim', None)
    if flash_dim is None:
        flash_w = state_dict.get('sa1_module.conv.flashlight_mlp.6.weight')
        flash_dim = int(flash_w.shape[0]) if isinstance(flash_w, torch.Tensor) and flash_w.ndim == 2 else 0
    flash_dim = int(flash_dim)
    memory_efficient_conv = bool(saved_cfg.get('memory_efficient_conv', False))
    sparse_max = bool(saved_cfg.get('sparse_max', True))
    if 'compressed_head' in saved_cfg:
        compressed_head = bool(saved_cfg['compressed_head'])
    else:
        compressed_head = any(k.startswith('seg_head.compress.') for k in state_dict.keys())

    # Infer compressed head dim directly from the compress layer weight shape
    _compress_w = state_dict.get('seg_head.compress.0.weight')
    if _compress_w is not None and isinstance(_compress_w, torch.Tensor):
        compressed_head_dim = int(_compress_w.shape[0])
    else:
        compressed_head_dim = int(saved_cfg.get('compressed_head_dim', 64))

    # Block counts per SA stage — read from checkpoint if present, else infer from state dict
    sa1_blocks = int(saved_cfg.get('sa1_blocks', sa1_count if sa1_count > 0 else (distill_cfg.get('sa1_blocks', 1) if model_family == 'light' else 4)))
    sa2_blocks = int(saved_cfg.get('sa2_blocks', sa2_count if sa2_count > 0 else (distill_cfg.get('sa2_blocks', 2) if model_family == 'light' else 6)))
    sa3_blocks = int(saved_cfg.get('sa3_blocks', sa3_count if sa3_count > 0 else (distill_cfg.get('sa3_blocks', 1) if model_family == 'light' else 2)))

    k_neighbors = int(saved_cfg.get('k_neighbors', distill_cfg.get('student_k_neighbors', 16)))

    # Density options: missing keys (old checkpoints) give the old behaviour.
    radius = float(saved_cfg.get('radius', 0.0))
    spread = bool(saved_cfg.get('spread', False))
    point_norm = bool(saved_cfg.get('point_norm', False))

    # New switches: read the saved config, else infer from the state dict (old checkpoints: all off).
    steer = bool(saved_cfg.get('steer', any('steer_beta' in k for k in state_dict.keys())))
    follow = bool(saved_cfg.get('follow', any('follow_gamma' in k for k in state_dict.keys())))
    fine = bool(saved_cfg.get('fine', any(k.startswith('fine_mlp.') for k in state_dict.keys())))
    loop_w = state_dict.get('sa2_module.loop_offset')
    loops_default = int(loop_w.shape[0]) if isinstance(loop_w, torch.Tensor) and loop_w.ndim == 2 else 1
    loops = int(saved_cfg.get('loops', loops_default))

    return {
        'model_family': model_family,
        'c_base': c_base,
        'k_neighbors': k_neighbors,
        'stage_kernel_points': stage_kernel_points,
        'num_kernel_points': num_kernel_points,
        'learnable_kernels': learnable_kernels,
        'spatial_mix_lite': spatial_mix_lite,
        'flash_dim': flash_dim,
        'memory_efficient_conv': memory_efficient_conv,
        'sparse_max': sparse_max,
        'sa1_blocks': sa1_blocks,
        'sa2_blocks': sa2_blocks,
        'sa3_blocks': sa3_blocks,
        'compressed_head': compressed_head,
        'compressed_head_dim': compressed_head_dim,
        'radius': radius,
        'spread': spread,
        'point_norm': point_norm,
        'steer': steer,
        'follow': follow,
        'loops': loops,
        'fine': fine,
    }


def load_model(model, state_dict):
    model_state = model.state_dict()
    compatible = OrderedDict()
    skipped_shape = []
    for key, value in state_dict.items():
        if key not in model_state:
            continue
        if model_state[key].shape != value.shape:
            skipped_shape.append(key)
            continue
        compatible[key] = value

    missing, unexpected = model.load_state_dict(compatible, strict=False)
    coverage = len(compatible) / max(1, len(model_state))
    print(f"  Checkpoint   loaded {len(compatible)}/{len(model_state)} tensors ({coverage * 100:.1f}%)")
    if skipped_shape:
        print(f"  Checkpoint   skipped {len(skipped_shape)} tensors due to shape mismatch")
    if missing:
        print(f"  Checkpoint   missing {len(missing)} tensors after load")
    if unexpected:
        print(f"  Checkpoint   unexpected {len(unexpected)} tensors in checkpoint")
    return model


def load_inference_model(args, device=None):
    """Load checkpoint, build network, and return a model ready for inference.

    args.model is a file name inside <wdir>/model, or a path to a checkpoint.
    Separated from prediction so callers processing multiple files can load once.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model_path = args.model if os.path.isfile(args.model) else os.path.join(args.wdir, 'model', args.model)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f'No model found at {model_path}')

    checkpoint, checkpoint_state = _load_checkpoint(model_path, device)
    inferred = _infer_model_config(args.model, checkpoint, checkpoint_state)

    if inferred['model_family'] == 'full':
        from src.model import NetFull as Net
        model = Net(
            num_classes=1,
            C=inferred['c_base'],
            num_kernel_points=inferred['stage_kernel_points'],
            learnable_kernels=inferred['learnable_kernels'],
            drop_path_rate=0.0,
            spatial_mix_lite=inferred['spatial_mix_lite'],
            flash_dim=inferred['flash_dim'],
            memory_efficient_conv=inferred['memory_efficient_conv'],
            sparse_max=inferred['sparse_max'],
            compressed_head=inferred['compressed_head'],
            compressed_head_dim=inferred['compressed_head_dim'],
            k_neighbors=inferred['k_neighbors'],
            radius=inferred['radius'],
            spread=inferred['spread'],
            point_norm=inferred['point_norm'],
            steer=inferred['steer'],
            follow=inferred['follow'],
            loops=inferred['loops'],
            fine=inferred['fine'],
            sa2_blocks=inferred['sa2_blocks'],
        ).to(device)
        model_label = "EU/Global"
    else:
        from src.model import NetLight as Net
        model = Net(
            num_classes=1,
            C=inferred['c_base'],
            num_kernel_points=inferred['stage_kernel_points'],
            learnable_kernels=inferred['learnable_kernels'],
            drop_path_rate=0.0,
            spatial_mix_lite=inferred['spatial_mix_lite'],
            sa1_blocks=inferred['sa1_blocks'],
            sa2_blocks=inferred['sa2_blocks'],
            sa3_blocks=inferred['sa3_blocks'],
            k_neighbors=inferred['k_neighbors'],
            flash_dim=inferred['flash_dim'],
            memory_efficient_conv=inferred['memory_efficient_conv'],
            sparse_max=inferred['sparse_max'],
            compressed_head=inferred['compressed_head'],
            compressed_head_dim=inferred['compressed_head_dim'],
            radius=inferred['radius'],
            spread=inferred['spread'],
            point_norm=inferred['point_norm'],
            steer=inferred['steer'],
            follow=inferred['follow'],
            loops=inferred['loops'],
            fine=inferred['fine'],
        ).to(device)
        model_label = "Biome"

    kernel_mode = "learnable" if inferred['learnable_kernels'] else "fixed"
    param_count = sum(p.numel() for p in model.parameters())
    param_str = f"{param_count / 1e6:.2f}M" if param_count >= 1e6 else f"{param_count / 1e3:.1f}K"
    print(
        f"  Model        {model_label} | C={inferred['c_base']} | k={inferred['k_neighbors']} | "
        f"K={_format_stage_kernel_points(inferred['stage_kernel_points'])} | kernels={kernel_mode} | {param_str} params"
    )

    try:
        load_model(model, checkpoint_state)
    except KeyError:
        raise Exception(f'No model loaded at {model_path}')

    # Auto-scale point budget for lighter models once at load time (used when args.batch_size == 0).
    _DEFAULT_MAX_PTS = 32768
    _REF_PARAMS = 20_000_000
    if getattr(args, 'batch_size', 0) == 0 and getattr(args, 'max_points_per_batch', _DEFAULT_MAX_PTS) == _DEFAULT_MAX_PTS:
        _scale = min(_REF_PARAMS / max(param_count, 100_000), 8.0)
        args.max_points_per_batch = int(_DEFAULT_MAX_PTS * _scale)

    model.eval()
    return model
