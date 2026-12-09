"""Create paired fixed/entropy NACLIP attention figures for selected images.

This is a visualization-only run. It evaluates only the requested images and
does not calculate or report benchmark metrics.
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def image_specs(value):
    result = []
    for item in value.split(','):
        image_id, class_name = item.strip().split(':', 1)
        result.append((image_id.strip(), class_name.strip()))
    return result


def sliding_positions(length, crop, stride):
    grids = max(length - crop + stride - 1, 0) // stride + 1
    return [max(min(i * stride, length - crop), 0) for i in range(grids)]


def choose_query(gt, target_id, crop_height=224, crop_width=224,
                 stride=112, patch_size=16):
    height, width = gt.shape
    candidates = []
    for top in sliding_positions(height, crop_height, stride):
        for left in sliding_positions(width, crop_width, stride):
            crop = gt[top:min(top + crop_height, height),
                      left:min(left + crop_width, width)]
            grid_h = crop.shape[0] // patch_size
            grid_w = crop.shape[1] // patch_size
            for row in range(grid_h):
                for col in range(grid_w):
                    patch = crop[row * patch_size:(row + 1) * patch_size,
                                 col * patch_size:(col + 1) * patch_size]
                    valid = patch != 255
                    n_valid = int(valid.sum())
                    if n_valid < patch_size * patch_size // 2:
                        continue
                    n_target = int(((patch == target_id) & valid).sum())
                    if n_target == 0:
                        continue
                    purity = n_target / n_valid
                    # Prefer a confidently labeled target patch; then favor
                    # more target pixels and a crop with useful context.
                    candidates.append((purity, n_target, -abs(row - grid_h / 2) - abs(col - grid_w / 2),
                                       top, left, row, col))
    if not candidates:
        raise RuntimeError(f'No valid target-class patch found for class index {target_id}')
    best = max(candidates)
    return best[3], best[4], best[5], best[6], best[0]


def capture_one_attention(model, crop, condition, query_row, query_col):
    import torch
    import torch.nn.functional as F

    visual = model.net.visual
    visual.set_params(visual.arch, visual.attn_strategy, visual.gaussian_std,
                      spatial_bias=condition,
                      guidance_tau=visual.guidance_tau,
                      guidance_temperature=visual.guidance_temperature,
                      guidance_epsilon=visual.guidance_epsilon)
    original_custom_attn = visual.custom_attn
    captured = []

    def wrapped(attn_layer, x, n_patches, return_attn=False, with_attn=False,
                guidance_features=None):
        if return_attn or not with_attn:
            weights = original_custom_attn(
                attn_layer, x, n_patches, return_attn=True,
                guidance_features=guidance_features)
            num_heads = attn_layer.num_heads
            num_tokens, batch_size, embed_dim = x.shape
            head_dim = embed_dim // num_heads
            _, key, _ = F.linear(x, attn_layer.in_proj_weight,
                                 attn_layer.in_proj_bias).chunk(3, dim=-1)
            key = key.contiguous().view(-1, batch_size * num_heads, head_dim).transpose(0, 1)
            raw_logits = torch.bmm(key, key.transpose(1, 2)) * (head_dim ** -0.5)
            raw_probs = torch.softmax(raw_logits[:, 1:, 1:].float(), dim=-1)
            n_patches_only = raw_probs.shape[-1]
            entropy = -(raw_probs * raw_probs.clamp_min(1e-6).log()).sum(dim=-1)
            entropy = (entropy / math.log(n_patches_only)).clamp(0, 1)
            if not (0 <= query_row < n_patches[0] and 0 <= query_col < n_patches[1]):
                raise ValueError(
                    f'Query patch {(query_row, query_col)} is outside the actual '
                    f'{n_patches[0]}x{n_patches[1]} attention grid')
            cache_key = (n_patches, x.device, x.dtype)
            gaussian = visual.addition_cache[cache_key][0, 1:, 1:].float()
            q = query_row * n_patches[1] + query_col
            query_token = q + 1
            patch_attention = weights.reshape(batch_size, num_heads, num_tokens,
                                              num_tokens).mean(dim=1)[0, query_token, 1:]
            entropy_map = entropy.reshape(batch_size, num_heads, *n_patches).mean(dim=1)[0]
            query_entropy = entropy[:, query_token - 1].mean()
            adaptive_bias = (entropy[:, query_token - 1, None] * gaussian[query_token - 1]).mean(dim=0)
            captured.append({
                'attention': patch_attention.detach().float().cpu().reshape(*n_patches).numpy(),
                'entropy_map': entropy_map.detach().float().cpu().numpy(),
                'query_entropy': float(query_entropy.detach().cpu()),
                'adaptive_bias': adaptive_bias.detach().float().cpu().numpy().reshape(*n_patches),
                'grid': tuple(n_patches),
            })
            if return_attn:
                return weights
        return original_custom_attn(attn_layer, x, n_patches,
                                    return_attn=return_attn, with_attn=with_attn,
                                    guidance_features=guidance_features)

    visual.custom_attn = wrapped
    try:
        with torch.no_grad():
            model.net.encode_image(crop, return_all=True)
    finally:
        visual.custom_attn = original_custom_attn
    if len(captured) != 1:
        raise RuntimeError(f'Expected one captured attention call, received {len(captured)}')
    return captured[0]


def draw_query_figure(rgb_crop, fixed, entropy, image_id, class_name, purity, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np

    height, width = fixed['grid']
    # Mark the selected target-class query on the input crop and patch maps.
    query_row, query_col = fixed['query']
    f_map, e_map = fixed['attention'], entropy['attention']
    delta = e_map - f_map
    limit = max(float(np.abs(delta).max()), 1e-5)
    attn_max = max(float(f_map.max()), float(e_map.max()), 1e-5)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), constrained_layout=True)
    panels = [
        (axes[0, 0], rgb_crop, None, 'Dataset crop'),
        (axes[0, 1], f_map, 'magma', 'Fixed Gaussian attention'),
        (axes[0, 2], e_map, 'magma', 'Entropy-adaptive attention'),
        (axes[1, 0], delta, 'RdBu_r', 'Entropy minus fixed attention'),
        (axes[1, 1], entropy['entropy_map'], 'viridis', 'Normalized query entropy'),
        (axes[1, 2], entropy['adaptive_bias'], 'cividis', 'Entropy-scaled Gaussian row'),
    ]
    for ax, image, cmap, title in panels:
        ax.set_title(title, fontsize=11, weight='semibold')
        if cmap is None:
            ax.imshow(image)
            patch_h = image.shape[0] / height
            patch_w = image.shape[1] / width
            ax.add_patch(Rectangle((query_col * patch_w, query_row * patch_h),
                                   patch_w, patch_h,
                                   fill=False, edgecolor='white', linewidth=2.0))
            ax.axis('off')
        elif title == 'Entropy minus fixed attention':
            im = ax.imshow(image, cmap=cmap, vmin=-limit, vmax=limit, origin='upper')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        elif title in {'Fixed Gaussian attention', 'Entropy-adaptive attention'}:
            im = ax.imshow(image, cmap=cmap, vmin=0, vmax=attn_max, origin='upper')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        else:
            im = ax.imshow(image, cmap=cmap, vmin=0, vmax=max(float(np.max(image)), 1e-5),
                           origin='upper')
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if cmap is not None:
            ax.add_patch(Rectangle((query_col - 0.5, query_row - 0.5), 1, 1,
                                   fill=False, edgecolor='white', linewidth=1.8))
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f'{image_id} | query class: {class_name} | normalized entropy: '
                 f'{entropy["query_entropy"]:.3f} | target-patch purity: {purity:.0%}',
                 fontsize=14, weight='bold')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def colorize(labels, palette):
    import numpy as np
    out = np.zeros((*labels.shape, 3), dtype=np.uint8)
    valid = (labels >= 0) & (labels < len(palette))
    out[valid] = palette[labels[valid]]
    out[~valid] = (128, 128, 128)
    return out


def make_overlay(image, labels, palette, alpha=0.48):
    import numpy as np
    return np.clip((1 - alpha) * image.astype(np.float32)
                   + alpha * colorize(labels, palette).astype(np.float32), 0, 255).astype(np.uint8)


def draw_case_studies(rows, output, dataset_name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    columns = ['Dataset image', 'Ground truth', 'Fixed Gaussian',
               'Entropy-adaptive', 'Changed correctness']
    fig, axes = plt.subplots(len(rows), len(columns),
                             figsize=(15, max(4.0, 3.4 * len(rows))),
                             squeeze=False, constrained_layout=True)
    for row_idx, row in enumerate(rows):
        image, gt = row['image'], row['gt']
        axes[row_idx, 0].imshow(image)
        axes[row_idx, 1].imshow(make_overlay(image, gt, row['palette']))
        axes[row_idx, 2].imshow(make_overlay(image, row['fixed'], row['palette']))
        axes[row_idx, 3].imshow(make_overlay(image, row['entropy'], row['palette']))
        valid = gt != 255
        fixed_ok, entropy_ok = row['fixed'] == gt, row['entropy'] == gt
        changed = np.full((*gt.shape, 3), 238, dtype=np.uint8)
        changed[valid & entropy_ok & ~fixed_ok] = (0, 142, 118)  # corrected by entropy
        changed[valid & fixed_ok & ~entropy_ok] = (190, 35, 85)  # new entropy error
        axes[row_idx, 4].imshow(changed)
        for col, title in enumerate(columns):
            if col == 0:
                title = f'{title}\n{row["image_id"]}'
            axes[row_idx, col].set_title(title, fontsize=10, weight='semibold')
            axes[row_idx, col].axis('off')
    fig.suptitle(f'{dataset_name} paired fixed vs. entropy-adaptive predictions (selected images)',
                 fontsize=14, weight='bold')
    fig.text(0.5, 0.005, 'Teal: corrected by entropy adaptation     Rose: newly incorrect under entropy adaptation',
             ha='center', fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['pc59', 'ade20k'], default='pc59')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--images', type=image_specs,
                        default=None)
    parser.add_argument('--attention-classes', default='person,dog',
                        help='Comma-separated target classes for attention maps.')
    args = parser.parse_args(argv)

    if args.images is None:
        if args.dataset == 'pc59':
            args.images = image_specs('2008_001745:person,2008_008695:building,2008_008636:dog')
        else:
            parser.error('--images is required for ADE20K; provide validation image IDs and target classes')

    import numpy as np
    import torch
    from PIL import Image
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.runner import Runner
    from mmseg.registry import DATASETS
    from mmseg.utils import register_all_modules
    import custom_datasets  # noqa: F401
    import naclip  # noqa: F401
    import tools.boundary_metric  # noqa: F401

    data_root = Path(args.data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f'Dataset root not found: {data_root}')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    register_all_modules(init_default_scope=True)
    dataset_name = 'PC59' if args.dataset == 'pc59' else 'ADE20K'
    config_name = 'cfg_context59.py' if args.dataset == 'pc59' else 'cfg_ade20k.py'
    expected_length = 5105 if args.dataset == 'pc59' else 2000
    cfg = Config.fromfile(str(ROOT / 'configs' / config_name))
    cfg.model.update(arch='reduced', attn_strategy='naclip', gaussian_std=5.,
                     pamr_steps=0, spatial_bias='entropy', guidance_tau=0.,
                     guidance_temperature=1., guidance_epsilon=1e-6,
                     patch_phase_ensemble='off')
    cfg.test_dataloader.dataset.data_root = str(data_root)
    cfg.test_dataloader.num_workers = 0
    cfg.test_dataloader.persistent_workers = False
    cfg.default_hooks.pop('visualization', None)
    cfg.work_dir = str(output_dir / 'runner_work')
    runner = Runner.from_cfg(cfg)
    model = runner.model.module if hasattr(runner.model, 'module') else runner.model
    model.eval()
    dataset = runner.test_dataloader.dataset
    dataset.full_init()
    if len(dataset) != expected_length:
        raise RuntimeError(f'Expected {expected_length} {dataset_name} validation images, got {len(dataset)}')
    ids = {Path(dataset.get_data_info(i)['img_path']).stem: i for i in range(len(dataset))}
    missing = [image_id for image_id, _ in args.images if image_id not in ids]
    if missing:
        raise KeyError(f'Image IDs not found in PC59 validation split: {missing}')
    classes = list(dataset.metainfo['classes'])
    palette = np.asarray(dataset.metainfo['palette'], dtype=np.uint8)
    reduce_zero_label = bool(dataset.get_data_info(ids[args.images[0][0]]).get('reduce_zero_label', True))

    def run_prediction(index, condition):
        model.net.visual.set_params('reduced', 'naclip', 5., spatial_bias=condition,
                                    guidance_tau=0., guidance_temperature=1., guidance_epsilon=1e-6)
        item = dataset[index]
        batch = model.data_preprocessor(pseudo_collate([item]), training=False)
        with torch.no_grad():
            result = model.predict(batch['inputs'], batch['data_samples'])[0]
        pred = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.int32)
        return pred

    case_rows = []
    query_records = []
    attention_classes = {name.strip() for name in args.attention_classes.split(',') if name.strip()}
    for image_id, target_name in args.images:
        index = ids[image_id]
        info = dataset.get_data_info(index)
        if target_name not in classes:
            raise KeyError(f'Class {target_name!r} is not in PC59 classes: {classes}')
        target_id = classes.index(target_name)
        with Image.open(info['img_path']) as im:
            original_rgb = np.asarray(im.convert('RGB'))
        with Image.open(info['seg_map_path']) as im:
            raw_gt = np.asarray(im).astype(np.int64)
        if raw_gt.ndim == 3:
            raw_gt = raw_gt[..., 0]
        gt = raw_gt.copy()
        if reduce_zero_label:
            gt[gt == 0] = 255
            gt -= 1
            gt[gt == 254] = 255
        gt = gt.astype(np.int32)

        fixed_pred = run_prediction(index, 'fixed')
        entropy_pred = run_prediction(index, 'entropy')
        if fixed_pred.shape != gt.shape or entropy_pred.shape != gt.shape:
            raise RuntimeError(f'Prediction/annotation shape mismatch for {image_id}: '
                               f'{fixed_pred.shape}, {entropy_pred.shape}, {gt.shape}')
        case_rows.append(dict(image_id=image_id, image=original_rgb, gt=gt,
                              fixed=fixed_pred, entropy=entropy_pred, palette=palette))
        print(f'Finished paired full-image predictions: {image_id}', flush=True)

        if target_name not in attention_classes:
            continue

        # Use the dataset test pipeline's resized and normalized image for an
        # exact NACLIP crop, then choose a high-purity target-class patch.
        item = dataset[index]
        batch = model.data_preprocessor(pseudo_collate([item]), training=False)
        input_tensor = batch['inputs']
        data_sample = batch['data_samples'][0]
        gt_test = data_sample.gt_sem_seg.data.squeeze().detach().cpu().numpy()
        patch_size = model.net.visual.patch_size
        # The data preprocessor may pad inputs beyond the annotation's img_shape.
        # Restrict both tensors to their shared unpadded extent before choosing
        # a query so its grid coordinates match the actual NACLIP crop exactly.
        common_height = min(gt_test.shape[0], input_tensor.shape[-2])
        common_width = min(gt_test.shape[1], input_tensor.shape[-1])
        common_height = (common_height // patch_size) * patch_size
        common_width = (common_width // patch_size) * patch_size
        gt_query = gt_test[:common_height, :common_width]
        input_query = input_tensor[:, :, :common_height, :common_width]
        crop_height = min(224, common_height)
        crop_width = min(224, common_width)
        top, left, qrow, qcol, purity = choose_query(
            gt_query, target_id, crop_height=crop_height,
            crop_width=crop_width, patch_size=patch_size)
        crop = input_query[:, :, top:top + crop_height, left:left + crop_width]
        grid_h, grid_w = crop.shape[-2] // patch_size, crop.shape[-1] // patch_size
        if grid_h < 1 or grid_w < 1:
            raise RuntimeError(f'Expected a non-empty patch grid, got {grid_h}x{grid_w} for {image_id}')
        resized_rgb = np.asarray(Image.fromarray(original_rgb).resize(
            (input_tensor.shape[-1], input_tensor.shape[-2]), Image.Resampling.BILINEAR))
        crop_rgb = resized_rgb[top:top + crop_height, left:left + crop_width]
        fixed_map = capture_one_attention(model, crop, 'fixed', qrow, qcol)
        entropy_map = capture_one_attention(model, crop, 'entropy', qrow, qcol)
        fixed_map['query'] = (qrow, qcol)
        entropy_map['query'] = (qrow, qcol)
        attention_name = f'entropy_{args.dataset}_query_{target_name}_attention.jpg'
        draw_query_figure(crop_rgb, fixed_map, entropy_map, image_id, target_name,
                          purity, output_dir / attention_name)
        query_records.append(dict(image_id=image_id, class_name=target_name,
                                  target_patch_purity=purity, query_row=qrow, query_col=qcol,
                                  normalized_entropy=entropy_map['query_entropy'],
                                  attention_figure=attention_name))
        print(f'Finished attention comparison: {image_id} ({target_name})', flush=True)

    case_study_name = f'entropy_{args.dataset}_segmentation_case_studies.jpg'
    draw_case_studies(case_rows, output_dir / case_study_name, dataset_name)
    (output_dir / 'attention_visualization_summary.json').write_text(
        json.dumps(dict(dataset=dataset_name, images=[x[0] for x in args.images],
                        conditions=['fixed', 'entropy'], pamr_steps=0,
                        query_records=query_records), indent=2), encoding='utf-8')
    print(f'VISUALIZATION_OUTPUT_DIR={output_dir}', flush=True)


if __name__ == '__main__':
    main()
