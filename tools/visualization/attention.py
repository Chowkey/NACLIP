"""Render paired attention maps and segmentation overlays for selected validation images."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.run_comparison import PAIRS

VISUAL_PAIRS = {
    'kk': (*PAIRS['kk'], 'KK', 'KK + shared neighbors'),
    'gaussian': (*PAIRS['gaussian'], 'Fixed Gaussian', 'Gaussian + shared neighbors'),
    'entropy': ('fixed', 'entropy', 'Fixed Gaussian', 'Entropy-adaptive'),
}


def image_specs(value):
    result = []
    for item in value.split(','):
        image_id, _, class_name = item.partition(':')
        if not image_id.strip() or not class_name.strip():
            raise argparse.ArgumentTypeError('Use image_id:class pairs separated by commas.')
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


def capture_attention(model, crop, condition):
    import torch

    visual = model.net.visual
    visual.set_params(visual.arch, visual.attn_strategy, visual.gaussian_std, spatial_bias=condition)
    original = visual.custom_attn

    captured = []

    def capture(*args, **kwargs):
        output, weights = original(*args, **kwargs, with_attn=True)
        captured.append(weights)
        return output

    with torch.inference_mode(), patch.object(visual, 'custom_attn', side_effect=capture):
        model.net.encode_image(crop, return_all=True)
    if len(captured) != 1:
        raise RuntimeError(f'Expected one final attention call, got {len(captured)}')
    return captured[0]


def draw_query_figure(rgb_crop, control, method, bonus, query, labels, image_id, class_name, purity, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import numpy as np

    height, width = control.shape
    query_row, query_col = query
    delta = 100 * (method - control)
    limit = max(float(np.abs(delta).max()), 1e-5)
    attn_max = max(float(control.max()), float(method.max()), 1e-5)
    panels = [
        (rgb_crop, None, 'Dataset crop', None, None, None),
        (control, 'magma', labels[0], 0, attn_max, 'Attention weight'),
        (method, 'magma', labels[1], 0, attn_max, 'Attention weight'),
        (delta, 'RdBu_r', 'Method minus control', -limit, limit, 'Percentage points'),
    ]
    if bonus is not None:
        panels.insert(2, (bonus, 'cividis', 'Shared-neighbor bonus', 0, 1, 'Logit bonus'))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.9), constrained_layout=True)
    for ax, (panel, cmap, title, vmin, vmax, legend) in zip(axes, panels):
        ax.set_title(title, fontsize=11)
        artist = ax.imshow(panel, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        if cmap is None:
            ph, pw = panel.shape[0] / height, panel.shape[1] / width
        else:
            fig.colorbar(artist, ax=ax, fraction=0.046, pad=0.03, label=legend)
            ph, pw = 1, 1
        ax.add_patch(Rectangle((query_col * pw - .5, query_row * ph - .5), pw, ph,
                               fill=False, edgecolor='white', linewidth=1.8))
        ax.set_axis_off()
    fig.suptitle(f'{image_id} | {class_name} | target-patch purity: {purity:.0%}', fontsize=13)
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


def draw_case_studies(rows, output, dataset_name, labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    columns = ['Dataset image', 'Ground truth', *labels, 'Changed correctness']
    fig, axes = plt.subplots(len(rows), len(columns),
                             figsize=(15, max(4.0, 3.4 * len(rows))),
                             squeeze=False, constrained_layout=True)
    for row_idx, row in enumerate(rows):
        image, gt = row['image'], row['gt']
        axes[row_idx, 0].imshow(image)
        axes[row_idx, 1].imshow(make_overlay(image, gt, row['palette']))
        axes[row_idx, 2].imshow(make_overlay(image, row['control'], row['palette']))
        axes[row_idx, 3].imshow(make_overlay(image, row['method'], row['palette']))
        valid = gt != 255
        control_ok, method_ok = row['control'] == gt, row['method'] == gt
        changed = np.full((*gt.shape, 3), 238, dtype=np.uint8)
        changed[valid & method_ok & ~control_ok] = (0, 142, 118)
        changed[valid & control_ok & ~method_ok] = (190, 35, 85)
        axes[row_idx, 4].imshow(changed)
        for col, title in enumerate(columns):
            if col == 0:
                title = f'{title}\n{row["image_id"]}'
            axes[row_idx, col].set_title(title, fontsize=10, weight='semibold')
            axes[row_idx, col].axis('off')
    fig.suptitle(f'{dataset_name} selected segmentation predictions',
                 fontsize=14, weight='bold')
    fig.text(0.5, 0.005, 'Teal = corrected by the method     Rose = newly incorrect under the method',
             ha='center', fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['pc59', 'ade20k'], default='pc59')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--pair', choices=VISUAL_PAIRS, default='kk')
    parser.add_argument('--images', type=image_specs)
    parser.add_argument('--attention-classes',
                        help='Limit attention maps to these comma-separated classes.')
    args = parser.parse_args(argv)

    if args.images is None:
        if args.dataset == 'pc59':
            args.images = image_specs('2008_001745:person,2008_008695:building,2008_008636:dog')
        else:
            parser.error('--images is required for ADE20K; provide validation image IDs and target classes')

    # Colab's inline backend is only available in its notebook kernel.
    os.environ['MPLBACKEND'] = 'Agg'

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
    from clip.spatial_bias import shared_neighbor_bonus

    data_root = Path(args.data_root).resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f'Dataset root not found: {data_root}')
    output_dir = Path(args.output_dir).resolve()
    os.chdir(ROOT)
    output_dir.mkdir(parents=True, exist_ok=True)
    register_all_modules(init_default_scope=True)
    dataset_name = 'PC59' if args.dataset == 'pc59' else 'ADE20K'
    config_name = 'cfg_context59.py' if args.dataset == 'pc59' else 'cfg_ade20k.py'
    cfg = Config.fromfile(str(ROOT / 'configs' / config_name))
    control, method, *labels = VISUAL_PAIRS[args.pair]
    cfg.model.update(arch='reduced', attn_strategy='naclip', gaussian_std=5.,
                     pamr_steps=0, spatial_bias=control, patch_phase_ensemble='off')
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
    ids = {Path(dataset.get_data_info(i)['img_path']).stem: i for i in range(len(dataset))}
    missing = [image_id for image_id, _ in args.images if image_id not in ids]
    if missing:
        raise KeyError(f'Image IDs not found in {dataset_name} validation split: {missing}')
    classes = list(dataset.metainfo['classes'])
    palette = np.asarray(dataset.metainfo['palette'], dtype=np.uint8)
    def run_prediction(index, condition):
        model.net.visual.set_params('reduced', 'naclip', 5., spatial_bias=condition)
        item = dataset[index]
        batch = model.data_preprocessor(pseudo_collate([item]), training=False)
        with torch.no_grad():
            result = model.predict(batch['inputs'], batch['data_samples'])[0]
        pred = result.pred_sem_seg.data.squeeze().detach().cpu().numpy().astype(np.int32)
        return pred

    case_rows = []
    query_records = []
    attention_classes = {name.strip() for name in args.attention_classes.split(',')} if args.attention_classes else None
    for image_id, target_name in args.images:
        index = ids[image_id]
        info = dataset.get_data_info(index)
        if target_name not in classes:
            raise KeyError(f'Class {target_name!r} is not in {dataset_name} classes: {classes}')
        target_id = classes.index(target_name)
        with Image.open(info['img_path']) as im:
            original_rgb = np.asarray(im.convert('RGB'))
        with Image.open(info['seg_map_path']) as im:
            raw_gt = np.asarray(im).astype(np.int64)
        if raw_gt.ndim == 3:
            raw_gt = raw_gt[..., 0]
        gt = raw_gt.copy()
        if info.get('reduce_zero_label', True):
            gt[gt == 0] = 255
            gt -= 1
            gt[gt == 254] = 255
        gt = gt.astype(np.int32)

        control_pred = run_prediction(index, control)
        method_pred = run_prediction(index, method)
        if control_pred.shape != gt.shape or method_pred.shape != gt.shape:
            raise RuntimeError(f'Prediction/annotation shape mismatch for {image_id}')
        case_rows.append(dict(image_id=image_id, image=original_rgb, gt=gt,
                              control=control_pred, method=method_pred, palette=palette))
        print(f'Finished paired segmentation: {image_id}', flush=True)

        if attention_classes is not None and target_name not in attention_classes:
            continue

        item = dataset[index]
        batch = model.data_preprocessor(pseudo_collate([item]), training=False)
        input_tensor = batch['inputs']
        img_height, img_width = batch['data_samples'][0].img_shape[:2]
        patch_size = model.net.visual.patch_size
        patch_height = (img_height // patch_size) * patch_size
        patch_width = (img_width // patch_size) * patch_size
        if min(patch_height, patch_width) == 0:
            raise RuntimeError(f'Image {image_id} is smaller than one CLIP patch.')
        # MMSeg loads annotations after resizing the image. Align the annotation
        # with the resized image before choosing a query on the CLIP patch grid.
        image_size = (img_width, img_height)
        resized_gt = Image.fromarray(gt.astype(np.uint8)).resize(image_size, Image.Resampling.NEAREST)
        gt_query = np.asarray(resized_gt)[:patch_height, :patch_width]
        crop_height, crop_width = min(224, patch_height), min(224, patch_width)
        top, left, qrow, qcol, purity = choose_query(
            gt_query, target_id, crop_height=crop_height,
            crop_width=crop_width, patch_size=patch_size)
        crop = input_tensor[:, :, top:top + crop_height, left:left + crop_width]
        resized_rgb = np.asarray(Image.fromarray(original_rgb).resize(image_size, Image.Resampling.BILINEAR))
        crop_rgb = resized_rgb[top:top + crop_height, left:left + crop_width]
        query = (qrow, qcol)
        control_weights = capture_attention(model, crop, control)
        method_weights = capture_attention(model, crop, method)
        grid = (crop_height // patch_size, crop_width // patch_size)
        token = qrow * grid[1] + qcol + 1

        def query_map(weights):
            return weights[:, token, 1:].float().mean(0).cpu().reshape(grid).numpy()

        bonus_map = None if args.pair == 'entropy' else query_map(shared_neighbor_bonus(control_weights))
        attention_name = f'{image_id}_class{target_id}_attention.jpg'
        draw_query_figure(crop_rgb, query_map(control_weights), query_map(method_weights),
                          bonus_map, query, labels, image_id,
                          target_name, purity, output_dir / attention_name)
        query_records.append(dict(image_id=image_id, class_name=target_name,
                                  target_patch_purity=purity, query_row=qrow, query_col=qcol,
                                  attention_figure=attention_name))
        print(f'Finished attention comparison: {image_id} ({target_name})', flush=True)

    draw_case_studies(case_rows, output_dir / 'segmentation_comparison.jpg', dataset_name, labels)
    (output_dir / 'attention_visualization_summary.json').write_text(
        json.dumps(dict(dataset=dataset_name, images=[x[0] for x in args.images],
                        conditions=[control, method], pamr_steps=0,
                        query_records=query_records), indent=2), encoding='utf-8')
    print(f'VISUALIZATION_OUTPUT_DIR={output_dir}', flush=True)


if __name__ == '__main__':
    main()
