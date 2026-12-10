"""Exercise all proposal conditions and MMSeg metrics on a synthetic T4 image.

This checks inference/metric integration, not benchmark quality. Run with the
isolated remote model Python after setup; downloads the CLIP checkpoint if needed.
"""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    os.environ['MPLBACKEND'] = 'Agg'
    import torch
    from mmengine.evaluator import Evaluator
    from mmengine.structures import PixelData
    from mmseg.structures import SegDataSample
    from mmseg.utils import register_all_modules
    import tools.boundary_metric  # noqa: F401
    from naclip import NACLIP

    register_all_modules(init_default_scope=True)
    assert torch.cuda.is_available(), 'Run on a GPU runtime'
    torch.manual_seed(42)
    model = NACLIP(clip_path='ViT-B/16', name_path='configs/cls_voc20.txt',
                   pamr_steps=0).eval().cuda()
    assert model.pamr is None
    assert not any(p.requires_grad for p in model.parameters())
    image = torch.randint(0, 256, (3, 224, 224), dtype=torch.float32)
    labels = torch.zeros(1, 224, 224, dtype=torch.long)
    labels[:, :, 112:] = 1
    labels[:, 0, :] = 255
    records = {}
    with torch.inference_mode():
        for condition in ['shared_neighbors_kk', 'none', 'shared_neighbors', 'fixed', 'guided', 'entropy', 'redistributed', 'amplified']:
            # Test parameters only; these are not calibrated research settings.
            model.net.visual.set_params('reduced', 'naclip', 5., condition, 0.5, 0.1)
            sample = SegDataSample(metainfo=dict(ori_shape=(224, 224), img_shape=(224, 224),
                                                 pad_shape=(224, 224), scale_factor=(1., 1.),
                                                 img_path='synthetic-proposal.png'))
            sample.gt_sem_seg = PixelData(data=labels.clone())
            batch = dict(inputs=[image.clone()], data_samples=[sample])
            outputs = model.test_step(batch)
            assert tuple(outputs[0].pred_sem_seg.data.shape) == (1, 224, 224)
            assert torch.isfinite(outputs[0].seg_logits.data).all()
            evaluator = Evaluator([
                dict(type='IoUMetric', iou_metrics=['mIoU']),
                dict(type='BoundaryAccuracy', radius=3, prefix='localization')])
            evaluator.dataset_meta = dict(classes=tuple(str(i) for i in range(int(model.query_idx.max()) + 1)))
            evaluator.process(data_samples=outputs, data_batch=batch)
            metrics = evaluator.evaluate(1)
            assert metrics['localization/boundary_pixels'] == 8 * 223
            assert metrics['localization/interior_pixels'] == (224 - 8) * 223
            for name in ['boundary_accuracy', 'interior_accuracy']:
                assert 0 <= metrics['localization/' + name] <= 100
            records[condition] = {key: float(value) for key, value in metrics.items()}
            print(f'PROPOSAL_SMOKE {condition}: passed', flush=True)
        # Multiple overlapping crops, including a final off-grid origin.
        model.net.visual.set_params('reduced', 'naclip', 5., 'fixed')
        test_input = torch.randn(1, 3, 256, 353, device='cuda')
        # Replay identical frozen logits for the exact no-op check. Independent
        # half-precision CUDA forwards can differ slightly on the same input.
        encode = model.forward_feature
        cached = {}

        def replay(crop):
            key = crop.data_ptr()
            if key not in cached:
                cached[key] = encode(crop)
            return cached[key]

        with patch.object(model, 'forward_feature', side_effect=replay):
            original = model.forward_slide(test_input)
        repeat = model.forward_slide(test_input)
        print('Fixed baseline max absolute repeat difference:', float((repeat-original).abs().max()))
        model.window_calibration = 'leakage'
        model.window_calibration_strength = 0.
        with patch.object(model, 'forward_feature', side_effect=list(cached.values())) as reused:
            torch.testing.assert_close(model.forward_slide(test_input), original, atol=0, rtol=0)
            assert reused.call_count == len(cached)
        model.window_calibration_strength = .5
        with patch.object(model, 'forward_feature', side_effect=list(cached.values())):
            corrected = model.forward_slide(test_input)
        assert corrected.shape == original.shape and torch.isfinite(corrected).all()
        assert (corrected <= original + 1e-6).all()
        records['leakage'] = {'changed_scores': int((corrected != original).sum())}
        print(f'CONTEXT_SMOKE leakage: {records["leakage"]}', flush=True)
    Path('/content/proposal-smoke.json').write_text(json.dumps(records, indent=2))
    print('All conditions passed real CLIP inference and MMSeg boundary/IoU integration.')
    print('Synthetic scores are not accuracy measurements. Saved /content/proposal-smoke.json')


if __name__ == '__main__':
    main()
