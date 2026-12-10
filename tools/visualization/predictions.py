"""Save a class-index mask and a comparison panel from an evaluation sample."""
from pathlib import Path

import numpy as np
from PIL import Image


def save_prediction(sample, palette, output_dir):
    image_id = Path(sample.img_path).stem
    prediction = sample.pred_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)
    ground_truth = sample.gt_sem_seg.data.squeeze(0).cpu().numpy()
    palette = np.asarray(palette, dtype=np.uint8)
    masks = output_dir / 'predictions'
    masks.mkdir(exist_ok=True)
    Image.fromarray(prediction).save(masks / f'{image_id}.png')

    with Image.open(sample.img_path) as source:
        image = source.convert('RGB')
    rgb = np.asarray(image)
    gt_color = np.zeros((*ground_truth.shape, 3), dtype=np.uint8)
    valid = ground_truth != 255
    gt_color[valid] = palette[ground_truth[valid]]
    panel = Image.new('RGB', (image.width * 3, image.height))
    panel.paste(image, (0, 0))
    for index, colors in enumerate((gt_color, palette[prediction]), start=1):
        overlay = Image.fromarray((0.5 * rgb + 0.5 * colors).astype(np.uint8))
        panel.paste(overlay, (index * image.width, 0))
    views = output_dir / 'comparisons'
    views.mkdir(exist_ok=True)
    panel.save(views / f'{image_id}.jpg', quality=92)
