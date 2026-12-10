# Shared-neighbor attention for semantic segmentation

This project extends NACLIP for training-free, open-vocabulary segmentation. The main method, **KK+S**, starts with CLIP's final-layer key–key logits for each attention head. It takes the softmax, removes the CLS row and column, and zeros each patch's self-weight. The cosine similarity between pairs of these attention profiles is added to the original logits before the final softmax. **KK** is the matched key–key control. Both use CLIP ViT-B/16 and disable PAMR.

## Run in Colab

1. Open the [notebook in Google Colab](https://colab.research.google.com/github/Chowkey/NACLIP/blob/main/colab_naclip.ipynb) and select a GPU runtime.
2. Run the source, setup, and dataset cells. By default, the notebook clones the repository's `main` branch. It downloads the pinned validation split unless you give it a prepared dataset directory.
3. Choose **Both (KK vs KK+S)**, **KK only**, or **KK+S only**, then run the evaluation cell. Start with the default 32-image subset. Choose **full** and run the paired comparison once for PC59 and once for ADE20K to reproduce the main table.

The notebook can save to Google Drive. See the [Colab guide](COLAB.md) for paths and terminal commands.

## Run evaluation from a terminal

From the repository root on a GPU environment with the project dependencies installed, set `DATA_ROOT` to the PC59 validation directory and run:

```bash
python tools/run_comparison.py --dataset pc59 --data-root "$DATA_ROOT" \
  --output-dir runs --stage subset --subset-size 32
```

For ADE20K, use `--dataset ade20k` and its own data root. For the report's Gaussian ablation, add `--pair gaussian` to compare fixed Gaussian attention (KK+G) against KK+G+S. Each pair uses the same seed and image IDs. For a single run, use `tools/run_baseline.py`, which defaults to `shared_neighbors_kk`. Pass `--condition none` for KK, `fixed` for KK+G, or `shared_neighbors` for KK+G+S.

Each comparison creates a timestamped directory with `comparison.json`, summaries, logs, the resolved configs, and the evaluated image IDs. Subset runs also export masks to `predictions/` and image/ground-truth/prediction panels to `comparisons/`.

## Visualize attention and segmentation

```bash
python -m tools.visualization.attention --dataset pc59 --data-root "$DATA_ROOT" \
  --images '2008_001745:person' --output-dir runs/pc59-visualization
```

This renders paired attention maps and segmentation overlays for the specified images. Use comma-separated `image_id:class` pairs for multiple images. Add `--pair gaussian` to visualize the Gaussian ablation. For ADE20K, use IDs and class names from its validation split and [class list](configs/cls_ade20k.txt).

## Source layout

| Path | Purpose |
| --- | --- |
| [clip/model.py](clip/model.py), [clip/spatial_bias.py](clip/spatial_bias.py) | Final-layer attention and the shared-neighbor similarity bonus |
| [naclip.py](naclip.py), [configs/](configs/) | Segmentation model, text prompts, sliding-window inference, and dataset configs |
| [tools/run_comparison.py](tools/run_comparison.py), [tools/run_baseline.py](tools/run_baseline.py) | Paired evaluation and single-condition evaluation |
| [tools/visualization/](tools/visualization/) | Attention plots, segmentation overlays, and subset prediction exports |
| [tools/download_validation.py](tools/download_validation.py) | Download the pinned validation splits used by the notebook |

## Reported results

The report's main full-validation comparison used seed 42, reduced CLIP ViT-B/16, and PAMR disabled. Changes are in percentage points.

| Validation split | Images | KK mIoU (%) | KK+S mIoU (%) | mIoU change | Boundary accuracy change | Interior accuracy change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PASCAL Context-59 | 5,105 | 35.29 | 35.56 | +0.27 | +0.2478 | +0.2697 |
| ADE20K-150 | 2,000 | 17.40 | 17.60 | +0.20 | +0.2744 | +0.3633 |

Boundary accuracy pools valid pixels within three pixels of a class boundary. Interior accuracy pools the remaining valid pixels.

## Upstream attribution

The segmentation baseline is based on [NACLIP](https://arxiv.org/abs/2404.08181) by Sina Hajimiri, Ismail Ben Ayed, and Jose Dolz (WACV 2025). Its implementation draws on [OpenAI CLIP](https://github.com/openai/CLIP), [SCLIP](https://github.com/wangf3014/SCLIP), and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). See [LICENSE](LICENSE).
