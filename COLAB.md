# Run shared-neighbor evaluation on Google Colab

Open [colab_naclip.ipynb](colab_naclip.ipynb) in Colab or in VS Code with a Colab GPU kernel. The notebook runs the same evaluation scripts as the terminal workflow.

## Source and dependencies

The default `SOURCE_MODE = 'github'` clones the `main` branch into a fresh checkout on Colab. Choose `upload` to run the source from the submission ZIP, or `synced` to use a working tree already copied to `/content/NACLIP`.

Run the setup cell to install the isolated model environment at `/content/naclip-env`. It uses Python 3.10, PyTorch 2.0.1 with CUDA 11.8, MMCV 2.0.1, MMEngine 0.8.4, and MMSegmentation 1.1.1.

## Validation data

The notebook can download either pinned validation split. To reuse prepared data, set `PREPARED_DATA_ROOT` to the directory containing these paths.

| Dataset | Images | Expected paths relative to the data root |
| --- | ---: | --- |
| PASCAL Context-59 (`pc59`) | 5,105 | `JPEGImages/`, `SegmentationClassContext/`, `ImageSets/SegmentationContext/val.txt` |
| ADE20K-150 (`ade20k`) | 2,000 | `images/validation/`, `annotations/validation/` |

For a manual download on Colab, run the following from the project directory. Substitute `ade20k` for the other benchmark.

```bash
python3 -m pip install huggingface_hub
python3 tools/download_validation.py --dataset pc59 --data-root /content/naclip_data/pc59
```

## Evaluation outputs

Use `STAGE = 'subset'` for a quick end-to-end check, or `STAGE = 'full'` for the complete validation split. The notebook's method menu offers **Both (KK vs KK+S)**, **KK only**, **KK+S only**, and **Gaussian ablation** (KK+G versus KK+G+S). All modes default to seed 42 and run with PAMR off.

Set `SAVE_TO_DRIVE = True` to write under `MyDrive/NACLIP-results`. Otherwise the outputs are under `/content/NACLIP-results` and should be downloaded before the runtime ends. Read `comparison.json` for paired results and changes in percentage points. Single-method runs write `summary.json`.

To run directly in a Colab terminal, use the isolated Python from the project directory:

```bash
/content/naclip-env/bin/python tools/run_comparison.py --dataset pc59 \
  --data-root /content/naclip_data/pc59 --output-dir /content/NACLIP-results \
  --stage full
```

## Sync local edits with the Colab CLI

After installing the local CLI with `bash tools/setup_ubuntu.sh`, select an idle session and run:

```bash
python3 tools/colab_cli.py sessions
python3 tools/colab_cli.py sync --session naclip
python3 tools/colab_cli.py setup --session naclip
python3 tools/colab_cli.py smoke --session naclip
```

If no suitable session is available, use `python3 tools/colab_cli.py new --session naclip` to request a T4. Sync copies the current working tree and leaves existing runtime files in place. The regular smoke check exercises CLIP inference. The project smoke check, `/content/naclip-env/bin/python tools/proposal_smoke.py`, also exercises the shared-neighbor modes and MMSegmentation metrics on a synthetic image. Use the [README](README.md#visualize-attention-and-segmentation) for visualization commands.
