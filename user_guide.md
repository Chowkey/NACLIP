# Working with the Colab runtime

The [project README](README.md) describes the method and entry points. Follow the [Colab guide](COLAB.md) to upload the source, prepare validation data, and run the benchmark.

- In VS Code, select a Colab GPU kernel for `colab_naclip.ipynb`. Notebook paths such as `/content/NACLIP` refer to the remote runtime. Ordinary VS Code terminals use your local working directory.
- In the notebook, enable `SAVE_TO_DRIVE` to retain results. With Drive disabled, use the Colab Files panel to download the comparison directory before disconnecting.
- Inspect the per-condition `progress.json` while the runner is active. The paired `comparison.json` appears after both conditions finish. A single-method run writes `summary.json`. Each new comparison writes to a new timestamped directory.
- Use the Colab runtime controls to disconnect after outputs have been saved or downloaded.
