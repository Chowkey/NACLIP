# Working on NACLIP

The submission uses Gaussian-free shared-neighbor attention as its main
method. Start with `README.md` and `COLAB.md`. The notebook
`colab_naclip.ipynb` clones GitHub by default and also supports the submission ZIP and a synced runtime checkout.
The paired runner is `tools/run_comparison.py`. Use the isolated Colab
environment for GPU checks.

## Default for user-requested code changes

The user explicitly requests keeping both the local checkout and the Colab T4
runtime source updated whenever an agent makes a code change for them. Treat the
local checkout as the source of truth: edit and save locally, then use
`python3 tools/colab_cli.py sync --session naclip` to update `/content/NACLIP`.
For the CLI workflow, do not require manual uploads if the CLI is connected;
confirm new source files are covered by its sync allowlist. Keep CLI-synced
working copies separate from Git checkouts on the runtime. Commit or push only
when authorized.

Inspect the selected runtime and active jobs before syncing or testing. Preserve
an active evaluation's source until it finishes; queue the update rather than
mixing versions within a run. An already running process does not reload changed
files automatically. After syncing, run a relevant smoke or fixed-subset check
with the isolated remote Python on the T4; run full validation when requested or
needed for the task, not after every edit. Keep results in a new persistent run
folder and report which changes were synced and which checks actually ran.

If authentication, runtime availability, or an active job prevents remote work,
complete the local change and state clearly that sync/testing is pending. The
runtime source is `/content/NACLIP`, not a second working checkout in Drive;
Drive holds persistent datasets and results unless the user requests otherwise.

## Locations and commands

- Local CLI setup is `bash tools/setup_ubuntu.sh`.
- CLI commands include `sessions`, `new`, `sync`, `setup`, `smoke`, and
  `baseline` through `python3 tools/colab_cli.py`. The default alias is `naclip`.
- The runtime source is `/content/NACLIP`; the isolated Python is
  `/content/naclip-env/bin/python`.
- Use `tools/run_comparison.py` for the matched pair. Its default pair uses
  `none` and `shared_neighbors_kk` with PAMR off and matching image IDs.
- Use `tools/run_baseline.py` for one condition. The default is
  `shared_neighbors_kk`. Use `upstream` for the original PAMR-on settings.
- Use `python -m tools.visualization.attention` for selected-image figures.
- Inspect `sessions` before remote work. With no appropriate CLI-managed
  session, `new` requests a T4.
- `sync --dry-run` previews the source allowlist. Sync copies working-tree
  source without deleting runtime files.

## Running and reporting

NACLIP is training-free. The smoke check verifies synthetic GPU inference, not
accuracy. Do not describe it as model training or benchmark validation.

The initial notebook workflow passed on a Tesla T4 on 2026-11-07 with Python 3.10,
PyTorch 2.0.1+cu118, MMCV 2.0.1, MMEngine 0.8.4, MMSegmentation 1.1.1, and NumPy
1.26.4. On 2026-11-15 Ubuntu CLI authentication, source sync, isolated setup, GPU
smoke and 32-image ADE20K/PC59 runs passed. Full ADE20K obtained 19.06 mIoU, but
PAMR ran out of memory on seven images, so its summary marks the baseline invalid.
Read persisted summaries before reporting full-run status or reproduction success.

Let the user complete Google login/consent themselves. Never print or commit
tokens or copy credentials from VS Code. The Ubuntu desktop keyring should be
unlocked so the official CLI can retain authentication.

Before evaluation, establish the dataset and its remote path. Persist outputs to
mounted Drive (or download them before the runtime expires). Do not put data,
weights, generated notebooks, or logs in Git. Sync before launching a job, not
while another job is importing project files. Sync does not mirror deletions;
remove obsolete remote source deliberately if renamed modules cause conflicts.

The configured `origin` is `https://github.com/Chowkey/NACLIP.git`. Commit locally
when requested; do not push or change remotes without user direction.
