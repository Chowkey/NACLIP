"""Run a matched shared-neighbor comparison and write its metric differences."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    'kk': ('none', 'shared_neighbors_kk'),
    'gaussian': ('fixed', 'shared_neighbors'),
}
METRICS = ('mIoU', 'localization/boundary_accuracy', 'localization/interior_accuracy')


def compare_runs(control_dir, method_dir):
    control_ids = json.loads((control_dir / 'image_ids.json').read_text())
    method_ids = json.loads((method_dir / 'image_ids.json').read_text())
    if control_ids != method_ids:
        raise RuntimeError('The two evaluations selected different image IDs.')

    control, method = [
        json.loads((directory / 'summary.json').read_text())
        for directory in (control_dir, method_dir)
    ]
    for summary in (control, method):
        if not summary['baseline_valid'] or summary['images'] != len(control_ids):
            raise RuntimeError(f"Invalid or incomplete evaluation: {summary['condition']}")
    if (control['dataset'], control['stage']) != (method['dataset'], method['stage']):
        raise RuntimeError('The two evaluations used different datasets or stages.')
    control_metrics = {key: control['metrics'][key] for key in METRICS}
    method_metrics = {key: method['metrics'][key] for key in METRICS}
    deltas = {}
    for key in METRICS:
        before, after = control_metrics[key], method_metrics[key]
        deltas[key] = round(after - before, 6) if before is not None and after is not None else None
    return {
        'dataset': method['dataset'],
        'stage': method['stage'],
        'images': len(control_ids),
        'control': control['condition'],
        'method': method['condition'],
        'control_metrics': control_metrics,
        'method_metrics': method_metrics,
        'delta_points': deltas,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('pc59', 'ade20k'), required=True)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--stage', choices=('subset', 'full'), default='subset')
    parser.add_argument('--subset-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--pair', choices=PAIRS, default='kk')
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f'Dataset directory does not exist: {args.data_root}')
    if args.subset_size < 2:
        parser.error('--subset-size must be at least 2')
    output = args.output_dir.resolve()
    if str(output).startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        parser.error('Mount Drive before saving persistent results')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_dir = output / f'{args.dataset}-{args.pair}-{args.stage}-{stamp}'
    run_dir.mkdir(parents=True)
    print(f'Writing comparison to {run_dir}', flush=True)

    control, method = PAIRS[args.pair]
    for condition in (control, method):
        command = [sys.executable, '-u', str(ROOT / 'tools/run_baseline.py'),
                   '--dataset', args.dataset, '--stage', args.stage,
                   '--data-root', str(args.data_root.resolve()),
                   '--work-dir', str(run_dir / condition), '--condition', condition,
                   '--seed', str(args.seed), '--subset-size', str(args.subset_size), '--pamr', 'off']
        with (run_dir / f'{condition}.log').open('w', encoding='utf-8') as log:
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding='utf-8', errors='replace') as process:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)

    comparison = compare_runs(run_dir / control, run_dir / method)
    destination = run_dir / 'comparison.json'
    destination.write_text(json.dumps(comparison, indent=2) + '\n', encoding='utf-8')
    print(destination, flush=True)
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()
