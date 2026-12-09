#!/usr/bin/env python3
"""Reproduce TRAP figures, numerical summaries and experiments."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           MKL_NUM_THREADS='1', MPLBACKEND='Agg', PYTHONUNBUFFERED='1')


def call(root, script, *args):
    print(f'\n>>> {script} {" ".join(args)}', flush=True)
    subprocess.run([sys.executable, str(root / script), *args], cwd=root, env=ENV, check=True)


def driver(root, script, *args):
    call(root, 'experiments/mean-allocation/' + script + '.py', *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('figures', 'summary'):
        sub.add_parser(name)
    for name in ('run', 'replay'):
        r = sub.add_parser(name)
        r.add_argument('--output-dir', type=Path, default=ROOT / 'runs' / name)
        r.add_argument('--suite', choices=['all','synthetic','additional'] + (['variants'] if name == 'run' else []), default='all')
    a = p.parse_args()
    if a.command == 'figures':
        driver(ROOT, 'extended_plots')
    elif a.command == 'summary':
        call(ROOT, 'summarize.py')
    else:
        root = a.output_dir.resolve()
        if root.exists():
            p.error(f'Output directory already exists: {root}. Choose a new directory.')
        root.mkdir(parents=True)
        shutil.copytree(ROOT / 'experiments', root / 'experiments', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        shutil.copy2(ROOT / 'summarize.py', root / 'summarize.py')
        if a.command == 'replay':
            groups = {'all': ['smooth','extra','paper'], 'synthetic': ['smooth','extra'], 'additional': ['paper']}
            driver(root, 'unit_replay', *groups[a.suite])
        else:
            if a.suite in ('all','synthetic'):
                driver(root, 'check', 'smooth', 'extra')
                driver(root, 'competitors', 'smooth', 'extra')
                driver(root, 'check', 'original-cap', 'smooth', 'extra')
                for script in ('adagd','affgd','cacuadgd','presentation'):
                    driver(root, script)
            if a.suite in ('all','additional'):
                driver(root, 'paper_tasks')
            if a.suite in ('all','variants'):
                driver(root, 'doubled_cap', 'smooth', 'extra', 'paper')
                driver(root, 'unit_replay', 'smooth', 'extra', 'paper')
            driver(root, 'extended_plots')
            call(root, 'summarize.py')
        print(f'\nOutputs: {root}')


if __name__ == '__main__':
    main()
