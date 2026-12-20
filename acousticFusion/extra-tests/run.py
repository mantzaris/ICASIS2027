"""Create a local design record, run from that record, or reproduce a locked design."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var] = '1'
sys.dont_write_bytecode = True
import numpy as np
import scipy
from simulate import ROOT_SEED, SEEDS, N, SNRS, one_seed
from analyse import write_csv, summarize

HERE = Path(__file__).resolve().parent
FILES = ('pass-criteria.md','simulate.py','analyse.py','run.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform())


def fresh(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write('\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['lock','run','replay'])
    ap.add_argument('output', type=Path)
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    dest = args.output.resolve()
    if dest == HERE or HERE in dest.parents:
        ap.error('Choose a separate working directory outside the source folder.')
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {n:sha(HERE/n) for n in FILES}
    lock = (HERE if args.stage=='replay' else dest)/'design-lock.json'
    if args.stage=='lock':
        if any(dest.iterdir()):
            ap.error('Use an empty data directory for the prospective lock.')
        base = subprocess.check_output(['git','rev-parse','HEAD'], cwd=HERE, text=True).strip()
        fresh(lock, dict(locked_utc=stamp(), inputs_sha256=hashes, base_commit=base,
              scope='Base commit identifies ICASIS2027 only. Extra simulation files are uncommitted.',
              environment=versions(), root_seed=ROOT_SEED, n_seeds=SEEDS,
              independent_scenes=N*SEEDS*(len(SNRS)+2)))
        print(lock.read_text(), 'Design record SHA-256', sha(lock))
        return
    design = json.loads(lock.read_text())
    if hashes != design['inputs_sha256']:
        ap.error('Code or protocol differs from the original design lock.')
    if any(p!=lock for p in dest.iterdir()):
        ap.error('Use a fresh output directory. The runner will not overwrite a trial.')
    if args.stage == 'replay':
        (dest/'design-lock.json').write_bytes(lock.read_bytes())
    start = stamp()
    meta = dict(started_utc=start, design_sha256=sha(lock), stage=args.stage,
                environment=versions(), jobs=args.jobs)
    fresh(dest/'start.json', meta)
    print('Beginning', args.stage, start, 'design', sha(lock), flush=True)
    t0 = time.monotonic()
    results = []
    with Pool(args.jobs) as pool:
        for i, rows in enumerate(pool.imap(one_seed, range(SEEDS)),1):
            results.extend(rows)
            if i%8==0: print('Completed', i, 'seeds', flush=True)
    write_csv(dest/'per-seed.csv', results)
    critical = summarize(dest)
    fresh(dest/'receipt.json', dict(**meta, completed_utc=stamp(), elapsed_s=time.monotonic()-t0,
          simultaneous_t=critical, outputs_sha256={p.name:sha(p) for p in sorted(dest.glob('*.csv'))}))
    print((dest/'decisions.csv').read_text())


if __name__ == '__main__':
    main()
