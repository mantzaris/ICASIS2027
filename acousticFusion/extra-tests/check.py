"""After-run checks, including an independent peak matcher for the primary setting."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import statistics
import sys
sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import t
from simulate import scenes, ROOT_SEED, SEEDS, N, BINS, SNRS, CONDITIONS, BASE


def check(test, why):
    if not test:
        raise ValueError(why)


def load_csv(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def angle_gap(a, b):
    return abs((a-b+BINS/2) % BINS - BINS/2)


def alternate(rng, snr):
    """Enumerate every peak and compare to every delivered report on the ring."""
    x, feeds, truth = scenes(rng, snr)
    feed = feeds[:, CONDITIONS.index(BASE), :]
    axis = np.arange(BINS)
    peaks = (x>x[:, axis-1]) & (x>x[:, (axis+1) % BINS])
    visible = peaks.copy()
    for reports in feed.T:
        allowed = peaks & (angle_gap(reports[:, None], axis) <= 1.5)
        power = np.where(allowed, x, 0)
        matched = allowed.any(axis=1)
        visible[matched, power[matched].argmax(axis=1)] = False
    # Evaluate the withheld source only after the choices have been made.
    powers = np.array([np.where(use, x, -np.inf) for use in [peaks, visible]])
    choice = powers.argmax(axis=-1)
    scores = powers.max(axis=-1)
    if snr is None:
        return scores
    target, az, mask = truth
    gap = angle_gap(choice, target[None, :])
    other = np.where(mask, angle_gap(choice[:, :, None], az), np.inf).min(axis=2)
    win = (gap < other) & (gap <= 1) & np.isfinite(scores)
    return scores, win, ~visible[np.arange(N), choice[0]]


def replay(args):
    seed, records = args
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([ROOT_SEED, seed])))
    calibration = alternate(rng, None)
    cut = np.sort(calibration, axis=-1)[:, -101:-99].mean(axis=-1)[:, None]
    check(np.all((calibration>cut).sum(axis=1)==100), 'calibration failed')
    false = (alternate(rng, None)>cut).sum(axis=1)
    changes = []
    for snr in SNRS:
        row = records[snr]
        scores, good, suppressed = alternate(rng, snr)
        hits = good & (scores>cut)
        wrong = ~good & (scores>cut)
        for j, arm in enumerate(['audio','fused']):
            check(cut[j,0] == float(row[arm+'_cutoff']), 'cutoff mismatch')
            for metric, value in [('test_false', false[j]),('hit',hits[j].sum()),
                                  ('wrong_alert',wrong[j].sum())]:
                check(int(row[arm+'_'+metric])==value, (seed,snr,metric))
        losses = hits[0] & ~hits[1]
        changes.append([hits[0].sum(),hits[1].sum(),losses.sum(),
                        (losses & suppressed).sum(),(~hits[0] & hits[1]).sum()])
    return changes


def verify(path, jobs):
    manifest = json.loads((path/'design-lock.json').read_text())
    receipt = json.loads((path/'receipt.json').read_text())
    for folder, hashes in [(path,receipt['outputs_sha256']), (Path(__file__).parent,manifest['inputs_sha256'])]:
        for name, h in hashes.items():
            check(hashlib.sha256((folder/name).read_bytes()).hexdigest()==h, name)
    check(hashlib.sha256((path/'design-lock.json').read_bytes()).hexdigest()==receipt['design_sha256'],'lock hash')
    check(manifest['locked_utc'] < receipt['started_utc'] < receipt['completed_utc'],'timestamps')
    records = defaultdict(list)
    primary = {s:{} for s in range(SEEDS)}
    for row in load_csv(path/'per-seed.csv'):
        key = tuple(row[name] for name in ('sweep','coverage_pct','age_s','position_sd_m','snr_db'))
        records[key].append(row)
        if key[:4]==('coverage','90','15','25'):
            primary[int(row['seed'])][int(row['snr_db'])] = row
        if key[:2]==('coverage','0'):
            for field in ('hit','cutoff','test_false','wrong_alert','no_alert'):
                check(row['audio_'+field]==row['fused_'+field], 'no-feed mismatch')
        check(int(row['cal_false_each'])==100, 'unexpected calibration rate')
    curves = load_csv(path/'figure-data.csv')
    checks = 0
    for rec in curves + load_csv(path/'sensitivity.csv'):
        group = records[tuple(rec[name] for name in ('sweep','coverage_pct','age_s','position_sd_m','snr_db'))]
        check(len(group)==SEEDS,'unexpected seed count')
        d = [100*(int(x['fused_hit'])-int(x['audio_hit']))/int(x['n_positive']) for x in group]
        check(abs(statistics.mean(d)-float(rec['gain_pp']))<1.e-10, 'gain mismatch')
        if checks < len(curves):
            lo = statistics.mean(d) - t.isf(.05/60, 63)*statistics.stdev(d)/8
            check(abs(lo-float(rec['lower95_sim_pp']))<1.e-9,'simultaneous bound mismatch')
        for arm in ('audio','fused'):
            ordered = sorted(100*int(x[arm+'_hit'])/int(x['n_positive']) for x in group)
            null = [100*int(x[arm+'_test_false'])/int(x['n_test_null']) for x in group]
            for name, number in [('pct',statistics.mean(ordered)),('test_far_pct',statistics.mean(null)),
                                 ('p05_pct',.85*ordered[3]+.15*ordered[4]),
                                 ('p95_pct',.85*ordered[-4]+.15*ordered[-5])]:
                check(abs(float(rec[arm+'_'+name])-number)<1.e-10, name)
        checks+=1
    with Pool(jobs) as pool:
        changes = np.sum(pool.map(replay, list(primary.items())), axis=0)
    result = {'scope':'Post-run verification. Reuses the locked scenes. No additional independent trials.',
              'rows_checked_including_reused_reference':checks,
              'independent_peak_matching':'Matched all 64 seeds at 90% coverage, 15 s and 25 m.',
              'test_null_range_pct': [f(float(r[a+'_test_far_pct']) for r in curves
                                        for a in ('audio','fused')) for f in (min,max)],
              'paired_positive_counts_at_90_pct':{str(snr):dict(zip(
                 ['audio_hits','fused_hits','lost_hits','lost_hits_with_original_peak_suppressed','new_hits'],
                 map(int, counts))) for snr,counts in zip(SNRS, changes)}}
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    verify(a.data, a.jobs)
