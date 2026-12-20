"""Paired seed summaries. All rates are percentages and gains are percentage points."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

from simulate import COVER, SNRS, SEEDS, N, FAR_N, CONDITIONS, BASE


def write_csv(path, records):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def crossings(curve):
    """Measured equality including the origin, or linear crossing strictly inside an interval."""
    out = []
    for i, a in enumerate(curve):
        dx = a['gain_pp']
        method = 'forced equality' if i == 0 else 'grid equality'
        c = lo = hi = a['coverage_pct']
        if dx != 0:
            if i == 0 or curve[i-1]['gain_pp']*dx >= 0:
                continue
            b = curve[i-1]
            lo = b['coverage_pct']
            c = lo + (hi-lo) * (-b['gain_pp']) / (dx-b['gain_pp'])
            method = 'linear interpolation'
        out.append(dict(snr_db=a['snr_db'], coverage_pct=c, detection_pct=a['audio_pct'],
                        kind=method, left_pct=lo, right_pct=hi))
    return out


def summarize(out):
    records = read_csv(out/'per-seed.csv')
    groups = {}
    for r in records:
        key = int(r['snr_db']), (r['sweep'], int(r['coverage_pct']), int(r['age_s']), int(r['position_sd_m']))
        groups.setdefault(key, []).append(r)
    if len(records) != SEEDS*len(CONDITIONS)*len(SNRS):
        raise ValueError('Unexpected number of seed records')
    critical = float(t.ppf(1-.05/(len(SNRS)*(len(COVER)-1)), SEEDS-1))
    points, other, decision, intersections = [], [], [], []
    for snr in SNRS:
        curve = []
        for cond in CONDITIONS:
            batch = groups[snr, cond]
            if [int(row['seed']) for row in batch] != list(range(SEEDS)):
                raise ValueError('Missing seed or incorrect pairing')
            def field(name):
                return np.array([int(row[name]) for row in batch])
            kind, c, age, sd = cond
            rec = dict(snr_db=snr, sweep=kind, coverage_pct=c, age_s=age, position_sd_m=sd,
                       seeds=SEEDS, positive_per_seed=N, cal_far_pct=100*FAR_N/N)
            for split in ('cal', 'test_null', 'positive'):
                rec[split+'_coverage_pct'] = 100*field(split+'_reports').sum()/field(split+'_emissions').sum()
            for arm in ('audio', 'fused'):
                hits = field(arm+'_hit')
                wrong = field(arm+'_wrong_alert')
                if not np.all(hits + wrong + field(arm+'_no_alert') == N):
                    raise ValueError('Positive scene totals')
                rate = 100*hits/N
                rec[arm+'_pct'] = 100*hits.sum()/(SEEDS*N)
                rec[arm+'_p05_pct'], rec[arm+'_p95_pct'] = np.percentile(rate, [5,95])
                rec[arm+'_test_far_pct'] = 100*field(arm+'_test_false').sum()/(SEEDS*N)
                rec[arm+'_wrong_alert_pct'] = 100*wrong.sum()/(SEEDS*N)
            diff = field('fused_hit') - field('audio_hit')
            gain = 100*diff.sum() / (SEEDS*N)
            err = (100*diff/N).std(ddof=1)/np.sqrt(SEEDS)
            rec.update(gain_pp=gain, paired_se_pp=err,
                       far_ok=all(4.5 <= rec[a+'_test_far_pct'] <= 5.5 for a in ('audio','fused')))
            if kind == 'coverage':
                rec.update(lower95_sim_pp=gain-critical*err, upper95_sim_pp=gain+critical*err)
                if not c and not (np.all(diff==0) and gain==0 and rec['fused_test_far_pct']==rec['audio_test_far_pct']):
                    raise ValueError('Coverage zero failed')
                curve.append(rec)
            else:
                other.append(rec)
        other.append({k:v for k,v in curve[COVER.index(BASE[1])].items()
                      if k not in ('lower95_sim_pp','upper95_sim_pp')})
        for i, r in enumerate(curve):
            r['sustained_positive'] = all(p['far_ok'] and p['lower95_sim_pp'] > 0 for p in curve[i:])
            r['sustained_five_pp'] = all(p['far_ok'] and p['lower95_sim_pp'] >= 5 for p in curve[i:])
        def first(key):
            return next((p['coverage_pct'] for p in curve if p[key]), 'none')
        intersections.extend(crossings(curve))
        at90 = curve[COVER.index(90)]
        decision.append(dict(snr_db=snr, first_sustained_positive_pct=first('sustained_positive'),
                             first_sustained_5pp_pct=first('sustained_five_pp'),
                             gain_at_90_pp=at90['gain_pp'], lower_at_90_pp=at90['lower95_sim_pp'],
                             min_lower_90_to_100_pp=min(p['lower95_sim_pp'] for p in curve[-3:]),
                             primary_decision=('PASS' if at90['sustained_five_pp'] else 'FAIL') if snr==0 else 'secondary'))
        points.extend(curve)
    write_csv(out/'figure-data.csv', points)
    write_csv(out/'sensitivity.csv', sorted(other, key=lambda r:(r['snr_db'],r['age_s'],r['position_sd_m'],r['sweep'])))
    write_csv(out/'crossings.csv', intersections)
    write_csv(out/'decisions.csv', decision)
    return critical
