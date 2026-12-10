"""Count eligible context/target blocks in the public PORTIA v2 manifests.

Python 3.9+, standard library. Reads public metadata only. No WAVs or model fits.
Run with --help for the download, offline and selected-window export options.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


RECORD = 'https://zenodo.org/records/21409381/files/'
ARCHIVES = {
    'Multi_Label_Monitoring': 'f4f6b73c27bcdd728128a94f8e601c11',
    'Binary_Detection': '47e34c7cec9fe32501e407a76f68dd60',
    'Single_Vessel_Classification': '483828864da0c42696c566b3a3a4e11f',
}
PRIMARY = 'Multi_Label_Monitoring'
CLASSES = ('tug', 'pilot', 'cargo', 'passenger', 'support', 'tanker', 'other')
DISTANCES = tuple('dist_' + name + '_km' for name in CLASSES)
NUMERIC = ('n_vessels', 'label_vessel', 'primary_dist') + CLASSES + DISTANCES
SECOND = 1_000_000_000
MINUTE = 60 * SECOND
BLOCK = 10 * MINUTE
CLIP = 3 * SECOND
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# Frozen after the multi-label metadata audit, before acquiring the acoustic outcomes.
CASE_STUDY_DATES = {
    'train': ('2025-05-16', '2025-05-17', '2025-05-18', '2025-05-19',
              '2025-05-20', '2025-05-21', '2025-05-22', '2025-05-23'),
    'validation': ('2025-05-27', '2025-05-28'),
    'test': ('2025-05-29', '2025-05-30', '2025-06-09', '2025-06-10', '2025-06-12'),
}


def utc_nanoseconds(value):
    match = re.fullmatch(r'(\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:?\d\d)?', value.strip())
    if not match:
        raise ValueError(f'Unexpected start_utc: {value!r}')
    base, fraction, offset = match.groups()
    stamp = datetime.fromisoformat(base + (offset or '+00:00').replace('Z', '+00:00'))
    delta = stamp - EPOCH
    return (delta.days * 86400 + delta.seconds) * SECOND + int((fraction or '0').ljust(9, '0'))


def recording_start(window):
    match = re.fullmatch(r'(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)\.(\d{1,9})\.wav', window)
    if not match:
        raise ValueError(f'Unrecognized PORTIA v2 window_id: {window!r}')
    year, month, day, hour, minute, second, fraction = match.groups()
    return utc_nanoseconds(f'{year}-{month}-{day}T{hour}:{minute}:{second}.{fraction}Z')


def read_archives(directory, fetch, tasks):
    by_window = defaultdict(list)
    manifests = {}
    for task in tasks:
        name = f'PORTIA_{task}.zip'
        path = directory / name
        if fetch and not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(RECORD + name + '?download=1', timeout=90) as response:
                content = response.read()
            if hashlib.md5(content).hexdigest() != ARCHIVES[task]:
                raise ValueError(f'{name}: fetched bytes do not match the v2 record')
            with path.open('xb') as output:
                output.write(content)
        content = path.read_bytes()
        if hashlib.md5(content).hexdigest() != ARCHIVES[task]:
            raise ValueError(f'{name}: file does not match the published v2 MD5')
        archive_sha256 = hashlib.sha256(content).hexdigest()
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = [key for key in archive.namelist() if Path(key).parent.name == task and Path(key).name in {'train.csv', 'val.csv', 'test.csv'}]
            if sorted(Path(key).name for key in members) != ['test.csv', 'train.csv', 'val.csv']:
                raise ValueError(f'{name}: unexpected CSV membership: {members}')
            for member in sorted(members):
                with archive.open(member) as data:
                    reader = csv.DictReader(io.TextIOWrapper(data, encoding='utf-8-sig', newline=''))
                    fields = reader.fieldnames or []
                    required = {'window_id', 'start_utc', 'n_vessels'}
                    if task == PRIMARY:
                        required.update(CLASSES + DISTANCES)
                    if not required.issubset(fields):
                        raise ValueError(f'{member} is missing {sorted(required - set(fields))}')
                    count = 0
                    member_days = set()
                    for row in reader:
                        window = Path(row['window_id'].strip()).name
                        if not window:
                            raise ValueError(f'Missing window_id in {member}')
                        by_window[window].append((task, row))
                        csv_start = utc_nanoseconds(row['start_utc'])
                        member_days.add(datetime.fromtimestamp(csv_start // SECOND, timezone.utc).date().isoformat())
                        count += 1
                    manifests[member] = {'rows': count, 'columns': fields, 'utc_days': sorted(member_days),
                                         'archive_sha256': archive_sha256}
    return by_window, manifests


def populated(value):
    return value is not None and value.strip().lower() not in {'', 'na', 'nan', 'none', 'null'}


def disagreements(rows):
    problems = []
    for field in NUMERIC:
        values = [float(row[field]) for row in rows if populated(row.get(field))]
        tolerance = 0.001 if field in ('primary_dist',) + DISTANCES else 0
        if values and max(values) - min(values) > tolerance + 1e-10:
            problems.append(field)
    for field in ('primary_mmsi', 'primary_class'):
        values = {row[field].strip().lower().removesuffix('.0') for row in rows if populated(row.get(field))}
        if len(values) > 1:
            problems.append(field)
    return problems


def case_study_support(selected, traffic_by_window, daily):
    summary = {}
    for partition, dates in CASE_STUDY_DATES.items():
        context_ids, target_ids = set(), set()
        blocks = multiple = changed = 0
        for block in selected:
            if block['day'] not in dates:
                continue
            blocks += 1
            context = block['context_ids']
            targets = block['target_ids']
            slot = min(range(len(context)), key=lambda i: hashlib.sha256(
                f"17|{block['block_start_utc']}|{i}".encode('ascii')).digest())
            earlier = traffic_by_window[context[slot]]
            for window in targets:
                traffic = traffic_by_window[window]
                multiple += traffic[0] >= 2
                changed += traffic != earlier
            context_ids.update(context)
            target_ids.update(targets)
        summary[partition] = {'fixed_utc_days': list(dates),
                              'days_with_five_strict_blocks': sum(daily.get(day, {}).get('strict_blocks', 0) >= 5 for day in dates),
                              'blocks': blocks, 'unique_context_ids': len(context_ids), 'unique_target_ids': len(target_ids),
                              'multi_vessel_targets': multiple, 'targets_with_count_or_class_change_vs_seed17_context': changed}
    return summary


def summarize(by_window, manifests, tasks):
    rows_by_day = defaultdict(list)
    source_days = set()
    conflict_fields, excluded = Counter(), Counter()
    counts, missingness = Counter(), Counter()
    traffic_by_window = {}
    distance_disagreements = Counter({name: 0 for name in CLASSES})
    conflict_all = conflict_primary = 0
    for window, memberships in by_window.items():
        rows = [row for _, row in memberships]
        source_rows = [row for task, row in memberships if task == PRIMARY]
        differences = disagreements(rows) if len(rows) > 1 else []
        instant = recording_start(window)
        csv_times = [utc_nanoseconds(row['start_utc']) for row in rows]
        day_length = 86400 * SECOND
        if any(abs(time - instant) >= SECOND or time // day_length != instant // day_length for time in csv_times):
            differences.append('filename_or_csv_clock')
        if differences:
            conflict_all += 1
            conflict_primary += bool(source_rows)
            conflict_fields.update(differences)
        if not source_rows:
            continue
        row = source_rows[0]
        day = datetime.fromtimestamp(instant // SECOND, timezone.utc).date().isoformat()
        source_days.add(day)
        for field in ('n_vessels', 'primary_dist') + CLASSES + DISTANCES:
            if not populated(row.get(field)):
                missingness[field] += 1
        for field, distance in zip(CLASSES, DISTANCES):
            if populated(row.get(field)):
                distance_disagreements[field] += (float(row[field]) == 1) != populated(row.get(distance))
        if differences:
            continue
        if not populated(row['n_vessels']) or any(not populated(row[item]) for item in CLASSES):
            excluded['incomplete_count_or_presence'] += 1
            continue
        count_value = float(row['n_vessels'])
        if not math.isfinite(count_value) or not count_value.is_integer() or count_value < 0 or any(float(row[item]) not in (0, 1) for item in CLASSES):
            excluded['invalid_count_or_presence'] += 1
            continue
        vessel_count = int(count_value)
        traffic_by_window[window] = (vessel_count, *(int(float(row[field])) for field in CLASSES))
        counts[vessel_count] += 1
        rows_by_day[day].append((instant, window, vessel_count))

    selected, daily, gaps = [], {}, []
    for day in sorted(source_days):
        slots_by_block = defaultdict(dict)
        previous = None
        for instant, window, count in sorted(rows_by_day[day]):
            if previous is not None and instant < previous + CLIP:
                excluded['overlapping_or_identical_start'] += 1
                continue
            if previous is not None:
                gaps.append((instant - previous) / SECOND)
            previous = instant
            block_start = instant // BLOCK * BLOCK
            offset = instant - block_start
            slot = offset // MINUTE
            if offset % MINUTE + CLIP <= MINUTE and slot != 4:
                slots_by_block[block_start].setdefault(slot, (window, count))
        strict_blocks = targets = multi_targets = weak_blocks = 0
        for start, slots in sorted(slots_by_block.items()):
            context_slots = [slot for slot in range(4) if slot in slots]
            target_slots = [slot for slot in range(5, 10) if slot in slots]
            weak_blocks += bool(context_slots and target_slots)
            if len(context_slots) != 4 or len(target_slots) < 2:
                continue
            strict_blocks += 1
            targets += len(target_slots)
            multi_targets += sum(slots[slot][1] >= 2 for slot in target_slots)
            selected.append({'day': day, 'block_start_utc': datetime.fromtimestamp(start // SECOND, timezone.utc).isoformat(),
                             'context_ids': [slots[slot][0] for slot in context_slots],
                             'target_ids': [slots[slot][0] for slot in target_slots]})
        daily[day] = {'usable_before_temporal_thinning': len(rows_by_day[day]), 'strict_blocks': strict_blocks,
                      'strict_targets': targets, 'strict_targets_with_multiple_vessels': multi_targets,
                      'blocks_with_at_least_one_context_and_one_target': weak_blocks}

    days = [day for day, tally in daily.items() if tally['strict_blocks'] >= 5]
    design = {'days_with_at_least_five_strict_blocks': len(days), 'passes_metadata_floor': False}
    if len(days) >= 18:
        test_count = min(10, len(days) - 10)
        test = days[-test_count:]
        validation = days[-test_count-2:-test_count]
        train = days[:-test_count-2]
        partitions = {'train': train, 'validation': validation, 'test': test}
        sizes = {name: sum(daily[day]['strict_targets'] for day in part) for name, part in partitions.items()}
        design.update(partitions=partitions, targets=sizes,
                      passes_metadata_floor=(sizes['train'] >= 1000 and sizes['validation'] >= 100 and sizes['test'] >= 200))
    primary_date_sets = [set(member['utc_days']) for key, member in manifests.items() if key.startswith(PRIMARY + '/')]
    report = {'release': '10.5281/zenodo.21409381', 'archives_used': list(tasks),
              'cross_task_check_complete': set(tasks) == set(ARCHIVES),
              'verified_archive_md5': {f'PORTIA_{task}.zip': ARCHIVES[task] for task in tasks},
              'manifests': manifests, 'unique_window_ids_in_loaded_tasks': len(by_window),
              'utc_days_in_all_three_official_primary_csvs': sorted(set.intersection(*primary_date_sets)) if len(primary_date_sets) == 3 else [],
              'conflicts_all_loaded_tasks': conflict_all, 'conflict_ids_in_primary': conflict_primary,
              'conflicting_fields_all_tasks': dict(conflict_fields), 'primary_missing_including_structural_absence': dict(missingness),
              'primary_vessel_counts_after_conflict_and_completeness_filters': dict(counts), 'other_primary_exclusions': dict(excluded),
              'class_flag_vs_distance_availability_disagreements': dict(distance_disagreements),
              'median_within_day_start_gap_seconds_after_thinning': statistics.median(gaps) if gaps else None,
              'daily': daily, 'strict_blocks_total': len(selected), 'design': design,
              'case_study_on_fixed_dates_before_audio_qc': case_study_support(selected, traffic_by_window, daily),
              'scope': 'Metadata only. The original day floor above is separate from the fixed-date, descriptive case study. Recheck WAV availability, decoded duplicates, acquisition gain and split-boundary embargo before fitting.'}
    return report, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True, help='Directory for original PORTIA v2 metadata ZIPs')
    parser.add_argument('--download', action='store_true', help='Fetch missing benchmark ZIPs from Zenodo; about 2.4 MB total')
    parser.add_argument('--multi-only', action='store_true', help='Provisional primary-subset count without cross-task comparison')
    parser.add_argument('--selected', type=Path, help='Optionally write one JSON line per eligible block with public WAV filenames')
    args = parser.parse_args()
    tasks = [PRIMARY] if args.multi_only else list(ARCHIVES)
    by_window, manifests = read_archives(args.archives, args.download, tasks)
    report, selected = summarize(by_window, manifests, tasks)
    if args.selected:
        with args.selected.open('x', encoding='utf-8') as handle:
            for block in selected:
                handle.write(json.dumps(block) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
