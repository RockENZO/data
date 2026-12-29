"""Audit source holdouts against the reviewed corpus, without exporting messages."""
import argparse
from collections import Counter
import hashlib
import io
from itertools import zip_longest
import json
from pathlib import Path
import unicodedata

from build_dataset import CATEGORIES, read_rows, validate_label

REVIEWED = Path(__file__).resolve().parent / 'reports' / 'verified_build.json'


def fingerprint(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return hashlib.sha256(' '.join(normalized.split()).encode()).digest()


def snapshot(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'{path.name} differs from the reviewed build')
    return content


def audit_holdout(directory, held_out, *, freeze=False):
    expected = json.loads(REVIEWED.read_text(encoding='utf-8'))
    sources = expected['source_datasets']
    held_out = set(held_out)
    if not held_out or held_out - sources.keys() or held_out == sources.keys():
        raise ValueError('Choose one or more known dataset names and leave at least one for training')

    csv_path = directory / 'final_fraud_detection_dataset.csv'
    rows = read_rows(csv_path, snapshot=snapshot(csv_path, expected['output_sha256']))
    sidecar = snapshot(directory / 'provenance.jsonl', expected['provenance_sha256'])
    observed = Counter()
    train, test = Counter(), Counter()
    train_keys, test_keys = Counter(), Counter()
    records = []
    for index, (record, line) in enumerate(zip_longest(rows, io.BytesIO(sidecar))):
        if record is None or line is None:
            raise ValueError('CSV and provenance lengths differ')
        number, row = record
        validate_label(row, number)
        meta = json.loads(line)
        digest = hashlib.sha256(row['text'].encode()).hexdigest()
        if (not isinstance(meta, dict) or type(meta.get('row_index')) is not int
                or meta['row_index'] != index or meta.get('sample_id') != digest):
            raise ValueError(f'Misaligned provenance at row index {index}')
        source = meta.get('dataset')
        if not isinstance(source, str) or source not in sources:
            raise ValueError(f'Unknown dataset at row index {index}')
        observed[source] += 1
        counts, keys = (test, test_keys) if source in held_out else (train, train_keys)
        counts[row['detailed_category']] += 1
        key = fingerprint(row['text'])
        keys[key] += 1
        if freeze:
            records.append((source in held_out, key, row['detailed_category']))
    if observed != sources or observed.total() != expected['total_samples']:
        raise ValueError('Source counts differ from the reviewed build')
    shared = train_keys.keys() & test_keys.keys()
    report = {
        'held_out': sorted(held_out),
        'output_sha256': expected['output_sha256'],
        'provenance_sha256': expected['provenance_sha256'],
        'unicode_version': unicodedata.unidata_version,
        'train_rows': train.total(), 'holdout_rows': test.total(),
        'categories': {c: {'train': train[c], 'holdout': test[c]} for c in CATEGORIES},
        'holdout_categories_unseen_in_train': sorted(test.keys() - train.keys()),
        'shared_normalized_texts': len(shared),
        'train_rows_with_overlap': sum(train_keys[k] for k in shared),
        'holdout_rows_with_overlap': sum(test_keys[k] for k in shared),
    }
    if freeze:
        report['split'] = freeze_split(records, shared)
    return report


def freeze_split(records, shared):
    """Preserve the complete holdout. Quarantine every matching training row."""
    indices = {'train': [], 'holdout': [], 'excluded': []}
    categories = {c: dict.fromkeys(indices, 0) for c in CATEGORIES}
    for index, (in_holdout, key, category) in enumerate(records):
        partition = 'holdout' if in_holdout else 'excluded' if key in shared else 'train'
        indices[partition].append(index)
        categories[category][partition] += 1
    if not indices['train'] or not indices['holdout']:
        raise ValueError('Empty partition after removing overlap')
    return {
        'policy': 'holdout-first-nfkc-casefold-whitespace-v1',
        'row_indices': indices,
        'counts': {name: len(rows) for name, rows in indices.items()},
        'categories': categories,
        'holdout_categories_unseen_in_train': sorted(
            c for c, counts in categories.items() if counts['holdout'] and not counts['train']
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('artifacts/verified'))
    parser.add_argument('--holdout', action='append', required=True, help='Exact dataset name (repeatable)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--freeze', action='store_true',
                      help='Include zero-based split indices excluding training overlaps')
    mode.add_argument('--fail-on-overlap', action='store_true')
    args = parser.parse_args()
    try:
        report = audit_holdout(args.directory, args.holdout, freeze=args.freeze)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f'Audit failed: {error}\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.fail_on_overlap and report['shared_normalized_texts']:
        parser.exit(1)


if __name__ == '__main__':
    main()
