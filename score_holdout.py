"""Score a complete set of predictions against a frozen source holdout."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from audit_holdout import audit_holdout, snapshot
from build_dataset import CATEGORIES, read_rows


def predictions(content, expected):
    reader = csv.reader(io.StringIO(content.decode('utf-8-sig'), newline=''), strict=True)
    if next(reader, None) != ['row_index', 'sample_id', 'prediction']:
        raise ValueError('Expected row_index,sample_id,prediction header')
    result = {}
    for row in reader:
        if len(row) != 3:
            raise ValueError(f'Invalid prediction width near line {reader.line_num}')
        raw, digest, label = row
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 18:
            raise ValueError(f'Invalid index near line {reader.line_num}')
        index = int(raw)
        if index not in expected or index in result:
            raise ValueError(f'Non-holdout or repeated index {index}')
        if digest != expected[index][0]:
            raise ValueError(f'Wrong sample_id at index {index}')
        if label not in CATEGORIES:
            raise ValueError(f'Unknown prediction at index {index}')
        result[index] = label
    if len(result) != len(expected):
        raise ValueError(f'Missing {len(expected) - len(result)} predictions')
    return result


def metrics(expected, predicted):
    matrix = {c: dict.fromkeys(CATEGORIES, 0) for c in CATEGORIES}
    for index, (_, actual) in expected.items():
        matrix[actual][predicted[index]] += 1
    classes = {}
    for c in CATEGORIES:
        support = sum(matrix[c].values())
        assigned = sum(row[c] for row in matrix.values())
        tp = matrix[c][c]
        classes[c] = {
            'support': support, 'predicted': assigned,
            'precision': tp / assigned if assigned else None,
            'recall': tp / support if support else None,
            'f1': 2 * tp / (support + assigned) if support + assigned else None,
        }
    supported = [c for c in CATEGORIES if classes[c]['support']]
    return {
        'rows': len(expected),
        'accuracy': sum(matrix[c][c] for c in CATEGORIES) / len(expected),
        'macro_labels': supported,
        'macro_f1_supported': sum(classes[c]['f1'] for c in supported) / len(supported),
        'classes': classes,
        'actual_by_predicted': matrix,
    }


def score(directory, held_out, manifest, prediction_file=None):
    report = audit_holdout(directory, held_out, freeze=True)
    canonical = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if manifest.read_text(encoding='utf-8') != canonical:
        raise ValueError('Manifest differs from the regenerated frozen split')
    split = report['split']
    indices = set(split['row_indices']['holdout'])
    path = directory / 'final_fraud_detection_dataset.csv'
    rows = read_rows(path, snapshot=snapshot(path, report['output_sha256']))
    expected = {
        i: (hashlib.sha256(row['text'].encode()).hexdigest(), row['detailed_category'])
        for i, (_, row) in enumerate(rows) if i in indices
    }
    if prediction_file is None:
        majority = max(CATEGORIES, key=lambda c: split['categories'][c]['train'])
        predicted = dict.fromkeys(expected, majority)
        source = {'mode': 'train-majority', 'label': majority}
    else:
        content = prediction_file.read_bytes()
        predicted = predictions(content, expected)
        source = {'mode': 'csv', 'sha256': hashlib.sha256(content).hexdigest()}
    return {
        'source': source, 'held_out': report['held_out'],
        'manifest_sha256_lf': hashlib.sha256(canonical.encode()).hexdigest(),
        'policy': split['policy'], 'counts': split['counts'],
        'unseen_in_train': split['holdout_categories_unseen_in_train'],
        **metrics(expected, predicted),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('artifacts/verified'))
    parser.add_argument('--holdout', action='append', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predictions', type=Path)
    mode.add_argument('--train-majority', action='store_true')
    args = parser.parse_args()
    try:
        result = score(args.directory, args.holdout, args.manifest, args.predictions)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f'Scoring failed: {error}\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
