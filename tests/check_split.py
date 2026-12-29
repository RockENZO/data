"""Independent integration check for the reviewed Enron split in CI."""
import csv
import json
from pathlib import Path
import sys
import unicodedata


def check(path):
    report = json.loads(path.read_text())
    split = report.pop('split')
    assert report == json.loads(Path('reports/enron_holdout.json').read_text())
    assert split['counts'] == {'train': 171060, 'holdout': 23485, 'excluded': 368}
    root = Path('artifacts/verified')
    csv.field_size_limit(sys.maxsize)
    with (root / 'final_fraud_detection_dataset.csv').open(encoding='utf-8', newline='') as data:
        keys = [' '.join(unicodedata.normalize('NFKC', r['text']).casefold().split())
                for r in csv.DictReader(data)]
    with (root / 'provenance.jsonl').open(encoding='utf-8') as sidecar:
        held = {i for i, line in enumerate(sidecar) if json.loads(line)['dataset'] == 'phishing_Enron'}
    blocked = {keys[i] for i in held}
    excluded = {i for i, key in enumerate(keys) if key in blocked} - held
    train = set(range(len(keys))) - held - excluded
    assert split['row_indices'] == dict(train=sorted(train), holdout=sorted(held), excluded=sorted(excluded))
    print(split['counts'])


if __name__ == '__main__':
    check(Path(sys.argv[1]))
