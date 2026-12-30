import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_holdout as audit
import score_holdout as scoring
from build_dataset import build, COLUMNS, sha256


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.directory = root / 'output'
        with (root / 'input.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow((*COLUMNS, 'dataset', 'source_file'))
            for text, source, category in [
                ('Straße ONLY', 'a', 'legitimate'), ('STRASSE  only', 'b', 'phishing'),
                ('Ｓtrasse\nonly', 'b', 'phishing'), ('Distinct', 'c', 'legitimate'),
            ]:
                writer.writerow([text, int(category != 'legitimate'), category, 'email', source, 'test.csv'])
        self.expected = build(root / 'input.csv', self.directory)
        self.sidecar = self.directory / 'provenance.jsonl'
        self.reviewed = root / 'reviewed.json'
        self.reviewed.write_text(json.dumps(self.expected))
        override = patch.object(audit, 'REVIEWED', self.reviewed)
        override.start()
        self.addCleanup(override.stop)

    def test_counts_distinct_keys_and_rows_without_exporting_text(self):
        r = audit.audit_holdout(self.directory, ['b'])
        self.assertEqual((r['train_rows'], r['holdout_rows']), (2, 2))
        self.assertEqual(r['shared_normalized_texts'], 1)
        self.assertEqual(r['train_rows_with_overlap'], 1)
        self.assertEqual(r['holdout_rows_with_overlap'], 2)
        self.assertEqual(r['holdout_categories_unseen_in_train'], ['phishing'])
        self.assertEqual(r['categories']['legitimate'], {'train': 2, 'holdout': 0})
        self.assertNotIn('only', json.dumps(r).lower())

    def test_repeatable_selection_does_not_double_count(self):
        r = audit.audit_holdout(self.directory, ['b', 'a', 'b'])
        self.assertEqual(r['held_out'], ['a', 'b'])
        self.assertEqual(r['holdout_rows'], 3)
        self.assertEqual(r['shared_normalized_texts'], 0)

    def test_rejects_unknown_or_empty_partitions(self):
        for selection in ([], ['b', 'missing'], ['a', 'b', 'c']):
            with self.subTest(selection), self.assertRaises(ValueError):
                audit.audit_holdout(self.directory, selection)

    def test_local_manifest_cannot_authorize_modified_inputs(self):
        for path in [self.sidecar, self.directory / 'final_fraud_detection_dataset.csv']:
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, 'differs'):
                audit.audit_holdout(self.directory, ['a'])
            path.write_bytes(original)

    def test_checks_alignment_even_with_matching_hash(self):
        lines = self.sidecar.read_bytes().splitlines(keepends=True)
        for changed in (lines[:-1], lines + lines[:1], lines[::-1],
                        [lines[0].replace(b'"sample_id": "', b'"sample_id": "X')] + lines[1:]):
            self.sidecar.write_bytes(b''.join(changed))
            self.expected['provenance_sha256'] = sha256(self.sidecar)
            self.reviewed.write_text(json.dumps(self.expected))
            with self.assertRaisesRegex(ValueError, 'lengths differ|Misaligned'):
                audit.audit_holdout(self.directory, ['a'])

    def test_cli_prints_report_before_optional_failure(self):
        args = ['audit_holdout.py', '--directory', str(self.directory), '--holdout', 'b']
        with (patch('sys.argv', args + ['--fail-on-overlap']),
              patch('sys.stdout', new_callable=io.StringIO) as output,
              self.assertRaises(SystemExit) as caught):
            audit.main()
        self.assertEqual(caught.exception.code, 1)
        self.assertEqual(json.loads(output.getvalue())['shared_normalized_texts'], 1)

    def test_freeze_keeps_holdout_and_excludes_every_matching_train_row(self):
        report = audit.audit_holdout(self.directory, ['a'], freeze=True)
        split = report.pop('split')
        self.assertEqual(report, audit.audit_holdout(self.directory, ['a']))
        self.assertEqual(split['row_indices'], {'train': [3], 'holdout': [0], 'excluded': [1, 2]})
        self.assertEqual(split['counts'], {'train': 1, 'holdout': 1, 'excluded': 2})
        self.assertEqual(split['categories']['phishing']['excluded'], 2)
        self.assertNotIn('only', json.dumps(split).lower())

    def test_freeze_rejects_empty_effective_training(self):
        with self.assertRaisesRegex(ValueError, 'Empty partition'):
            audit.audit_holdout(self.directory, ['b', 'c'], freeze=True)

    def test_recompute_unseen_after_quarantine(self):
        split = audit.freeze_split([(True, 1, 'phishing'), (False, 1, 'phishing'),
                                    (False, 2, 'legitimate')], {1})
        self.assertEqual(split['holdout_categories_unseen_in_train'], ['phishing'])

    def test_freeze_no_overlap(self):
        first = audit.audit_holdout(self.directory, ['a', 'b'], freeze=True)
        second = audit.audit_holdout(self.directory, ['b', 'a', 'b'], freeze=True)
        self.assertEqual(first, second)
        self.assertEqual(first['split']['row_indices'], {'train': [3], 'holdout': [0, 1, 2], 'excluded': []})

    def freeze(self, sources):
        report = audit.audit_holdout(self.directory, sources, freeze=True)
        path = self.directory / 'split.json'
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        return path

    def test_scoring_uses_index_and_digest_even_when_shuffled(self):
        path = self.freeze(['a', 'b'])
        ids = [json.loads(line)['sample_id'] for line in self.sidecar.read_text().splitlines()]
        predictions = self.directory / 'predictions.csv'
        predictions.write_text('row_index,sample_id,prediction\n'
                               f'2,{ids[2]},sms_spam\n0,{ids[0]},legitimate\n1,{ids[1]},phishing\n')
        result = scoring.score(self.directory, ['b', 'a'], path, predictions)
        self.assertEqual(result['accuracy'], 2 / 3)
        self.assertEqual(result['macro_labels'], ['legitimate', 'phishing'])
        self.assertAlmostEqual(result['macro_f1_supported'], 5 / 6)
        self.assertEqual(result['actual_by_predicted']['phishing']['sms_spam'], 1)
        self.assertIsNone(result['classes']['sms_spam']['recall'])
        self.assertIsNone(result['classes']['job_scam']['f1'])
        self.assertEqual(result['source']['sha256'], sha256(predictions))
        self.assertNotIn(ids[1], json.dumps(result))

    def test_train_majority_after_exclusions_and_missing_predictions(self):
        result = scoring.score(self.directory, ['a'], self.freeze(['a']))
        self.assertEqual(result['source']['label'], 'legitimate')
        self.assertEqual(result['accuracy'], 1)
        result = scoring.score(self.directory, ['b'], self.freeze(['b']))
        self.assertEqual(result['macro_f1_supported'], 0)
        self.assertIsNone(result['classes']['phishing']['precision'])
        self.assertEqual(result['unseen_in_train'], ['phishing'])

    def test_refuses_modified_or_different_split(self):
        path = self.freeze(['b'])
        with self.assertRaisesRegex(ValueError, 'Manifest'):
            scoring.score(self.directory, ['a'], path)
        report = json.loads(path.read_text())
        report['split']['row_indices']['holdout'][0] = 0
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        with self.assertRaisesRegex(ValueError, 'Manifest'):
            scoring.score(self.directory, ['b'], path)

    def test_cli_rejects_invalid_prediction_files_without_scores(self):
        path = self.freeze(['a'])
        ids = [json.loads(line)['sample_id'] for line in self.sidecar.read_text().splitlines()]
        predictions = self.directory / 'predictions.csv'
        args = ['score_holdout.py', '--directory', str(self.directory), '--holdout', 'a',
                '--manifest', str(path), '--predictions', str(predictions)]
        good = f'0,{ids[0]},legitimate\n'
        for body in ['', good * 2, good + f'3,{ids[3]},legitimate\n', f'1,{ids[1]},phishing\n',
                     f'0,{ids[1]},phishing\n', f'0,{ids[0]},other\n', 'x,y,z\n', '0,"', '0,1\n']:
            predictions.write_text('row_index,sample_id,prediction\n' + body)
            with (self.subTest(body=body), patch('sys.argv', args),
                  patch('sys.stdout', new_callable=io.StringIO) as output,
                  patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit) as caught):
                scoring.main()
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(output.getvalue(), '')
