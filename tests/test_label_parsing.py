"""Raw-label parsing in the legacy ingestion recipe (optional pandas/NumPy stack)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_RAW_DEPS = bool(importlib.util.find_spec('pandas') and importlib.util.find_spec('numpy'))


def categorize(label, type_='', dataset='scam_dialogue_x'):
    from corrected_fraud_detection_processor import CorrectedFraudDataProcessor

    processor = CorrectedFraudDataProcessor('.')
    info = {'label': label, 'type': type_, 'source_file': 'x.csv', 'dataset': dataset}
    return processor.categorize_fraud_type(info, dataset)[:2], processor.correction_stats


@unittest.skipUnless(HAS_RAW_DEPS, 'optional raw-ingestion pandas/NumPy dependencies')
class LabelParsingTests(unittest.TestCase):
    def test_numeric_fraud_labels_are_fraud(self):
        import numpy as np

        # pandas yields 1.0 when a label column has a blank cell and np.int64
        # otherwise; both used to fall through to "legitimate".
        for label in (1, '1', 1.0, np.int64(1), np.float64(1.0), True, 'Spam'):
            with self.subTest(label=label):
                (_, binary), _ = categorize(label)
                self.assertEqual(binary, 1)

    def test_numeric_legitimate_labels_are_legitimate(self):
        import numpy as np

        for label in (0, '0', 0.0, np.int64(0), False, 'ham'):
            with self.subTest(label=label):
                (category, binary), stats = categorize(label)
                self.assertEqual((category, binary), ('legitimate', 0))
                self.assertNotIn('unrecognized_label_defaulted_legitimate', stats)

    def test_missing_or_unknown_labels_are_counted(self):
        for label in (float('nan'), None, 'spamm', 1.5, 2):
            with self.subTest(label=label):
                with self.assertLogs('corrected_fraud_detection_processor', 'WARNING'):
                    (_, binary), stats = categorize(label)
                self.assertEqual(binary, 0)
                self.assertEqual(stats['unrecognized_label_defaulted_legitimate'], 1)

    def test_popupdb_rows_stay_fraud_without_warning(self):
        (_, binary), stats = categorize(None, dataset='popupdb')
        self.assertEqual(binary, 1)
        self.assertNotIn('unrecognized_label_defaulted_legitimate', stats)

    def test_blank_type_cell_does_not_drop_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, 'scam dialogue')
            folder.mkdir()
            (folder / 'x.csv').write_text(
                'dialogue,label,type\n'
                '"Your SSN is suspended, pay now",1,ssn\n'
                '"Pay the overdue invoice today",1,\n'
                '"See you at 3pm",,appointment\n',
                encoding='utf-8',
            )
            from corrected_fraud_detection_processor import CorrectedFraudDataProcessor

            processor = CorrectedFraudDataProcessor(tmp)
            with self.assertLogs('corrected_fraud_detection_processor', 'WARNING'):
                processor.process_dialogue_datasets()
        rows = [(r['text'], r['binary_label'], r['detailed_category'])
                for r in processor.combined_data]
        self.assertEqual(rows[0], ('Your SSN is suspended, pay now', 1, 'ssn_scam'))
        self.assertEqual(rows[1][1], 1)
        self.assertEqual(rows[2][1:], (0, 'legitimate'))
        self.assertEqual(processor.correction_stats['unrecognized_label_defaulted_legitimate'], 1)


if __name__ == '__main__':
    unittest.main()
