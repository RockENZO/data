"""The SMS spam.csv source is found where the repository keeps it (optional pandas stack)."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('pandas'), 'optional raw-ingestion pandas dependency')
class RawSpamCsvIngestionTests(unittest.TestCase):
    SPAM_CSV = 'v1,v2,,,\nspam,WINNER! Claim your prize now,,,\nham,See you at lunch,,,\n'

    def ingest(self, relative_path):
        import corrected_fraud_detection_processor as raw

        with tempfile.TemporaryDirectory() as temp:
            spam_csv = Path(temp, relative_path)
            spam_csv.parent.mkdir(parents=True, exist_ok=True)
            # The upstream SMS Spam Collection export is Latin-1 encoded.
            spam_csv.write_text(self.SPAM_CSV, encoding='latin-1')
            processor = raw.CorrectedFraudDataProcessor(temp)
            processor.process_spam_datasets()
            rows = [(Path(row['source_file']).relative_to(temp).as_posix(), row['text'],
                     row['binary_label'], row['detailed_category'])
                    for row in processor.combined_data if row['dataset'] == 'spam_main']
        return processor, rows

    def test_repository_layout_spam_data_folder_is_ingested(self):
        # Before the fix only <data-dir>/spam.csv was read, so `--data-dir .` silently
        # dropped the whole spam_main source kept at `spam data/spam.csv`.
        processor, rows = self.ingest('spam data/spam.csv')
        self.assertEqual(processor.processing_stats['spam_main'], 2)
        self.assertEqual(rows, [('spam data/spam.csv', 'WINNER! Claim your prize now', 1, 'sms_spam'),
                                ('spam data/spam.csv', 'See you at lunch', 0, 'legitimate')])

    def test_historical_root_layout_still_ingested(self):
        processor, rows = self.ingest('spam.csv')
        self.assertEqual(processor.processing_stats['spam_main'], 2)
        self.assertEqual([row[0] for row in rows], ['spam.csv', 'spam.csv'])

    def test_missing_source_is_logged(self):
        import corrected_fraud_detection_processor as raw

        with tempfile.TemporaryDirectory() as temp:
            processor = raw.CorrectedFraudDataProcessor(temp)
            with self.assertLogs(raw.logger, 'WARNING') as logs:
                processor.process_spam_datasets()
        self.assertEqual(processor.combined_data, [])
        self.assertIn('spam.csv', '\n'.join(logs.output))


if __name__ == '__main__':
    unittest.main()
