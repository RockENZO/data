"""Exercise the raw spam-parquet path with the declared pyarrow, on synthetic rows."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('pandas') and importlib.util.find_spec('pyarrow'),
                     'optional raw-ingestion pandas/pyarrow dependencies')
class RawParquetIngestionTests(unittest.TestCase):
    def test_spam_parquet_rows_keep_text_and_labels(self):
        import pandas as pd
        import corrected_fraud_detection_processor as raw

        with tempfile.TemporaryDirectory() as temp:
            spam_dir = Path(temp)/'spam dataset'/'spam'
            spam_dir.mkdir(parents=True)
            pd.DataFrame({'text': ['Claim your prize now', 'Lunch at noon?'],
                          'label': ['spam', 'not_spam']}).to_parquet(
                spam_dir/'train.parquet', engine='pyarrow', index=False)
            processor = raw.CorrectedFraudDataProcessor(temp)
            processor.process_spam_datasets()

        rows = [row for row in processor.combined_data if row['dataset'] == 'spam_parquet']
        self.assertEqual(processor.processing_stats['spam_parquet'], 2)
        self.assertEqual([(row['text'], row['original_label'], row['binary_label'],
                           row['detailed_category']) for row in rows],
                         [('Claim your prize now', 'spam', 1, 'sms_spam'),
                          ('Lunch at noon?', 'not_spam', 0, 'legitimate')])


if __name__ == '__main__':
    unittest.main()
