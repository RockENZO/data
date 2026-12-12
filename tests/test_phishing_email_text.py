"""Phishing email ingestion keeps the message body (optional pandas stack)."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('pandas'), 'optional raw-ingestion pandas dependency')
class PhishingEmailTextTests(unittest.TestCase):
    def ingest(self, name, csv_text):
        import corrected_fraud_detection_processor as raw

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp, 'phishing email datasets')
            folder.mkdir()
            (folder / name).write_text(csv_text, encoding='utf-8')
            processor = raw.CorrectedFraudDataProcessor(temp)
            processor.process_phishing_email_datasets()
        return [(row['text'], row['binary_label']) for row in processor.combined_data]

    def test_subject_and_body_are_both_kept(self):
        # Header layout of CEAS_08.csv; Enron/Ling use subject,body,label.
        rows = self.ingest('CEAS_08.csv',
                           'sender,receiver,date,subject,body,label,urls\n'
                           'a@x,b@y,today,Account notice,"Verify your password at http://x now",1,1\n'
                           'a@x,b@y,today,,"Minutes from the meeting attached",0,0\n'
                           'a@x,b@y,today,Subject only,,1,0\n'
                           'a@x,b@y,today,,,0,0\n')
        # Before the fix the text was the subject alone and blank-subject rows were dropped.
        self.assertEqual(rows, [('Account notice Verify your password at http://x now', 1),
                                ('Minutes from the meeting attached', 0),
                                ('Subject only', 1)])

    def test_single_full_text_column_is_unchanged(self):
        rows = self.ingest('phishing_email.csv',
                           'text_combined,label\n"claim your reward today",1\n"lunch at noon",0\n')
        self.assertEqual(rows, [('claim your reward today', 1), ('lunch at noon', 0)])

    def test_text_column_wins_over_email_named_label(self):
        rows = self.ingest('Phishing_Email.csv',
                           'Email Text,Email Type,label\n"Reset your bank PIN",Phishing Email,1\n')
        self.assertEqual(rows, [('Reset your bank PIN', 1)])

    def test_column_choice(self):
        from corrected_fraud_detection_processor import _email_text_columns

        self.assertEqual(_email_text_columns(['sender', 'subject', 'body', 'label']), ['subject', 'body'])
        self.assertEqual(_email_text_columns(['Email Type', 'Email Text']), ['Email Text'])
        self.assertEqual(_email_text_columns(['id', 'label']), [])


if __name__ == '__main__':
    unittest.main()
