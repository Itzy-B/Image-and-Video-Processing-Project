import csv
import tempfile
import unittest
from pathlib import Path

from clock_reader.dataset import load_ids, image_paths, write_submission


class DatasetTests(unittest.TestCase):
    def test_kaggle_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            write_submission(path, [('clock.jpg', '12:00'), ('other.jpg', '01:03')])
            self.assertEqual(load_ids(path), ['clock.jpg', 'other.jpg'])
            with path.open(newline='') as stream:
                self.assertEqual(list(csv.reader(stream)), [['ID', 'time'], ['clock.jpg', '12:00'], ['other.jpg', '01:03']])

    def test_invalid_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'submission.csv'
            for rows in [[('clock.jpg', '00:00')], [('a.jpg', '01:00'), ('a.jpg', '02:00')]]:
                with self.assertRaises(ValueError):
                    write_submission(path, rows)
            with self.assertRaises(ValueError):
                image_paths(directory, ['missing.jpg'])
