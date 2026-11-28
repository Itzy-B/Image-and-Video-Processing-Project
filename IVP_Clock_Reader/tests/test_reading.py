import unittest


from clock_reader.evaluation import time_error, tolerance_score, summarize, time_minutes
from clock_reader.hand_detection import HandCandidate
from clock_reader.time_reader import choose_hands, read_time


class ReadingTests(unittest.TestCase):
    def test_clock_wrap(self):
        self.assertEqual(time_error('12:59', '01:01'), 2)
        self.assertEqual(time_error('11:59', '12:01'), 2)
        self.assertEqual(time_error('01:03', '12:58'), 5)

    def test_score_boundaries(self):
        for error, score in [(0, 1), (2, 1), (3, .8), (10, .8), (11, .5), (30, .5), (31, 0)]:
            self.assertEqual(tolerance_score(error), score)
        self.assertEqual(summarize([0, 5, 15, 40])['score'], .575)
        self.assertIsNone(summarize([]))

    def test_invalid_time(self):
        for text in ('abc', '12:60', '-1:12'):
            with self.assertRaises(ValueError):
                time_minutes(text)

    def test_choose_hands(self):
        hands = [HandCandidate(120, .78, 4, 1.2), HandCandidate(100, .5, 12, .8)]
        self.assertEqual(read_time(hands), '03:20')
        self.assertIsNone(choose_hands([]))
        self.assertEqual(read_time([]), '12:00')


if __name__ == '__main__':
    unittest.main()
