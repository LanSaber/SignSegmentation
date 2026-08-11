import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "segmentation_decoding.py"
)
SPEC = importlib.util.spec_from_file_location("segmentation_decoding", MODULE_PATH)
DECODING = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(DECODING)


class PreserveNullDecodingTest(unittest.TestCase):
    def test_keeps_null_and_word_runs(self):
        probabilities = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.7, 0.2, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.6, 0.2],
                [0.6, 0.2, 0.2],
                [0.1, 0.2, 0.7],
                [0.1, 0.1, 0.8],
            ],
            dtype=np.float64,
        )
        content_mask = np.array([False, True, True])

        segments, null_ratio = DECODING.decode_preserve_null(
            probabilities, content_mask
        )

        self.assertEqual(
            [
                (segment["token_col"], segment["orig_start"], segment["orig_end"])
                for segment in segments
            ],
            [(0, 0, 2), (1, 2, 5), (0, 5, 6), (2, 6, 8)],
        )
        self.assertAlmostEqual(null_ratio, 3 / 8)

    def test_margin_and_minimum_duration_turn_weak_words_into_null(self):
        probabilities = np.array(
            [
                [0.40, 0.45, 0.15],  # margin rejects word 1
                [0.10, 0.80, 0.10],  # one-frame word run becomes NULL
                [0.70, 0.20, 0.10],
                [0.10, 0.20, 0.70],
                [0.10, 0.20, 0.70],
            ],
            dtype=np.float64,
        )
        segments, null_ratio = DECODING.decode_preserve_null(
            probabilities,
            np.array([False, True, True]),
            word_null_margin=0.10,
            min_word_segment_frames=2,
        )

        self.assertEqual(
            [
                (segment["token_col"], segment["orig_start"], segment["orig_end"])
                for segment in segments
            ],
            [(0, 0, 3), (2, 3, 5)],
        )
        self.assertAlmostEqual(null_ratio, 3 / 5)

    def test_excluded_columns_cannot_win(self):
        probabilities = np.array([[0.35, 0.20, 0.45]], dtype=np.float64)
        # Column 2 could be punctuation/EOS and must not be decoded.
        segments, null_ratio = DECODING.decode_preserve_null(
            probabilities, np.array([False, True, False])
        )
        self.assertEqual(segments[0]["token_col"], 0)
        self.assertEqual(null_ratio, 1.0)


if __name__ == "__main__":
    unittest.main()
