import unittest

import numpy as np

from ctc_baseline.alignment import (
    ctc_viterbi_align,
    even_segments,
    extract_midpoint_segments,
    forced_alignment_or_even_fallback,
)


class CTCAlignmentTest(unittest.TestCase):
    def test_even_segments_are_complete_and_non_overlapping(self):
        self.assertEqual(even_segments(10, 3), [[0, 4], [4, 7], [7, 10]])

    def test_viterbi_requires_blank_between_repeated_labels(self):
        logp = np.full((3, 2), -20.0, dtype=np.float64)
        logp[0, 1] = 0.0
        logp[1, 0] = 0.0
        logp[2, 1] = 0.0
        result = ctc_viterbi_align(logp, [1, 1], blank_id=0)
        self.assertEqual(result["state_path"].tolist(), [1, 2, 3])

    def test_midpoint_segments_cover_timeline_with_minimum_duration(self):
        labels = [1, 2, 3]
        state_path = np.asarray([1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6, 6])
        logp = np.full((12, 4), -10.0, dtype=np.float64)
        logp[state_path == 1, 1] = -0.1
        logp[state_path == 3, 2] = -0.1
        logp[state_path == 5, 3] = -0.1
        result = extract_midpoint_segments(
            state_path, labels, logp, min_segment_frames=3
        )
        self.assertEqual(result["segments"][0][0], 0)
        self.assertEqual(result["segments"][-1][1], 12)
        self.assertTrue(
            all(end - start >= 3 for start, end in result["segments"])
        )
        self.assertTrue(
            all(
                left[1] == right[0]
                for left, right in zip(result["segments"], result["segments"][1:])
            )
        )

    def test_duration_failure_falls_back_for_whole_sentence(self):
        logp = np.log(
            np.asarray(
                [
                    [0.1, 0.8, 0.1],
                    [0.8, 0.1, 0.1],
                    [0.1, 0.1, 0.8],
                    [0.8, 0.1, 0.1],
                    [0.1, 0.1, 0.8],
                ],
                dtype=np.float64,
            )
        )
        result = forced_alignment_or_even_fallback(
            logp, [1, 2], blank_id=0, min_segment_frames=3
        )
        self.assertTrue(result["fallback"])
        self.assertEqual(result["segments"], [[0, 3], [3, 5]])
        self.assertTrue(
            all(
                left[1] == right[0]
                for left, right in zip(result["segments"], result["segments"][1:])
            )
        )


if __name__ == "__main__":
    unittest.main()
