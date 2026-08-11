import unittest

from ctc_baseline.train import learning_rate_for_epoch


class LearningRateScheduleTest(unittest.TestCase):
    def test_one_epoch_smoke_run_uses_base_learning_rate(self):
        self.assertEqual(
            learning_rate_for_epoch(
                base_lr=1.0e-3,
                epoch=0,
                epochs=1,
                warmup_epochs=0,
            ),
            1.0e-3,
        )

    def test_warmup_increases_to_base_learning_rate(self):
        rates = [
            learning_rate_for_epoch(1.0e-3, epoch, epochs=20, warmup_epochs=5)
            for epoch in range(5)
        ]
        self.assertEqual(rates[-1], 1.0e-3)
        self.assertTrue(all(left < right for left, right in zip(rates, rates[1:])))


if __name__ == "__main__":
    unittest.main()
