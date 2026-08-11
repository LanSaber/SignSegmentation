import unittest

from ctc_baseline.wandb_train import metric_payload


class WandbMetricForwardingTest(unittest.TestCase):
    def test_extracts_epoch_metric_record(self):
        payload = metric_payload(
            '{"epoch": 3, "lr": 0.001, "train_loss": 2.5, '
            '"val_loss": 2.0, "val_wer": 0.7, "ignored": 99}'
        )
        self.assertEqual(
            payload,
            {
                "epoch": 3,
                "lr": 0.001,
                "train_loss": 2.5,
                "val_loss": 2.0,
                "val_wer": 0.7,
            },
        )

    def test_ignores_non_metric_output(self):
        self.assertIsNone(metric_payload("training on cuda"))
        self.assertIsNone(metric_payload('{"device": "cuda"}'))


if __name__ == "__main__":
    unittest.main()
