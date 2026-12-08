"""Regression checks for the generator, its holdouts, and single-frame controls."""
import unittest

import numpy as np
import torch

from classical import classical
from models import MODELS
from stimulus import FONTS, partition, sample


class ExperimentChecks(unittest.TestCase):
    def test_string_partitions_and_replay(self):
        for split in ("train", "validation", "test"):
            for index in range(20):
                video, target, meta = sample(index, split)
                self.assertEqual(partition(meta["label"]), split)
                self.assertTrue(target.any() and not target.all())
                np.testing.assert_array_equal(video, sample(index, split)[0])

    def test_paired_holdouts(self):
        for index in range(8):
            base, matte, meta = sample(index, "test")
            for condition in ("reseed", "speed", "speed4", "font", "stix"):
                clip, target, variant = sample(index, "test", condition=condition)
                self.assertEqual(meta["label"], variant["label"])
                self.assertFalse(np.array_equal(clip, base))
                if condition in {"font", "stix"}:
                    self.assertEqual(variant["face"], FONTS[2 if condition == "font" else 3])
                else:
                    np.testing.assert_array_equal(matte, target)
                if condition in {"speed", "speed4"}:
                    self.assertEqual(variant["dx"], 3 if condition == "speed" else 4)
                    np.testing.assert_array_equal(clip[0], base[0])
                if condition == "reseed":
                    self.assertEqual(meta, variant)

    def test_preroll_preserves_measured_clip(self):
        for index in range(8):
            base, matte, meta = sample(index, "test")
            extended, ext_matte, ext_meta = sample(index, "test", preroll=14)
            self.assertEqual(extended.shape, (22, 32, 80))
            np.testing.assert_array_equal(extended[-8:], base)
            np.testing.assert_array_equal(ext_matte, matte)
            self.assertEqual(ext_meta, meta)

    def test_density_and_static_edge_statistics(self):
        by_size = {1: [], 2: []}
        for index in range(160):
            video, target, meta = sample(index, "validation")
            mask = target.astype(bool)
            dx = mask[:, 1:] != mask[:, :-1]
            both = video[:, :, 1:] * video[:, :, :-1]
            by_size[meta["dot"]].append(
                (video[:, mask].mean() - video[:, ~mask].mean(),
                 both[:, dx].mean() - both[:, ~dx].mean()))
        for diffs in by_size.values():
            self.assertTrue(np.all(np.abs(np.mean(diffs, axis=0)) < 0.02))

    def test_temporal_inputs(self):
        torch.set_num_threads(2)
        clip = torch.from_numpy(sample(0, "validation")[0]).float()[None]
        for name, build in MODELS.items():
            model = build().eval()
            with torch.inference_mode():
                pred = model(clip)
                self.assertEqual(tuple(pred.shape), (1, 32, 80))
                short = model(clip[:, :1])
                self.assertTrue(torch.isfinite(short).all())
                if name == "static":
                    torch.testing.assert_close(pred, short)
        self.assertFalse(classical(clip[0, :1].numpy()).any())
        self.assertFalse(classical(clip[0, :1].expand(8, -1, -1).numpy()).any())


if __name__ == "__main__":
    unittest.main()
