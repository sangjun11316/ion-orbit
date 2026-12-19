"""Check rank-local progress messages without MPI or CUDA."""
import contextlib
import io
import unittest

from runtime import orbit_progress


class ProgressTests(unittest.TestCase):
    def test_batch_counts_and_stage_label(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            progress = orbit_progress(3, "0000:03:00.0", "Loss detection", 27000)
            progress(7200, 4)
            progress(27000, 7)
        lines = log.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("rank=3", lines[0])
        self.assertIn("GPU=0000:03:00.0 Loss detection", lines[0])
        self.assertIn("0/27000 candidates (0.0%)", lines[0])
        self.assertIn("7200/27000 candidates (26.7%)", lines[1])
        self.assertIn("finished mu index 4", lines[1])
        self.assertIn("27000/27000 candidates (100.0%)", lines[2])


if __name__ == "__main__":
    unittest.main()
