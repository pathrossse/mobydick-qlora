import tempfile
import unittest
from pathlib import Path
from recovery import latest


class RecoveryTests(unittest.TestCase):
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(latest(tmp, "data"))
            for step in (25, 100):
                folder = Path(tmp) / f"checkpoint-{step}"
                folder.mkdir()
                for name in ("adapter_model.safetensors", "adapter_config.json",
                             "optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth"):
                    (folder / name).write_text("test")
                if step == 100:
                    self.assertTrue(latest(tmp, "data").endswith("checkpoint-25"))
                (folder / "complete.txt").write_text("data")
            self.assertEqual(latest(tmp, "data"), str(folder))
            (folder / "optimizer.pt").unlink()
            self.assertTrue(latest(tmp, "data").endswith("checkpoint-25"))
            with self.assertRaises(RuntimeError):
                latest(tmp, "new data")
