import os
import tempfile
import unittest
from unittest.mock import patch

from app import answer
from dataset import build
from prepare import clean
from qa import supported


class Checks(unittest.TestCase):
    def test_hyphen(self):
        self.assertEqual(clean("sail-\ning   boat"), "sailing boat")

    def test_evidence(self):
        self.assertTrue(supported("boat", "a boat"))
        self.assertFalse(supported("ship", "a boat"))
        self.assertFalse(supported("", "a boat"))
        self.assertFalse(supported("a " * 46, "a " * 48))

    def test_empty(self):
        self.assertEqual(answer("", "unused")[1], "")

    def test_retry_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = os.getcwd()
            try:
                os.chdir(tmp)
                chunks = [dict(page=4, text="The vessel is the Pequod.")]
                with patch("dataset.generate", side_effect=[
                    "bad", '{"instruction":"What is the vessel?", "output":"Titanic"}',
                    '{"instruction":"What is the vessel?", "output":"Pequod"}'
                ]) as mock:
                    for _ in range(2):
                        self.assertEqual(build(None, None, chunks)[0]["output"], "Pequod")
                    self.assertEqual(mock.call_count, 3)
            finally:
                os.chdir(old)
