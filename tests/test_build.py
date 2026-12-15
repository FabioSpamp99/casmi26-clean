"""Offline release checks. No Kaggle credentials or model downloads."""
import ast
import base64
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zlib

import build
from tools.check_inputs import CORE, EXTRA, inventory


class BuildTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = build.build(Path(temp), "example_user")
            first = path.read_bytes()
            self.assertLess(len(first), build.LIMIT)
            self.assertEqual(first, build.build(Path(temp), "example_user").read_bytes())
            meta = json.loads((path.parent / "kernel-metadata.json").read_bytes())
            self.assertEqual(meta["code_file"], path.name)
            self.assertEqual(meta["id"], "example_user/casmi26-clean-v2-reproduction")
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(len(set(meta["dataset_sources"])), 10)
            cells = json.loads(first)["cells"]
            self.assertEqual(len(cells), 6)
            for i, (cell, source) in enumerate(zip(cells, build.sources(), strict=True)):
                self.assertFalse(cell["outputs"])
                self.assertIsNone(cell["execution_count"])
                body = "".join(cell["source"])
                if 1 <= i <= 4:
                    blob, = [n.value for n in ast.walk(ast.parse(body))
                             if isinstance(n, ast.Constant) and isinstance(n.value, str)
                             and len(n.value) > 1024]
                    body = zlib.decompress(base64.b64decode(blob, validate=True)).decode()
                self.assertEqual(body, source)

    def test_owner_is_a_username(self):
        with self.assertRaises(ValueError):
            build.build(build.ROOT / "build", "owner/other")

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(inventory(root), (sorted(CORE), sorted(EXTRA)))
            for name in CORE + EXTRA:
                path = root / "synthetic" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(inventory(root), ([], []))

    def test_score_labels(self):
        with (build.ROOT / "docs/results.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["submission"] for r in rows}), 16)
        winner = max(rows, key=lambda row: float(row["private"]))
        self.assertEqual((winner["submission"], winner["selected"]), ("59661080", "false"))
        self.assertEqual([r["private"] for r in rows if r["selected"] == "true"],
                         ["0.375", "0.375"])
