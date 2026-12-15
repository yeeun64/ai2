import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from museum_relations.io import write_jsonl
from museum_relations.photos import import_installations


class InstallationImportTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(".scratch")
        scratch.mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.image = self.folder / "synthetic.png"
        Image.new("RGB", (24, 18)).save(self.image)
        self.inventory = self.folder / "inventory.jsonl"
        self.manifest = self.folder / "import.jsonl"
        self.output = self.folder / "output"
        self.rows = [
            {"exhibition_id": 9, "photo_id": key, "source_url":
             f"https://www.moma.org/calendar/exhibitions/9/installation_images/{key}",
             "byte_acquisition": "not_acquired"}
            for key in (19, 20)
        ]
        write_jsonl(self.inventory, self.rows)

    def record(self, row, digest=None):
        return {"photo_id": row["photo_id"], "source_url": row["source_url"],
                "provenance": "synthetic test fixture", "research_access_basis": "generated test image",
                "local_path": str(self.image),
                "sha256": digest or hashlib.sha256(self.image.read_bytes()).hexdigest()}

    def test_import_detects_identical_bytes_without_review_claim(self):
        write_jsonl(self.manifest, [self.record(row) for row in self.rows])
        result = import_installations(self.inventory, self.manifest, self.output)
        self.assertEqual(result["image_bytes_verified"], 2)
        self.assertEqual(result["unique_image_hashes"], 1)
        self.assertFalse(result["empirical_adjacency"])
        for line in (self.output / "photo_manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            self.assertEqual((row["width"], row["height"], row["identical_bytes_in_import"]), (24, 18, 2))

    def test_hash_failure_produces_no_verified_import(self):
        write_jsonl(self.manifest, [self.record(self.rows[0], "0" * 64)])
        with self.assertRaisesRegex(ValueError, "unexpected SHA-256"):
            import_installations(self.inventory, self.manifest, self.output)
        self.assertFalse((self.output / "installation_import_audit.json").exists())
