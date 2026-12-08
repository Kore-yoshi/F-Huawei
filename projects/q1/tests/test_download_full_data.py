"""Offline transport and integrity tests; never download the large inputs."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from urllib.error import URLError


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/download_full_data.py"
SPEC = importlib.util.spec_from_file_location("download_full_data", SCRIPT)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.body = b"original frozen data" * 100
        self.row = {"id": "A2", "path": "real_attachments/A_data_value/nested/a.jsonl.xz",
                    "bytes": len(self.body), "sha256": hashlib.sha256(self.body).hexdigest()}
        self.target = self.root / "nested/a.jsonl.xz"

    def opener(self, request, timeout):
        self.assertEqual(request.full_url, download.BASE_URL + "a.jsonl.xz")
        self.assertEqual(timeout, 60)
        return io.BytesIO(self.body)

    def assert_clean_temporary(self):
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def test_download_and_repeat_do_not_redownload(self):
        self.assertEqual(download.download_one(self.row, self.root, opener=self.opener), "downloaded")
        self.assertEqual(self.target.read_bytes(), self.body)
        def no_network(*args, **kwargs):
            self.fail("matching existing file must not access network")
        self.assertEqual(download.download_one(self.row, self.root, opener=no_network), "already verified")
        self.assert_clean_temporary()

    def test_different_existing_file_preserved(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"user data")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            download.download_one(self.row, self.root, opener=self.opener)
        self.assertEqual(self.target.read_bytes(), b"user data")

    def test_wrong_hash_rejected_without_final_file(self):
        bad = lambda request, timeout: io.BytesIO(b"X" * len(self.body))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download.download_one(self.row, self.root, opener=bad)
        self.assertFalse(self.target.exists())
        self.assert_clean_temporary()

    def test_short_and_oversize_downloads_rejected(self):
        for body in [self.body[:-1], self.body + b"X"]:
            with self.subTest(length=len(body)):
                with self.assertRaises(ValueError):
                    download.download_one(self.row, self.root,
                                          opener=lambda request, timeout: io.BytesIO(body))
                self.assertFalse(self.target.exists())
                self.assert_clean_temporary()

    def test_connection_failure_cleans_temporary_file(self):
        def failure(*args, **kwargs):
            raise URLError("offline test")
        with self.assertRaises(URLError):
            download.download_one(self.row, self.root, opener=failure)
        self.assertFalse(self.target.exists())
        self.assert_clean_temporary()

    def test_interrupted_stream_cleans_temporary_file(self):
        class Interrupted(io.BytesIO):
            def read(self, amount):
                if self.tell():
                    raise OSError("interrupted test")
                return super().read(10)
        with self.assertRaises(OSError):
            download.download_one(self.row, self.root,
                                  opener=lambda request, timeout: Interrupted(self.body))
        self.assertFalse(self.target.exists())
        self.assert_clean_temporary()

    def test_concurrent_different_file_is_not_overwritten(self):
        def race(request, timeout):
            self.target.write_bytes(b"concurrent user data")
            return io.BytesIO(self.body)
        with self.assertRaisesRegex(ValueError, "concurrently created"):
            download.download_one(self.row, self.root, opener=race)
        self.assertEqual(self.target.read_bytes(), b"concurrent user data")
        self.assert_clean_temporary()

    def test_manifest_path_traversal_rejected(self):
        row = dict(self.row, path="real_attachments/A_data_value/../escaped.xz")
        with self.assertRaisesRegex(ValueError, "Unsafe data path"):
            download.download_one(row, self.root, opener=self.opener)

    def test_real_manifest_contains_four_unique_frozen_assets(self):
        rows = download.external_records(download.ROOT / "provenance/input_manifest.json")
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(row["bytes"] for row in rows), 309914000)


if __name__ == "__main__":
    unittest.main()
