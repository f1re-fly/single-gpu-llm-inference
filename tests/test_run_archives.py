import hashlib
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.verify_run_archives import verify_archives


class RunArchiveTests(unittest.TestCase):
    def test_verifies_checksum_and_summary_and_reports_missing_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "sources.csv"
            published = root / "published.csv"
            published.write_text("method,count\nordinary,12\n", encoding="utf-8")
            archive_path = root / "public.zip"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("summary.csv", "\ufeffmethod,count\r\nordinary,12\r\n")
            checksum = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            index.write_text("file,archive,member,archive_sha256\n"
                             f"published.csv,public.zip,summary.csv,{checksum}\n"
                             f"published.csv,missing.zip,summary.csv,{checksum}\n", encoding="utf-8")

            report = verify_archives(index, root)
            self.assertFalse(report["complete"])
            self.assertEqual([row["status"] for row in report["archives"]], ["verified", "missing"])
            self.assertTrue(verify_archives(index, root, ["public.zip"])["complete"])
            with self.assertRaisesRegex(ValueError, "absent from source index"):
                verify_archives(index, root, ["another.zip"])

            published.write_text("method,count\nordinary,13\n", encoding="utf-8")
            report = verify_archives(index, root, ["public.zip"])
            self.assertEqual(report["archives"][0]["status"], "summary_mismatch")
            with archive_path.open("ab") as archive:
                archive.write(b"different")
            report = verify_archives(index, root, ["public.zip"])
            self.assertEqual(report["archives"][0]["status"], "checksum_mismatch")


if __name__ == "__main__":
    unittest.main()
