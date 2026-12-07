"""Verify archived benchmark ZIPs against the project's source index."""

import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from optimizer.experiments import save_json


def verify_archives(index_path, archive_dir, selected=()):
    index_path = Path(index_path)
    archive_dir = Path(archive_dir).resolve()
    summary_dir = index_path.resolve().parent
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    if not entries:
        raise ValueError("The source index is empty")
    unknown = set(selected) - {row["archive"] for row in entries}
    if unknown:
        raise ValueError(f"Archives absent from source index: {', '.join(sorted(unknown))}")

    findings = []
    for row in entries:
        name = row["archive"]
        if selected and name not in selected:
            continue
        path = (archive_dir / name).resolve()
        summary = (summary_dir / row["file"]).resolve()
        if not path.is_relative_to(archive_dir) or not summary.is_relative_to(summary_dir):
            raise ValueError(f"Path outside archive or summary directory for {name}")
        expected_sha = row["archive_sha256"].lower()
        result = {"archive": name, "summary": row["file"], "member": row["member"], "expected_sha256": expected_sha}
        if not path.is_file():
            findings.append({**result, "status": "missing"})
            continue
        try:
            with path.open("rb") as source:
                checksum = hashlib.sha256()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    checksum.update(block)
            actual_sha = checksum.hexdigest()
            result["actual_sha256"] = actual_sha
            if actual_sha != expected_sha:
                findings.append({**result, "status": "checksum_mismatch"})
                continue
            with ZipFile(path) as archive:
                original = archive.read(row["member"]).decode("utf-8-sig")
            published = summary.read_text(encoding="utf-8-sig")
        except (BadZipFile, KeyError, OSError, UnicodeError) as error:
            findings.append({**result, "status": "unreadable", "error": str(error)})
        else:
            # Git may normalize line endings on checkout.
            status = "verified" if original.replace("\r\n", "\n") == published else "summary_mismatch"
            findings.append({**result, "status": status})
    return {"complete": all(row["status"] == "verified" for row in findings), "archives": findings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("presentation-data/sources.csv"))
    parser.add_argument("--archive-dir", type=Path, default=Path("."))
    parser.add_argument("--archive", action="append", default=[], help="Archive name to check, repeatable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.index.resolve():
        parser.error("The report path must differ from the source index")
    try:
        result = verify_archives(args.index, args.archive_dir, args.archive)
        save_json(args.output, result)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    verified = sum(row["status"] == "verified" for row in result["archives"])
    print(f"Verified {verified}/{len(result['archives'])} archives: {args.output}")
    return int(not result["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
