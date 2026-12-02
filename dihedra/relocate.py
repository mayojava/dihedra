"""Rebase current catalog paths after moving a stopped project's data directory.

Historical run manifests/events are retained verbatim as execution provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path


def relocate_catalog(data_dir, old_root, new_root):
    data_dir, old_root, new_root = map(
        lambda p: Path(p).absolute(), (data_dir, old_root, new_root)
    )
    database = data_dir / "catalog.sqlite"
    if not database.is_file():
        raise ValueError(f"No catalog at {database}")

    def moved(value):
        if not value:
            return value
        try:
            return str(new_root / Path(value).relative_to(old_root))
        except ValueError:
            return value

    with sqlite3.connect(database) as db:
        models, tensors = [], []
        for mid, raw in db.execute("SELECT id,record FROM models"):
            record = json.loads(raw)
            if moved(record["source"]) == record["source"]:
                continue
            for key in ("source", "directory", "gguf_file"):
                if key in record:
                    record[key] = moved(record[key])
            for file in record["files"]:
                file["path"] = moved(file["path"])
                stat = Path(file["path"]).stat()
                if (stat.st_size, stat.st_mtime_ns) != (file["size"], file["mtime_ns"]):
                    raise ValueError(
                        f"Moved weight file changed: {file['path']}. No catalog updates were made."
                    )
            record["source_fingerprint"] = hashlib.sha256(
                json.dumps(record["files"], sort_keys=True).encode()
            ).hexdigest()
            models.append((record["source"], json.dumps(record), mid))
        for tid, raw in db.execute("SELECT id,record FROM tensors"):
            record = json.loads(raw)
            if moved(record["file"]) != record["file"]:
                record["file"] = moved(record["file"])
                tensors.append((json.dumps(record), tid))
        if not models and not tensors:
            return {"models": 0, "tensors": 0, "backup": None}
        backups = data_dir / "backups"
        backups.mkdir(exist_ok=True)
        backup = backups / f"catalog-before-relocation-{time.time_ns()}.sqlite"
        with sqlite3.connect(backup) as copy:
            db.backup(copy)
        with db:
            db.executemany("UPDATE models SET source=?,record=? WHERE id=?", models)
            db.executemany("UPDATE tensors SET record=? WHERE id=?", tensors)
        return {"models": len(models), "tensors": len(tensors), "backup": str(backup)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", required=True)
    parser.add_argument(
        "--new-root", default=str(Path(__file__).resolve().parent.parent)
    )
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    print(
        json.dumps(
            relocate_catalog(
                args.data_dir or Path(args.new_root) / ".dihedra",
                args.old_root,
                args.new_root,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
