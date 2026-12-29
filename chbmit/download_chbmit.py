"""Parallel resumable PhysioNet CHB-MIT downloader (chb01-chb11, excl. chb04 & chb06).

Uses Python's OpenSSL-backed urllib with standard TLS validation, parallel worker
threads, atomic `.part` downloads, and SHA256 verification against PhysioNet's
`SHA256SUMS.txt`.

Example:
    python chbmit/download_chbmit.py --output-dir D:\\chbmit_dataset --workers 6
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://physionet.org/files/chbmit/1.0.0"
DEFAULT_PATIENTS = [f"chb{i:02d}" for i in range(1, 12) if i not in (4, 6)]
META_FILES = ("SUBJECT-INFO", "RECORDS", "RECORDS-WITH-SEIZURES", "SHA256SUMS.txt")
CHUNK_SIZE = 256 * 1024


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=Path(r"D:\chbmit_dataset"))
    p.add_argument("--patients", nargs="+", default=DEFAULT_PATIENTS)
    p.add_argument("--workers", type=int, default=6, help="Parallel download threads.")
    p.add_argument("--seizure-only", action="store_true",
                   help="Download only EDFs listed in RECORDS-WITH-SEIZURES (plus summaries).")
    p.add_argument("--metadata-only", action="store_true",
                   help="Download only metadata and per-patient *-summary.txt files.")
    p.add_argument("--verify-existing", action="store_true",
                   help="Re-verify SHA256 for already downloaded EDFs.")
    return p.parse_args()


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "chbmit-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def load_sha256sums(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            digest, rel = parts[0].lower(), parts[1].lstrip("./")
            mapping[rel] = digest
    return mapping


def download_one(
    rel_path: str,
    dest_dir: Path,
    expected_sha: str | None,
    verify_existing: bool,
    retries: int = 3,
) -> tuple[str, int, str]:
    target = dest_dir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        if not verify_existing or expected_sha is None:
            return rel_path, target.stat().st_size, "skipped"
        if sha256_file(target) == expected_sha:
            return rel_path, target.stat().st_size, "verified"

    part = target.with_suffix(target.suffix + ".part")
    url = f"{BASE_URL}/{rel_path}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chbmit-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
                h = hashlib.sha256()
                size = 0
                while chunk := resp.read(CHUNK_SIZE):
                    out.write(chunk)
                    h.update(chunk)
                    size += len(chunk)
            digest = h.hexdigest().lower()
            if expected_sha and digest != expected_sha:
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA256 mismatch for {rel_path}: got {digest}, expected {expected_sha}")
            part.replace(target)
            return rel_path, size, "downloaded"
        except Exception as exc:
            last_err = exc
            part.unlink(missing_ok=True)
            time.sleep(min(2 * attempt, 6))
    raise RuntimeError(f"Failed downloading {rel_path}: {last_err}") from last_err


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    patients = sorted(set(args.patients))
    print(f"Target dir: {args.output_dir} | Patients ({len(patients)}): {patients}", flush=True)

    # 1. Fetch root metadata
    for name in META_FILES:
        data = fetch_bytes(f"{BASE_URL}/{name}")
        (args.output_dir / name).write_bytes(data)

    sha_map = load_sha256sums(args.output_dir / "SHA256SUMS.txt")
    records = [
        l.strip() for l in (args.output_dir / "RECORDS").read_text(encoding="utf-8").splitlines()
        if l.strip() and l.strip().split("/")[0] in patients
    ]
    seizure_records = {
        l.strip() for l in (args.output_dir / "RECORDS-WITH-SEIZURES").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    # 2. Fetch per-patient summary files
    for p in patients:
        summary_rel = f"{p}/{p}-summary.txt"
        target = args.output_dir / summary_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(fetch_bytes(f"{BASE_URL}/{summary_rel}"))
    print(f"Saved root metadata and {len(patients)} patient summary files.", flush=True)

    if args.metadata_only:
        return

    selected = [r for r in records if (not args.seizure_only or r in seizure_records)]
    print(f"Queued {len(selected)} EDF file(s) with {args.workers} parallel worker(s)...", flush=True)

    t0 = time.perf_counter()
    done_bytes = 0
    done_count = 0
    lock = threading.Lock()
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                download_one,
                rel,
                args.output_dir,
                sha_map.get(rel),
                args.verify_existing,
            ): rel
            for rel in selected
        }
        for fut in as_completed(futures):
            rel = futures[fut]
            try:
                path_rel, nbytes, status = fut.result()
                with lock:
                    done_count += 1
                    if status == "downloaded":
                        done_bytes += nbytes
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    mbps = (done_bytes / (1024 * 1024)) / elapsed
                    print(
                        f"[{done_count:3d}/{len(selected)}] {status:10s} | "
                        f"{path_rel:22s} ({nbytes/1024**2:6.1f} MB) | "
                        f"avg {mbps:5.2f} MB/s",
                        flush=True,
                    )
            except Exception as exc:
                with lock:
                    done_count += 1
                    failures.append((rel, str(exc)))
                    print(f"[{done_count:3d}/{len(selected)}] ERROR      | {rel}: {exc}", flush=True)

    total_sec = time.perf_counter() - t0
    print(
        f"\nFinished in {total_sec/60:.2f} min | Downloaded {done_bytes/1024**3:.2f} GB | "
        f"Errors: {len(failures)}",
        flush=True,
    )
    if failures:
        for rel, msg in failures:
            print(f"  FAILED: {rel} -> {msg}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
