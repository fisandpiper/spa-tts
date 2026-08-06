import argparse
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


CATALOG_BASE = (
    "https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/"
    "tts_es_multispeaker_fastpitchhifigan/-/download-file?path="
)


def get_location_and_size(filename: str):
    session = requests.Session()
    session.trust_env = False
    response = session.get(CATALOG_BASE + filename, allow_redirects=False, timeout=60)
    response.raise_for_status()
    location = response.headers["location"]
    head = session.head(location, timeout=60)
    head.raise_for_status()
    return location, int(head.headers["content-length"])


def download_range(location: str, target: Path, start: int, end: int):
    for attempt in range(8):
        session = requests.Session()
        session.trust_env = False
        try:
            response = session.get(
                location,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(30, 120),
            )
            if response.status_code != 206:
                raise RuntimeError(f"Expected HTTP 206, got {response.status_code}")
            position = start
            fd = os.open(target, os.O_WRONLY)
            try:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        os.pwrite(fd, chunk, position)
                        position += len(chunk)
            finally:
                os.close(fd)
            if position != end + 1:
                raise RuntimeError(f"Short range {start}-{end}: stopped at {position}")
            return end - start + 1
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(20, 2 ** attempt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filename")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefix-file", type=Path)
    args = parser.parse_args()

    location, size = get_location_and_size(args.filename)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    resume_at = 0
    with args.output.open("wb") as handle:
        if args.prefix_file:
            resume_at = min(args.prefix_file.stat().st_size, size)
            with args.prefix_file.open("rb") as source:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
        handle.truncate(size)

    remaining = size - resume_at
    chunk = (remaining + args.workers - 1) // args.workers
    ranges = [
        (start, min(size - 1, start + chunk - 1))
        for start in range(resume_at, size, chunk)
    ]
    completed = resume_at
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_range, location, args.output, start, end): (start, end)
            for start, end in ranges
        }
        for future in as_completed(futures):
            completed += future.result()
            print(f"completed {completed}/{size} bytes ({completed / size:.1%})", flush=True)
    if args.output.stat().st_size != size:
        raise RuntimeError("Final file size does not match NGC Content-Length")
    print(f"downloaded {args.filename} -> {args.output} ({size} bytes)")


if __name__ == "__main__":
    main()
