#!/usr/bin/env python3
"""Resumable, range-parallel download of a Hugging Face model repo. Stdlib only.

    hf_fetch.py Qwen/Qwen4-35B-A3B-FP8 /data/models/Qwen4-35B-A3B-FP8 [-j 32] [--verify]

Why this exists: on release day `hf download` stalled for minutes at a time on this checkpoint (33 shards,
60 GB), and one connection per file was no better: the CDN edge had not cached the shards yet, so each
connection pulled from the origin at 2-3 MB/s. Throughput there scales with the number of connections,
not with the link. So every file is cut into 32 MB ranges and a pool of -j connections works through
all ranges of all files.

Each file is written in place into <name>.part at the range's offset; <name>.part.json records the
finished ranges, so a re-run only fetches what is missing (a .part left by `curl -C -` is taken as a
finished prefix). The file is renamed when every range is in, and --verify checks each LFS file's sha256
against the oid the Hub publishes.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HUB = "https://huggingface.co"
CHUNK = 32 << 20


def opener_headers():
    h = {"User-Agent": "hf_fetch/1"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def api(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=opener_headers()), timeout=60) as r:
        return json.load(r), r.headers.get("Link", "")


def list_files(repo, rev):
    url = f"{HUB}/api/models/{repo}/tree/{urllib.parse.quote(rev, safe='')}?recursive=true&limit=1000"
    out = []
    while url:
        page, link = api(url)
        out += [e for e in page if e.get("type") == "file"]
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part[part.find("<") + 1:part.find(">")]
    return out


class File:
    """One file: its ranges, what is done, and the open descriptor the ranges are written through."""

    def __init__(self, repo, rev, entry, dest):
        self.path, self.size = entry["path"], entry["size"]
        self.url = f"{HUB}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{urllib.parse.quote(self.path)}"
        self.final = os.path.join(dest, self.path)
        self.part = self.final + ".part"
        self.state = self.part + ".json"
        self.lock = threading.Lock()
        self.ranges = [(o, min(o + CHUNK, self.size)) for o in range(0, self.size, CHUNK)] or [(0, 0)]
        self.done = set()
        self.fd = None

    def complete(self):
        return os.path.exists(self.final) and os.path.getsize(self.final) == self.size

    def open(self):
        os.makedirs(os.path.dirname(self.final) or ".", exist_ok=True)
        prefix = 0
        if os.path.exists(self.state):
            self.done = set(json.load(open(self.state))["done"])
        elif os.path.exists(self.part):
            prefix = os.path.getsize(self.part)  # a sequential download's contiguous prefix
            self.done = {i for i, (_, end) in enumerate(self.ranges) if end <= prefix}
        self.fd = os.open(self.part, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(self.fd, self.size)
        self.save()

    def save(self):
        tmp = self.state + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"size": self.size, "chunk": CHUNK, "done": sorted(self.done)}, f)
        os.replace(tmp, self.state)

    def fetch_range(self, i):
        start, end = self.ranges[i]
        if end > start:
            last = None
            for attempt in range(12):
                try:
                    req = urllib.request.Request(self.url, headers={**opener_headers(), "Range": f"bytes={start}-{end - 1}"})
                    off = start
                    t_mark, off_mark = time.time(), start
                    with urllib.request.urlopen(req, timeout=45) as r:
                        if r.status != 206 and not (r.status == 200 and start == 0 and end == self.size):
                            raise OSError(f"HTTP {r.status} for a range request")
                        while off < end:
                            buf = r.read(min(1 << 18, end - off))
                            if not buf:
                                break
                            os.pwrite(self.fd, buf, off)
                            off += len(buf)
                            # A crawling connection never times out. Drop one that stays under
                            # 400 kB/s for 12 s: a fresh connection usually lands on a faster path.
                            if time.time() - t_mark > 12:
                                if off - off_mark < 400_000 * 12:
                                    raise OSError("connection too slow")
                                t_mark, off_mark = time.time(), off
                    if off == end:
                        break
                    last = f"short read {off - start}/{end - start}"
                except (OSError, urllib.error.URLError, TimeoutError) as e:
                    last = e
                time.sleep(min(30, 2 + 2 * attempt))
            else:
                raise OSError(f"{self.path} range {i}: {last}")
        with self.lock:
            self.done.add(i)
            self.save()
            finished = len(self.done) == len(self.ranges)
        if finished:
            os.fsync(self.fd)
            os.close(self.fd)
            os.replace(self.part, self.final)
            os.remove(self.state)
        return finished


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("-j", "--jobs", type=int, default=32, help="parallel connections over all files")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--verify", action="store_true", help="sha256 every LFS file against the Hub's oid")
    ap.add_argument("--include", default="", help="only paths containing this substring")
    a = ap.parse_args()

    entries = [e for e in list_files(a.repo, a.revision) if a.include in e["path"]]
    files = [File(a.repo, a.revision, e, a.dest) for e in entries]
    total = sum(f.size for f in files)
    todo = [f for f in files if not f.complete()]
    for f in todo:
        f.open()
    work = [(f, i) for f in todo for i in range(len(f.ranges)) if i not in f.done]
    left = sum(f.ranges[i][1] - f.ranges[i][0] for f, i in work)
    print(f"{a.repo}@{a.revision}: {len(files)} files, {total / 1e9:.1f} GB -> {a.dest}; "
          f"{len(todo)} files and {left / 1e9:.1f} GB to fetch over {a.jobs} connections", flush=True)
    for f in todo:  # every range was already there: just publish the file
        if len(f.done) == len(f.ranges):
            os.close(f.fd)
            os.replace(f.part, f.final)
            os.remove(f.state)

    t0, got, bad = time.time(), 0, []
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(f.fetch_range, i): (f, i) for f, i in work}
        for n, fut in enumerate(as_completed(futs), 1):
            f, i = futs[fut]
            try:
                if fut.result():
                    print(f"ok    {f.path}", flush=True)
                got += f.ranges[i][1] - f.ranges[i][0]
            except OSError as e:
                bad.append(str(e))
            if n % 25 == 0:
                rate = got / max(time.time() - t0, 1e-9)
                print(f"      {got / 1e9:.1f}/{left / 1e9:.1f} GB, {rate / 1e6:.0f} MB/s", flush=True)
    if bad:
        sys.exit(f"{len(bad)} range(s) failed (re-run to resume): {bad[0]}")
    if a.verify:
        lfs = [(f, e["lfs"]["oid"]) for f, e in zip(files, entries) if e.get("lfs", {}).get("oid")]
        with ThreadPoolExecutor(min(a.jobs, 8)) as ex:
            sums = list(ex.map(lambda x: sha256(x[0].final), lfs))
        wrong = [f.path for (f, oid), s in zip(lfs, sums) if s != oid]
        if wrong:
            sys.exit("sha256 mismatch: " + ", ".join(wrong))
        print(f"sha256 ok for {len(lfs)} LFS files", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
