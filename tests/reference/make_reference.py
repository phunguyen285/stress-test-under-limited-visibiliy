"""Phase 0 of REORG_PLAN.md: the reference. Every result file of the current code (data/ and report/, not the run
files) with the hash of its decompressed text, rows and columns. The files themselves stay readable in git at the
reference commit, so a test can compare values, not only hashes.  python tests/reference/make_reference.py"""
import gzip, hashlib, json, os, subprocess

ROOTS = ["data", "report", "data/generated/stage1"]
SKIP = ("data/generated/", "report/vm_logs/", "report/bias/")   # run files (bucket) and exploratory pilots
out = {}
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
files = subprocess.run(["git", "ls-files", "data", "report"], capture_output=True, text=True).stdout.split()
for f in sorted(files):
    if f.startswith(SKIP) and not f.startswith("data/generated/stage1/"):
        continue
    if not f.endswith((".csv", ".csv.gz", ".tex", ".json", ".txt")):
        continue
    raw = open(f, "rb").read()
    text = gzip.decompress(raw) if f.endswith(".gz") else raw
    lines = text.splitlines()
    out[f] = dict(sha256=hashlib.sha256(text).hexdigest(), lines=len(lines),
                  header=lines[0].decode("utf-8", "replace")[:300] if lines else "")
json.dump(dict(commit=commit, files=out), open("tests/reference/reference.json", "w"), indent=1)
print(f"{len(out)} files, reference commit {commit}")
