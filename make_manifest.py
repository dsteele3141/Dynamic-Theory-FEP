"""Write MANIFEST.txt: every file in code/ with its SHA-256, and the number of checks its last run
passed (lines in results/<name>.out.txt that start with CHECK and end with OK; Lean: theorems reported by
#print axioms). Run from the repository root after run_all.sh:  python3 make_manifest.py"""
import hashlib, pathlib, re

root = pathlib.Path(__file__).resolve().parent
rows = []
for f in sorted((root / "code").rglob("*")):
    if f.suffix not in {".py", ".sage", ".lean"}:
        continue
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    out = root / "results" / ((f.stem if f.suffix == ".py" else f.name) + ".out.txt")
    if not out.exists():
        checks, status = "-", "no output"
    else:
        text = out.read_text(errors="replace")
        if f.suffix == ".lean":
            checks = len(re.findall(r"depends on axioms", text))
            status = "compiled" if "sorryAx" not in text and "error" not in text else "FAILED"
        else:
            checks = sum(1 for l in text.splitlines()
                         if re.match(r"\s*CHECK\b.*:\s*OK\b", l, re.I) or re.match(r"\s*\[?PASS\]?\b", l))
            status = ("passed" if re.search(r"all checks passed|all pass/fail checks .*passed", text, re.I)
                      else "FAILED (expected)" if f.stem == "brownian_from_gas" else "FAILED")
    rows.append(f"{f.relative_to(root).as_posix():55s} {str(checks):>4s}  {status:10s} {sha}")

header = ("# file                                                 checks status     sha256\n"
          f"# {len(rows)} files\n")
(root / "MANIFEST.txt").write_text(header + "\n".join(rows) + "\n")
print(f"MANIFEST.txt: {len(rows)} files")
