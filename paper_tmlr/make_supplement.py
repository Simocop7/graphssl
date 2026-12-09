"""Build the anonymized supplementary archive for the double-blind submission.

Exports the committed repository (``git archive HEAD``: commit before running), drops what
names the authors or is not needed to reproduce the paper, replaces every remaining identifier,
blanks the commit hashes in the result files, and refuses to finish if an identifier is left.

    python paper_tmlr/make_supplement.py            # writes paper_tmlr/supplement.zip
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "paper_tmlr" / "supplement.zip"
LIMIT_MB = 100

# Paths left out of the archive: internal notes and run logs (machine and user names), the paper
# sources (submitted separately), CI that names the repository.
EXCLUDE = (
    "CLAUDE.md",
    "benchmarks/paper/PLAN.md",
    "benchmarks/paper/logs/",
    "paper_tmlr/",
    "paper_arxiv/",
    "paper_gmllm/",
    "paper.tex",
    ".github/",
    ".git-blame-ignore-revs",
)

# Longest first, so that a name is replaced before its parts.
REPLACEMENTS = [
    (r"https?://simocop7\.github\.io/graphssl/?", "https://anonymous.example/docs/"),
    (r"https?://(?:www\.)?github\.com/Simocop7/graphssl", "https://anonymous.example/repo"),
    (r"https?://raw\.githubusercontent\.com/Simocop7/graphssl/main/", ""),
    (r"https?://codecov\.io/gh/Simocop7/graphssl[^\s)\]]*", "https://anonymous.example/coverage"),
    (r"[\w.+-]+@(?:gmail\.com|mail\.polimi\.it|polimi\.it)", "anonymous@example.com"),
    (r"Marco D\. Santambrogio", "Anonymous"),
    (r"Leonardo De Grandis", "Anonymous"),
    (r"Simone Copetti", "Anonymous"),
    (r"simonecopetti", "anonymous"),  # the VM user, in paths of stored tracebacks
    (r"Politecnico di Milano", "the authors' institution"),
    (r"NECSTLab|necst\.it", "the authors' lab"),
    (r"Simocop7|simocop7|simocop", "anonymous"),
]
LEFTOVER = re.compile(
    r"simocop|copetti|santambrogio|de grandis|necst|polimi|politecnico|DEIB", re.IGNORECASE
)
COMMIT = re.compile(r'("commit":\s*)"[0-9a-f]{7,40}"')


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "code"
        root.mkdir()
        archive = subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"], cwd=REPO, capture_output=True, check=True
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(root, filter="data")

        for rel in EXCLUDE:
            path = root / rel
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

        leftovers = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue  # figures and other binary files carry no names
            new = text
            for pattern, repl in REPLACEMENTS:
                new = re.sub(pattern, repl, new)
            if path.suffix == ".json":
                new = COMMIT.sub(r'\1"anonymized"', new)
            if new != text:
                path.write_text(new, encoding="utf-8")
            for match in LEFTOVER.finditer(new):
                line = new[: match.start()].count("\n") + 1
                leftovers.append(f"{path.relative_to(root)}:{line}: {match.group(0)}")
        if leftovers:
            print("Identifiers left, archive not written:", *leftovers[:50], sep="\n")
            sys.exit(1)

        OUT.unlink(missing_ok=True)
        with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                zf.write(path, Path("code") / path.relative_to(root))
    size = OUT.stat().st_size / 2**20
    print(f"wrote {OUT.relative_to(REPO)} ({size:.1f} MB)")
    if size > LIMIT_MB:
        sys.exit(f"over the {LIMIT_MB} MB limit")


if __name__ == "__main__":
    main()
