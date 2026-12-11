#!/usr/bin/env python3
"""Build a self-contained, arXiv-compliant source tarball and verify clean pdflatex compilation.

Mimics arXiv AutoTeX:
  - Rewrites `../figures/` -> `figures/` inside the packaged `main.tex` (no parent traversal).
  - Includes pre-generated `main.bbl` (required by arXiv) alongside `references.bib`, `tables/*.tex`,
    and ONLY the vector PDF figures referenced by `main.tex`.
  - Excludes `.aux`, `.log`, `.out`, `.blg`, `.png`, and pre-built `main.pdf`.
  - Extracts the finished `.tar.gz` into a clean temp directory and runs `pdflatex` twice
    (without bibtex) to guarantee zero errors, zero warnings, and zero overfull hboxes on arXiv.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
FIG_DIR = ROOT / "figures"
DIST_DIR = ROOT / "dist"
OUT_TAR = DIST_DIR / "cacheopt-arxiv-2026-12.tar.gz"


def _tex_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = f"/Users/admin/Library/TinyTeX/bin/universal-darwin:{env.get('PATH', '')}"
    return env


def main() -> None:
    env = _tex_env()
    # 1. Recompile manuscript/main.pdf + main.bbl cleanly first
    for cmd in (
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ):
        res = subprocess.run(cmd, cwd=MS_DIR, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}\n{res.stdout[-1500:]}\n{res.stderr[-500:]}")

    tex_src = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    arxiv_tex = tex_src.replace("../figures/", "figures/")
    assert "../" not in arxiv_tex, "Found disallowed parent directory path in arXiv main.tex!"
    assert r"\pdfoutput=1" in arxiv_tex.splitlines()[0], "Missing \\pdfoutput=1 on line 1!"

    # Discover exact referenced figures & tables
    fig_pdfs = sorted(set(re.findall(r"figures/([A-Za-z0-9_\-]+\.pdf)", arxiv_tex)))
    tab_texs = sorted(set(re.findall(r"tables/([A-Za-z0-9_\-]+\.tex)", arxiv_tex)))
    assert len(fig_pdfs) == 7, f"Expected 7 vector PDF figures, got {fig_pdfs}"
    assert len(tab_texs) == 12, f"Expected 12 LaTeX tables, got {tab_texs}"

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        (stage / "figures").mkdir(parents=True)
        (stage / "tables").mkdir(parents=True)

        (stage / "main.tex").write_text(arxiv_tex, encoding="utf-8")
        shutil.copy2(MS_DIR / "main.bbl", stage / "main.bbl")
        shutil.copy2(MS_DIR / "references.bib", stage / "references.bib")
        for f in fig_pdfs:
            shutil.copy2(FIG_DIR / f, stage / "figures" / f)
        for t in tab_texs:
            shutil.copy2(MS_DIR / "tables" / t, stage / "tables" / t)

        # Write deterministic gzip tarball with root-level files (arXiv convention)
        with tarfile.open(OUT_TAR, "w:gz") as tar:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    tar.add(p, arcname=str(p.relative_to(stage)))

        # 2. Verify clean arXiv-style compilation from extracted tarball ONLY (no bibtex run!)
        verify_dir = Path(tmp) / "arxiv_verify"
        verify_dir.mkdir()
        with tarfile.open(OUT_TAR, "r:gz") as tar:
            tar.extractall(verify_dir, filter="data")
            members = tar.getnames()

        for run_i in range(3):
            res = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                cwd=verify_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"arXiv verify pdflatex failed (pass {run_i+1}):\n{res.stdout[-2000:]}")

        warns = [
            l for l in res.stdout.splitlines()
            if re.search(r"Warning|Overfull|Undefined|Error|^!", l)
        ]
        assert not warns, f"arXiv verification found LaTeX warnings:\n" + "\n".join(warns)
        built_pdf = verify_dir / "main.pdf"
        assert built_pdf.exists() and built_pdf.stat().st_size > 500_000

        print(f"[ARXIV BUNDLE VERIFIED OK] {OUT_TAR}")
        print(f"  Archive size : {OUT_TAR.stat().st_size / 1024:.1f} KB ({len(members)} files)")
        print(f"  Verified PDF : {built_pdf.stat().st_size / 1024:.1f} KB (0 errors, 0 warnings, 0 overfulls)")
        print("  Contents     :", ", ".join(members))


if __name__ == "__main__":
    main()
