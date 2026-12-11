#!/usr/bin/env python3
r"""Build verified arXiv source tarball AND double-blind anonymous PDF from manuscript/main.tex.

1. Recompiles manuscript/main.pdf + main.bbl cleanly (zero warnings, zero overfulls).
2. Builds self-contained arXiv tarball `dist/cacheopt-arxiv-2026-12.tar.gz` (flat `figures/` and
   `tables/` paths, pre-built `main.bbl`, `\pdfoutput=1`) and verifies 3-pass pdflatex in an
   isolated clean temp directory without running bibtex.
3. Builds double-blind anonymous PDF `dist/cacheopt-double-blind-anon.pdf` (replacing author,
   email, and non-anonymous GitHub URL) and verifies zero warnings & zero identity leaks.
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
OUT_ANON_PDF = DIST_DIR / "cacheopt-double-blind-anon.pdf"


def _tex_env() -> dict:
    env = dict(os.environ)
    env["PATH"] = f"/Users/admin/Library/TinyTeX/bin/universal-darwin:{env.get('PATH', '')}"
    return env


def _check_warns(stdout: str, label: str) -> None:
    warns = [
        l for l in stdout.splitlines()
        if re.search(r"Warning|Overfull|Undefined|Error|^!", l)
    ]
    if warns:
        raise RuntimeError(f"[{label}] LaTeX warnings/overfulls detected:\n" + "\n".join(warns))


def main() -> None:
    env = _tex_env()
    # 1. Recompile manuscript/main.pdf + main.bbl
    last_out = ""
    for cmd in (
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["bibtex", "main"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
        ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ):
        res = subprocess.run(cmd, cwd=MS_DIR, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Command failed: {cmd}\n{res.stdout[-1500:]}\n{res.stderr[-500:]}")
        last_out = res.stdout
    _check_warns(last_out, "manuscript/main.tex")

    tex_src = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    arxiv_tex = tex_src.replace("../figures/", "figures/")
    assert "../" not in arxiv_tex, "Found disallowed parent directory path in arXiv main.tex!"
    assert r"\pdfoutput=1" in arxiv_tex.splitlines()[0], "Missing \\pdfoutput=1 on line 1!"

    fig_pdfs = sorted(set(re.findall(r"figures/([A-Za-z0-9_\-]+\.pdf)", arxiv_tex)))
    tab_texs = sorted(set(re.findall(r"tables/([A-Za-z0-9_\-]+\.tex)", arxiv_tex)))
    assert len(fig_pdfs) == 7, f"Expected 7 vector PDF figures, got {fig_pdfs}"
    assert len(tab_texs) >= 13, f"Expected >=13 tables/macros, got {tab_texs}"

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

        with tarfile.open(OUT_TAR, "w:gz") as tar:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    tar.add(p, arcname=str(p.relative_to(stage)))

        # 2. Verify clean arXiv-style 3-pass compilation (no bibtex!)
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
        _check_warns(res.stdout, "arXiv isolated verify")
        built_pdf = verify_dir / "main.pdf"
        assert built_pdf.exists() and built_pdf.stat().st_size > 500_000

        # 3. Build double-blind anonymous PDF (fixes C5: strips author, email, GitHub username)
        anon_dir = Path(tmp) / "anon_build"
        shutil.copytree(stage, anon_dir)
        anon_tex = re.sub(
            r"\\author\{.*?\n\}",
            r"\\author{\n  Anonymous Authors \\\\\n  \\small Code \\& Logs: Anonymized Supplementary Archive\n}",
            arxiv_tex,
            count=1,
            flags=re.S,
        )
        assert "Kangqi" not in anon_tex and "1808182191" not in anon_tex and "BlankShuvi" not in anon_tex, \
            "Identity leak detected in anonymous tex!"
        (anon_dir / "main.tex").write_text(anon_tex, encoding="utf-8")
        for run_i in range(3):
            res_a = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                cwd=anon_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            if res_a.returncode != 0:
                raise RuntimeError(f"Anon pdflatex failed (pass {run_i+1}):\n{res_a.stdout[-2000:]}")
        _check_warns(res_a.stdout, "double-blind anonymous PDF")
        shutil.copy2(anon_dir / "main.pdf", OUT_ANON_PDF)

        print(f"[ARXIV BUNDLE VERIFIED OK] {OUT_TAR}")
        print(f"  Archive size : {OUT_TAR.stat().st_size / 1024:.1f} KB ({len(members)} files)")
        print(f"  Verified PDF : {built_pdf.stat().st_size / 1024:.1f} KB (0 errors, 0 warnings, 0 overfulls)")
        print(f"[ANON PDF VERIFIED OK]     {OUT_ANON_PDF} ({OUT_ANON_PDF.stat().st_size / 1024:.1f} KB, 0 identity leaks)")


if __name__ == "__main__":
    main()
