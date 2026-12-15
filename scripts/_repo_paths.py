#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
_repo_paths.py
==============
Cross-platform path resolution utilities for the
`luad-spatial-exclusion-pure-uni2h` reproducibility repository.

Design principles:
  1. Pure `pathlib.Path` (no OS-specific backslashes or hardcoded drive paths).
  2. Strict separation between read-only `source_data/` and writable outputs:
     all scripts write to `$LUAD_OUT_DIR/<subdir>` or `./reproduced_outputs/<subdir>`
     so trial runs never overwrite archived files or break `MANIFEST_SHA256.txt`.
  3. Clear search priority for inputs:
       (a) `$LUAD_DATA_ROOT` (and optional `$LUAD_ARCHIVE_ROOT` / `$LUAD_EXTRA_SEARCH_DIRS`)
       (b) Repository-bundled `source_data/` subdirectories
       (c) Default `./data` (and `./data_archive`)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
SOURCE_DATA_DIR: Path = REPO_ROOT / "source_data"
SOURCE_SUBDIRS: tuple[str, ...] = (
    "phase2d_5seed_icc",
    "model_predictions",
    "statistical_audits",
    "tables",
    "figure_source_data",
    "checklists",
)


def _normalize_candidates(rel_candidates: Union[str, Path, Sequence[Union[str, Path]]]) -> list[Path]:
    if isinstance(rel_candidates, (str, Path)):
        items: Iterable[Union[str, Path]] = [rel_candidates]
    else:
        items = rel_candidates
    out: list[Path] = []
    for item in items:
        s = str(item).replace("\\", "/").lstrip("/")
        if s:
            out.append(Path(*[p for p in s.split("/") if p and p != "."]))
    return out


def _env_search_roots() -> list[Path]:
    roots: list[Path] = []
    for var in ("LUAD_DATA_ROOT", "LUAD_ARCHIVE_ROOT"):
        val = os.environ.get(var, "").strip()
        if val:
            roots.append(Path(val).expanduser())
    extra = os.environ.get("LUAD_EXTRA_SEARCH_DIRS", "").strip()
    if extra:
        for chunk in extra.split(os.pathsep):
            chunk = chunk.strip()
            if chunk:
                roots.append(Path(chunk).expanduser())
    return roots


def resolve_output_dir(default_subdir: str = "") -> Path:
    """Return a writable output directory that never touches `source_data/`."""
    out_env = os.environ.get("LUAD_OUT_DIR", "").strip()
    base = Path(out_env).expanduser() if out_env else (REPO_ROOT / "reproduced_outputs")
    sub = default_subdir.replace("\\", "/").strip("/")
    target = base.joinpath(*sub.split("/")) if sub else base
    resolved = target.resolve()
    src_resolved = SOURCE_DATA_DIR.resolve()
    if resolved == src_resolved or src_resolved in resolved.parents:
        raise ValueError(
            f"Refusing to write outputs inside read-only source_data directory: {resolved}"
        )
    target.mkdir(parents=True, exist_ok=True)
    return target


def resolve_input(
    rel_candidates: Union[str, Path, Sequence[Union[str, Path]]],
    description: str = "",
    required: bool = True,
    prefer_output_subdir: Optional[str] = None,
) -> Optional[Path]:
    """
    Locate an input file across:
      1. Optional `prefer_output_subdir` under `$LUAD_OUT_DIR` (for chained Tier 2 runs)
      2. `$LUAD_DATA_ROOT`, `$LUAD_ARCHIVE_ROOT`, `$LUAD_EXTRA_SEARCH_DIRS`
      3. Repository-bundled `source_data/` (exact relative match or basename match in known subdirs)
      4. Default `./data` and `./data_archive`
    """
    candidates = _normalize_candidates(rel_candidates)
    basenames = list(dict.fromkeys(c.name for c in candidates))

    # 1. Optional freshly-generated intermediate file in explicit LUAD_OUT_DIR
    out_env = os.environ.get("LUAD_OUT_DIR", "").strip()
    if out_env and prefer_output_subdir:
        sub = prefer_output_subdir.replace("\\", "/").strip("/")
        out_base = Path(out_env).expanduser().joinpath(*sub.split("/"))
        for name in basenames:
            p = out_base / name
            if p.exists():
                return p

    # 2. User-configured external data roots (Tier 2 full re-run)
    for root in _env_search_roots():
        for cand in candidates:
            p = root / cand
            if p.exists():
                return p
        for name in basenames:
            p = root / name
            if p.exists():
                return p

    # 3. Repository-bundled source_data/ (Tier 1 clone-and-run)
    if SOURCE_DATA_DIR.exists():
        for cand in candidates:
            p = SOURCE_DATA_DIR / cand
            if p.exists():
                return p
        for sub in SOURCE_SUBDIRS:
            sub_dir = SOURCE_DATA_DIR / sub
            for name in basenames:
                p = sub_dir / name
                if p.exists():
                    return p

    # 4. Default local ./data and ./data_archive directories
    default_roots = [
        REPO_ROOT / "data",
        REPO_ROOT / "data_archive",
        Path("data"),
        Path("data_archive"),
    ]
    seen_roots: set[Path] = set()
    for root in default_roots:
        r_res = root.resolve()
        if r_res in seen_roots or not root.exists():
            continue
        seen_roots.add(r_res)
        for cand in candidates:
            p = root / cand
            if p.exists():
                return p
        for name in basenames:
            p = root / name
            if p.exists():
                return p

    if not required:
        return None

    desc_txt = f" ({description})" if description else ""
    names_str = ", ".join(basenames)
    raise FileNotFoundError(
        f"Required input file not found{desc_txt}: {names_str}\n"
        "This script requires third-party public cohort files not redistributed in this repository.\n"
        "Please follow DATA_SOURCES.md to download the public cohorts and set LUAD_DATA_ROOT:\n"
        "  export LUAD_DATA_ROOT=/path/to/downloaded_public_data   # Linux / macOS / Colab\n"
        "  $env:LUAD_DATA_ROOT = '/path/to/downloaded_public_data' # Windows PowerShell\n"
        "For zero-download verification using bundled source_data/, run:\n"
        "  python scripts/00_reproduce_and_verify_online.py"
    )
