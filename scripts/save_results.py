"""
Saves the evaluation results (runs/eval) under references/, one file per model, like the earlier
references/results-<date>-<model>.md files.

For each agent model in runs/eval/results.json:
    references/results-<date>-<model>.md             the template rows (the baseline: no LLM) and that model's rows
    references/results-<date>-<model>-packages.csv   the package comparison of the same rows
and the logs of those runs:
    references/results-<date>/template/, references/results-<date>/<model>/
                                                     from runs/eval/archive: Dockerfiles, build logs, transcripts

<model> is written as in the log names: gpt-oss:120b -> gpt-oss_120b. Without agent rows, the template alone
goes to references/results-<date>-template.md.

Usage:
    uv run python -m scripts.save_results                      # every model in results.json, today's date
    uv run python -m scripts.save_results gpt-oss:120b         # one model (e.g. right after its run)
    uv run python -m scripts.save_results --date 2026-12-13    # another date in the names
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from scripts import evaluate as ev

RESULTS = ev.OUT / "results.json"
ARCHIVE = ev.OUT / "archive"
DEST = ev.REFERENCES


def models_in(rows: list[ev.Result]) -> list[str]:
    """The agent models of the rows, each once, in row order."""
    return list(dict.fromkeys(r.model for r in rows if r.mode == "agent"))


def save(rows: list[ev.Result], models: list[str], date: str,
         dest: Path | None = None, archive: Path | None = None) -> list[Path]:
    """Writes one report (and package CSV) per model, plus the archived logs of the runs. Returns the paths."""
    dest, archive = dest or DEST, archive or ARCHIVE
    written: list[Path] = []
    runs = [(m, ev._slug(m)) for m in models] or [("", "template")]
    for model, slug in runs:
        keep = [r for r in rows if r.mode == "template" or (model and r.model == model)]
        title = f"agent ({model}) and template" if model else "template"
        md = dest / f"results-{date}-{slug}.md"
        md.write_text(f"# Pipeline vs reference: {title} (saved {date})\n\n{ev.report(keep)}")
        csv = dest / f"results-{date}-{slug}-packages.csv"
        csv.write_text(ev.packages_csv(keep))
        written += [md, csv]
    logs = dest / f"results-{date}"
    for sub in ["template"] + [slug for model, slug in runs if model]:
        if (archive / sub).is_dir():
            shutil.copytree(archive / sub, logs / sub, dirs_exist_ok=True)
            if logs not in written:
                written.append(logs)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", help="agent models to save (default: every model in results.json)")
    p.add_argument("--date", default=time.strftime("%Y-%m-%d"), help="the date in the file names (default: today)")
    args = p.parse_args(argv)

    if not RESULTS.is_file():
        print(f"no results yet: {RESULTS} is missing; run scripts.evaluate first", file=sys.stderr)
        return 1
    rows = ev.merge([], RESULTS)
    available = models_in(rows)
    unknown = [m for m in args.models if m not in available]
    if unknown:
        p.error(f"no rows for {unknown} in {RESULTS}; models there: {available or 'none (template only)'}")
    for path in save(rows, args.models or available, args.date):
        print(f"saved {path.relative_to(ev.ROOT) if path.is_relative_to(ev.ROOT) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
