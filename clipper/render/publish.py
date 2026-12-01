"""hand rendered clips to the sibling multi-platform-repurposer.

clipper never uploads anything itself. for each rendered clip it writes the
repurposer's metadata.json shape (title, description, tags) next to the mp4
and builds the repurposer's legacy single-video command, which keeps an
already-vertical short whole (`--mode same-format`) instead of re-clipping it
like the publishing hub's shorts targets do.

dry run (default): the command has no --upload, so the repurposer only
renders per-platform files and writes request json; nothing is sent.
live: `--upload --once` is added; the repurposer still refuses to send
without `--yes`, which is only passed through when the caller gave it.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from clipper.render.render import RenderSidecar

REPURPOSER_ENV = "CLIPPER_REPURPOSER_DIR"
_DEFAULT_REPURPOSER = (
    Path(__file__).resolve().parents[3]
    / "my-youtube-content-automation"
    / "multi-platform-repurposer"
)


@dataclass(frozen=True)
class PublishPlan:
    clip_id: str
    metadata_path: Path
    out_dir: Path
    command: list[str]
    cwd: Path
    live: bool
    confirmed: bool


def repurposer_dir() -> Path:
    return Path(os.environ.get(REPURPOSER_ENV, _DEFAULT_REPURPOSER))


def repurposer_python(root: Path) -> Path:
    for candidate in (root / "venv" / "Scripts" / "python.exe", root / "venv" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    return root / "venv" / "Scripts" / "python.exe"


def clip_metadata(sidecar: RenderSidecar, tags: list[str]) -> dict:
    title = sidecar.title.strip() or sidecar.clip_id
    return {
        "title": title[:100].replace("<", "").replace(">", ""),
        "description": title.replace("<", "").replace(">", ""),
        "tags": tags,
    }


def plan_publish(
    sidecars: list[RenderSidecar],
    clips_dir: Path,
    publish_dir: Path,
    platforms: list[str],
    privacy: str,
    tags: list[str],
    live: bool = False,
    confirmed: bool = False,
) -> list[PublishPlan]:
    root = repurposer_dir()
    python = repurposer_python(root)
    plans = []
    for sidecar in sidecars:
        job = publish_dir / sidecar.clip_id
        job.mkdir(parents=True, exist_ok=True)
        meta_path = job / "metadata.json"
        meta_path.write_text(json.dumps(clip_metadata(sidecar, tags), indent=2), encoding="utf-8")
        cmd = [
            str(python),
            "repurpose.py",
            "--input",
            str((clips_dir / sidecar.video).resolve()),
            "--metadata",
            str(meta_path.resolve()),
            "--platforms",
            ",".join(platforms),
            "--mode",
            "same-format",
            "--out-dir",
            str((job / "repurposer").resolve()),
            "--privacy",
            privacy,
        ]
        if live:
            cmd += ["--upload", "--once"]
            if confirmed:
                cmd.append("--yes")
        plans.append(PublishPlan(sidecar.clip_id, meta_path, job, cmd, root, live, confirmed))
    return plans


def format_command(plan: PublishPlan) -> str:
    quoted = " ".join(f'"{p}"' if " " in p else p for p in plan.command)
    return f"cd {plan.cwd} && {quoted}"


def execute(plan: PublishPlan) -> tuple[int, str]:
    """run the repurposer for one clip. exit code 3 from a live run without
    --yes means "previewed, nothing sent" (its own contract)."""
    if not plan.cwd.is_dir():
        return 1, f"repurposer not found at {plan.cwd} (set {REPURPOSER_ENV})"
    if not Path(plan.command[0]).is_file():
        return 1, f"repurposer venv missing: run `task install` in {plan.cwd}"
    env = {**os.environ, "PYTHONUTF8": "1"}
    result = subprocess.run(
        plan.command,
        cwd=plan.cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=env,
    )
    output = (result.stdout + result.stderr).strip()
    (plan.out_dir / "repurposer.log").write_text(output, encoding="utf-8")
    return result.returncode, output
