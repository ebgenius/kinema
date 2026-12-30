"""Publish only stable guides. The working tree is checked separately by MkDocs."""

import argparse
import io
import logging
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from docs_history import ARCHIVES, LEGACY
from mkdocs.commands.build import build
from mkdocs.config import load_config

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def stable_versions(published, tags):
    versions = {
        v for v in published if re.fullmatch(r"v(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", v)
    }
    missing = (LEGACY.keys() - versions) | (versions - set(tags))
    if missing:
        raise ValueError(
            f"Missing releases or tags {sorted(missing)}. Fetch full history and tags."
        )
    return sorted(versions, key=lambda v: tuple(map(int, v[1:].split("."))), reverse=True)


def extract(tag, dest):
    revision = LEGACY.get(tag, f"refs/tags/{tag}")
    snapshot = git("archive", "--format=tar", revision, "docs", "mkdocs.yml")
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
        archive.extractall(dest, filter="data")
    for path in ("docs/index.md", "mkdocs.yml"):
        if not (dest / path).is_file():
            raise ValueError(f"Missing {path} in {revision}")


def build_site(versions):
    latest = versions[0]
    fixes = ROOT / "docs-fixes"
    if fixes.exists():
        if fixes.is_symlink() or any(p.is_symlink() for p in fixes.rglob("*")):
            raise ValueError("Documentation corrections must use ordinary files")
        unknown = {p.name for p in fixes.iterdir() if p.is_dir()} - set(versions)
        if unknown:
            raise ValueError(f"Corrections for unknown releases: {sorted(unknown)}")

    with tempfile.TemporaryDirectory() as tmp:
        sources = {}
        for tag in versions:
            dest = Path(tmp) / tag
            extract(tag, dest)
            if (fixes / tag).is_dir():
                shutil.copytree(fixes / tag, dest / "docs", dirs_exist_ok=True)
            sources[tag] = dest

        # Build the root first because MkDocs cleans its own site_dir on each build.
        sources = {"": sources[latest], **sources}
        pages = {
            tag: {p.relative_to(src / "docs").as_posix() for p in (src / "docs").rglob("*.md")}
            for tag, src in sources.items()
        }
        for tag, src in sources.items():
            config = load_config(
                config_file=str(src / "mkdocs.yml"),
                site_dir=str(SITE / tag),
                strict=True,
            )
            if tag:
                config.site_url += tag + "/"
            config.edit_uri = "" if tag else "edit/main/docs/"
            release = tag or latest
            shared = ARCHIVES.get(LEGACY.get(release), ())
            config.theme.dirs.insert(0, str(ROOT / "overrides"))
            config.extra.update(
                release=release,
                latest=latest,
                shared=[t for t in shared if t != release],
                guides=pages,
                prefix="../" if tag else "",
            )
            print(f"Building {tag or 'latest'} from {release}", flush=True)
            build(config)
            for artifact in ("index.html", "search/search_index.json"):
                if not (SITE / tag / artifact).is_file():
                    raise RuntimeError(f"Missing {artifact} for {tag or 'latest'}")


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases", type=Path, help="Published stable tags, one per line")
    parser.add_argument("--expect", help="Fail if this release is not visible yet")
    args = parser.parse_args()
    published = (
        args.releases.read_text(encoding="utf-8-sig").splitlines()
        if args.releases
        else subprocess.check_output(
            [
                "gh",
                "api",
                "--paginate",
                "repos/ebgenius/kinema/releases?per_page=100",
                "--jq",
                ".[] | select(.draft == false and .prerelease == false) | .tag_name",
            ],
            text=True,
        ).splitlines()
    )
    versions = stable_versions(published, git("tag", "--list", "v*").decode().splitlines())
    if args.expect and args.expect not in versions:
        raise ValueError(f"Expected published release {args.expect} is missing")
    build_site(versions)


if __name__ == "__main__":
    main()
