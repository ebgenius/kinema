"""Build the current guide and a permalink for each Kinema release."""
import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

from mkdocs.commands.build import build
from mkdocs.config import load_config

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
CURRENT = "v0.7.0"
# Release tags contain the extension. These are the corresponding Pages revisions.
ARCHIVES = {
    "cea0d74f9ed84f731591277c4f600b83291952ef": ("v0.6.0", "v0.5.0"),
    "daa5e443383f40688e6dc418409b7a3ad40155e8": ("v0.4.0", "v0.3.2", "v0.3.1"),
    "60204ed00b8e268bf2b606be4515aad3827daeac": ("v0.3.0", "v0.2.0"),
    "306065b29e966d1a0850c5a946936c6616f87a2c": ("v0.1.0",),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    sources = {"": ROOT, CURRENT: ROOT}
    with tempfile.TemporaryDirectory() as tmp:
        for commit, tags in ARCHIVES.items():
            dest = Path(tmp) / commit
            snapshot = git("archive", "--format=tar", commit, "docs", "mkdocs.yml")
            with tarfile.open(fileobj=io.BytesIO(snapshot)) as archive:
                archive.extractall(dest, filter="data")
            for tag in tags:
                if tag in sources:
                    raise ValueError(f"Duplicate documentation version {tag}")
                sources[tag] = dest

        tags = set(git("tag", "--list", "v*").decode().splitlines())
        missing = set(sources) - tags - {""}
        if missing:
            raise ValueError(f"Missing release tags {sorted(missing)}. Fetch full history and tags.")

        pages = {
            tag: {p.relative_to(src / "docs").as_posix() for p in (src / "docs").rglob("*.md")}
            for tag, src in sources.items()
        }
        # The root must build first. MkDocs cleans its own site_dir on each build.
        for tag, src in sources.items():
            config = load_config(
                config_file=str(src / "mkdocs.yml"),
                site_dir=str(SITE / tag),
                strict=True,
            )
            if tag:
                config.site_url += tag + "/"
                config.edit_uri = ""
            config.theme.dirs.insert(0, str(ROOT / "overrides"))
            config.extra.update(
                release=tag or CURRENT,
                latest=CURRENT,
                shared=[t for t, path in sources.items() if t and path == src and t != tag],
                guides=pages,
                prefix="../" if tag else "",
            )
            print(f"Building {tag or 'latest'}", flush=True)
            build(config)
            for artifact in ("index.html", "search/search_index.json"):
                if not (SITE / tag / artifact).is_file():
                    raise RuntimeError(f"Missing {artifact} for {tag or 'latest'}")


if __name__ == "__main__":
    main()
