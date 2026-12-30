"""Exercise the release builder in temporary local repositories, without GitHub."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_docs
from docs_history import LEGACY, archive_refs


class ReleaseTests(unittest.TestCase):
    def test_numeric_order_and_published_stable_only(self):
        published = [
            *LEGACY,
            "v0.9.0",
            "v0.10.0",
            "v1.0.0-rc.1",
            "docs-v0.7.0",
            "v01.0.0",
            "v1.02.0",
            "v1.2.03",
        ]
        self.assertEqual(
            build_docs.stable_versions(published, [*published, "v2.0.0"]),
            ["v0.10.0", "v0.9.0", *reversed(LEGACY)],
        )

    def test_incomplete_history_fails(self):
        with self.assertRaises(ValueError):
            build_docs.stable_versions([*LEGACY, "v0.7.1"], LEGACY)
        with self.assertRaises(ValueError):
            build_docs.stable_versions([], LEGACY)

    def test_archive_refs_preserve_the_original_commits(self):
        refs = archive_refs()
        self.assertEqual(len(set(refs)), len(set(LEGACY.values())))
        for ref in refs:
            sha, tag = ref.split(":refs/tags/docs-")
            self.assertEqual(LEGACY[tag], sha)
            build_docs.git("cat-file", "-e", sha + ":docs/index.md")

    def test_release_source_and_correction_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = root / "site"

            def git(*args):
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=test@example.org",
                        "-c",
                        "commit.gpgSign=false",
                        "-c",
                        "tag.gpgSign=false",
                        *args,
                    ],
                    cwd=root,
                    check=True,
                    capture_output=True,
                )

            git("init")
            (root / "docs").mkdir()
            (root / "mkdocs.yml").write_text(
                "site_name: Test\nrepo_url: https://github.com/example/test\n"
                "site_url: https://example.org/kinema/\ntheme: material\n"
            )
            index = root / "docs/index.md"
            for version in ("v0.7.1", "v0.7.2"):
                index.write_text(f"# Published {version}")
                git("add", "docs", "mkdocs.yml")
                git("commit", "-m", version)
                git("tag", version)
            index.write_text("# Unreleased")
            correction = root / "docs-fixes/v0.7.1/index.md"
            correction.parent.mkdir(parents=True)
            correction.write_text("# Corrected")
            with patch.object(build_docs, "ROOT", root), patch.object(build_docs, "SITE", site):
                stale = site / "v0.6.1/index.html"
                stale.parent.mkdir(parents=True)
                stale.write_text("Obsolete")
                build_docs.build_site(["v0.7.2", "v0.7.1"])
                self.assertFalse(stale.exists())
                for prefix in ("", "v0.7.2"):
                    html = (site / prefix / "index.html").read_text(encoding="utf-8")
                    self.assertIn("Published v0.7.2", html)
                    self.assertNotIn("Unreleased", html)
                    self.assertNotIn("Corrected", html)
                self.assertIn("Corrected", (site / "v0.7.1/index.html").read_text(encoding="utf-8"))
                self.assertEqual(index.read_text(), "# Unreleased")
                correction.parent.rename(root / "docs-fixes/v9.9.9")
                with self.assertRaisesRegex(ValueError, "unknown releases"):
                    build_docs.build_site(["v0.7.2", "v0.7.1"])


if __name__ == "__main__":
    unittest.main()
