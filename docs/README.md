# Maintaining the Kinema guide

Work on a branch from `main`. Edit `docs/` alongside user-facing changes.
The [public site](https://ebgenius.github.io/kinema/) follows the highest
published stable release. The working guide can describe upcoming features.

## Preview and check

Use Python 3.13 and uv at the repository root. These commands create an
isolated environment to keep Blender development dependencies intact.

```sh
uv run --isolated --locked --only-group docs mkdocs serve
```

Stop the preview with Ctrl+C, then check links and anchors.

```sh
uv run --isolated --locked --only-group docs mkdocs build --strict
```

## Build all releases

Use a full clone with GitHub CLI access. Fetch tags from the upstream
repository even when your own origin is a fork.

```sh
git fetch https://github.com/ebgenius/kinema.git --tags
```

Before the archival tags exist, also fetch the original docs branch. Skip
this step once the five `docs-v*` tags are available.

```sh
git fetch https://github.com/ebgenius/kinema.git refs/heads/docs/guide-070:refs/remotes/kinema/docs/guide-070
```

Run the checks and build from the repository root.

```sh
uv run --isolated --locked --only-group docs python .github/scripts/test_docs.py
uv run --isolated --locked --only-group docs python .github/scripts/build_docs.py
uv run --no-project python -m http.server 8000 --bind 127.0.0.1 --directory site
```

Open [the local site](http://127.0.0.1:8000/) and switch versions from a
nested article. Missing articles fall back to that guide’s home. The full
build cleans non-hidden output under `site/` before rebuilding the root,
version directories and picker. For offline testing, pass
`--releases FILE` to the builder with one published stable tag per line.

## Publication

| Event | Result |
| --- | --- |
| Docs changes in a PR to `main` or merged into `main` | Check the working guide and all published guides. No deployment. |
| Code-only change | Skip the docs workflow. |
| Published stable GitHub release | Dispatch publication from `main`. The highest stable semantic version becomes the root. |
| Manual **docs** run on `main` | Rebuild published releases with approved corrections. |

A release needs a published GitHub release and a matching `vX.Y.Z` tag.
From 0.7.1 onward the builder reads the tag’s `docs/` and `mkdocs.yml`.
Through 0.7.0 it reads the corresponding pinned documentation commit
in `.github/scripts/docs_history.py`. The common switcher
comes from `overrides/` on `main`. Prereleases, drafts and unpublished tags
stay out of the menu. Update the install links before tagging as described
in [Releasing](../RELEASING.md).

## Correct a published guide

1. Start from the affected release’s article, including any previous
   correction. For example, copy `docs/getting-started/install.md` from
   `v0.7.1` to `docs-fixes/v0.7.1/getting-started/install.md`. For the
   original nine versions use the corresponding commit in
   `.github/scripts/docs_history.py` instead of the extension tag.
2. Edit the copy. Keep paths relative to `docs/`, including images.
   Each file replaces the corresponding file for that version. Update the
   current `docs/` separately if the issue still applies. Never move a tag.
3. Run the full build. Check the affected permalink and a neighbouring
   version. A correction to the latest version also appears at the root.
4. After the PR merges, run `gh workflow run docs.yml --ref main`.
   To undo a correction, revert its files in a PR and publish again.

## One-time migration and rollback

The extension tags through 0.7.0 predate the integrated guide. Five pinned
commits preserve the historical sources. Releases 0.2.0–0.3.0, 0.3.1–0.4.0
and 0.5.0–0.6.0 shared guides. The 0.7.0 snapshot comes from `docs/guide-070`.

1. Keep `github-page` and `docs/guide-070` available through the first
   successful run. After the migration PR merges, run
   `gh workflow run docs.yml --ref main -f expected_tag=v0.7.0 -F archive_history=true`.
   The optional archive job creates five lightweight `docs-v*` tags
   atomically and refuses to replace conflicting refs. Ordinary builds and
   publications cannot write Git refs.
2. Verify the root, all nine version links and the five archival tags
   (`git ls-remote --tags origin "docs-v*"`). Check
   [the release checklist](../RELEASING.md#6-verify-documentation-publication).
3. After verification, remove the `github-page` deployment branch from
   the **github-pages** environment in GitHub Settings. Keep `main`
   authorized. Retain the old branch through the next release cycle.
4. If the migration needs rollback, reauthorize `github-page` temporarily
   and run the original workflow on that branch. Restore publication from
   `main` after the fix and remove the temporary permission again.
