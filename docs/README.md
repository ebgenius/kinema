# Maintaining the Kinema guide

Use Python 3.12+ with uv. These isolated commands work on both the Pages
branch and a release-based review checkout without installing the extension.

```sh
uv run --no-project --with mkdocs-material==9.7.7 mkdocs serve
uv run --no-project --with mkdocs-material==9.7.7 mkdocs build --strict
```

Stop the preview with Ctrl+C before building. The full build adds the version menu.

## Build the Pages artifact

Use a full clone with release tags and Pages history. From the repository root run

```sh
git fetch origin github-page --tags
uv run --no-project --with mkdocs-material==9.7.7 python .github/scripts/build_docs.py
uv run --no-project python -m http.server 8000 --directory site
```

Open [the local site](http://127.0.0.1:8000/) and try **Change version**
from a nested tutorial. It preserves the page if it exists and falls back
to the selected guide’s home otherwise. The Pages workflow uses the locked `docs` dependency group on `github-page`.

## Publish the next version

The release tags contain the extension. The documentation lives on a
separate branch. Never publish the extension tree over the Pages branch.

1. Before editing for a new release, record the full commit ID of the last
   published `github-page` guide. In `.github/scripts/build_docs.py` add it
   to `ARCHIVES` with the outgoing tag, e.g. `("v0.7.0",)`.
2. Set `CURRENT` to the new published tag. Update the install links, examples
   and screenshots. Use a shared tuple only for a guide that covered several
   releases together. The original snapshots published for 0.2–0.3,
   0.3.1–0.4 and 0.5–0.6 are shared and labelled accordingly.
3. Run the full build above. Verify the root, the tag permalink and an old
   guide. The root follows the latest guide. Each tag also has its own search
   index and assets. The builder reads only `docs/` and `mkdocs.yml` from
   the pinned historical revisions.
4. Merge the docs change into `github-page`. The Pages workflow builds the
   complete site and publishes one artifact. A tag push alone does not publish
   a guide. Run the workflow manually on `github-page` to redeploy.
