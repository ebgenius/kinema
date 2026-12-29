# Maintaining the Kinema guide

Work from `github-page` with Python 3.12+ and uv. Preview the current guide
with `uv run --group docs mkdocs serve`. Check links with
`uv run --group docs mkdocs build --strict`. The version menu is added only
by the full build.

## Build the Pages artifact

Use a full clone with release tags and Pages history. From the repository root run

```sh
git fetch origin github-page --tags
uv run --group docs python .github/scripts/build_docs.py
uv run --group docs python -m http.server 8000 --directory site
```

Open [the local site](http://127.0.0.1:8000/) and try **Change version**
from a nested tutorial. It preserves the page if it exists and falls back
to the selected guide’s home otherwise. For a review checkout based on the
extension branch, replace `uv run --group docs` with
`uv run --no-project --with mkdocs-material==9.7.7`.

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
