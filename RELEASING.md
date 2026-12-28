# Releasing Kinema

Releases are cut by hand. Building needs a Blender binary plus the ~341 MB wheel payload,
which is a lot to ask of CI for a project with one maintainer, so this file is the process
rather than a workflow file. Automate it when the manual path has been walked a few times.

Two artefacts come out of a release: a **GitHub release** carrying three platform zips, and
an **extensions.blender.org** submission built from the same zips.

## 1. Bump the version

The version lives in **two** hand-maintained places and they must agree:

| File | Field |
|---|---|
| `src/kinema/blender_manifest.toml` | `version` — this is the one that ships |
| `pyproject.toml` | `project.version` — dev-only, never published |

```bash
uv lock                  # propagates the pyproject bump into uv.lock
uv run pytest tests/unit/test_manifest.py::test_version_matches_pyproject
```

That test exists because a release cut from a half-done bump would publish under the old
number, silently.

The extensions platform keys a release on this version and will reject a re-upload of one
it already has, so the number must be new every time.

## 2. Update the changelog

Move items out of `## [Unreleased]` into a new `## [X.Y.Z] - YYYY-MM-DD` section in
`CHANGELOG.md`, and add the link reference at the bottom. For anything after 0.1.0 the link
is a compare range:

```markdown
[0.2.0]: https://github.com/ebgenius/kinema/compare/v0.1.0...v0.2.0
```

## 3. Build and verify

```bash
rm -rf dist                                # build/ does NOT clean; same-version zips collide
uv run python tools/vendor.py --check      # offline; exits 1 if a pin is stale
uv run python tools/fetch_wheels.py --clean   # only when the payload should change
uv run pytest                              # PYTHONUTF8=1 on Windows
uv run python tools/dev.py link            # see the warning below
uv run python tools/dev.py test
uv run python tools/dev.py validate
uv run python tools/dev.py build
```

> **Check the dev link before trusting `dev.py test`.** The junction into Blender's
> extensions directory has silently reverted to a stale *copy* more than once; the suite
> then tests old code and passes. After `dev.py link`, confirm the target really is a link:
>
> ```powershell
> (Get-Item "$env:APPDATA\Blender Foundation\Blender\5.2\extensions\user_default\kinema").LinkType
> ```
>
> It must print `Junction`, not blank. `dev.py link` sometimes reports
> `mklink failed: Cannot create a file when that file already exists` while still leaving a
> correct junction — Windows defers the directory delete. Verify by content, not by exit code.
>
> This does not affect the built zips: `dev.py build` reads `src/kinema` directly.

`dev.py build` writes `dist/kinema-<version>-<platform>.zip` with **underscored** platform
suffixes (`windows_x64`, `linux_x64`, `macos_arm64`). Confirm all three exist, that their
timestamps are newer than `git log -1 --format=%ci`, and that none exceeds the extensions
platform's ~200 MB limit.

### Verify one zip in a clean profile

1. Point `BLENDER_USER_RESOURCES` at an empty directory. **On Windows, use a short
   path** such as `C:\kprof`. A deep directory under `AppData\Local\Temp` can push
   files inside the wheels past the [Windows path limit](README.md#known-limitations).
2. Install and enable the zip for your platform. Read the full install log.
   **Any `Failed to extract path` line invalidates the check**, even if Blender
   reports `STATUS Installed "kinema"` and enables the extension. Fix the extraction
   failure and retry in a fresh, empty directory.
3. Restart Blender with the same profile. In Blender's Python Console, run
   `import jax` and check that `print(jax.__file__)` points inside the profile.
   Then import a UR5e and verify that PyRoki solves an IK target.

## 4. Tag and publish

```bash
git tag -a vX.Y.Z -m "Kinema vX.Y.Z"
```

```bash
git push origin vX.Y.Z

gh release create vX.Y.Z --title "Kinema vX.Y.Z" --notes-file <notes.md> \
    dist/kinema-X.Y.Z-windows_x64.zip \
    dist/kinema-X.Y.Z-linux_x64.zip \
    dist/kinema-X.Y.Z-macos_arm64.zip
```

**Create the tag and push it in two separate steps**, as above — and if an agent is doing
it, in two separate tool calls.

This is not a git hook. `.claude/hooks/guard-main.ps1` is a Claude Code **PreToolUse** hook:
it inspects the command *string* and decides before any of it runs. Pushing a **named** tag
on `main` is exempt only once `git show-ref --verify refs/tags/vX.Y.Z` succeeds, so a single
call holding both commands is refused — at check time nothing has executed and the tag does
not exist yet.

Two things that claim narrows to, both easy to misread:

- **`git push origin --tags` is exempt without that check** (`Is-TagPush`, line 139), so the
  combined block *would* be allowed in that spelling. Do not reach for it to dodge the
  split: it pushes every local tag, including anything left over from an abandoned attempt.
- **The hook does not care whether the tag is annotated.** `show-ref` succeeds either way.
  `-a` is recommended above for `git describe`, not to satisfy the guard.

And it **fails open** by design — an unparseable payload, an empty command, or a branch it
cannot determine all yield no decision, which reads as allow. So this is the rule in the
ordinary case, not a guarantee. Run by hand in a shell, the combined block is fine; it is
the agent path that needs the split.

Annotated tags (`-a`), so `git describe` treats them as real release points. On Windows,
`gh` may not be on `PATH`; it installs to `C:\Program Files\GitHub CLI\gh.exe`.

Uploading ~360 MB across three assets takes a while.

## 5. Submit to extensions.blender.org

A web upload followed by a public moderation queue — there is no API for this.

**First ever submission:** upload one zip at <https://extensions.blender.org/submit/>.

**Every release, including the first:** the platform takes one file per upload, so the
other two platforms go up through **"upload new version"** on the *same listing*. They are
matched into a single version when the id and version agree and only `platforms` differs.
The UI does not describe this as "add another platform", which is why it looks like you are
about to create duplicates. You are not.

Paste the release notes into the version's description field.

Reviewers check the manifest, the declared permissions and the licensing. Kinema declares
`files` only — the `network` permission went away in 0.3.0 when the catalogue stopped
downloading — and dual GPL-3.0-or-later / MIT licensing with the full texts in `LICENSES/`.

Staff review is strict about what an extension may do at runtime, and the v0.2.0 submission
was rejected over it. What the current tree deliberately does **not** do, all verified from
a clean-profile install rather than by reading the source:

- start a thread, or use `queue` or `subprocess`;
- write to the process environment (`import jax` sets two variables of its own, which is the
  wheel's doing and cannot be undone safely);
- touch `sys.modules`, monkey-patch a dependency, or reach the network;
- add anything to `sys.path`, or register a module outside its own namespace.

### Check the policy warnings before submitting

Blender enforces the last of those itself, and says so in *Preferences → Add-ons*: a warning
triangle, listing every offence. `addon_utils` walks `sys.modules` and flags each module
whose file is inside the extension but whose name is not under `bl_ext.<repo>.<addon>`, plus
any `sys.path` entry inside the extension. 0.2.0 and 0.3.0 shipped with **28** of these —
one per vendored `jaxls`/`pyroki` module, plus the `sys.path` entry that put them there.

This is worth checking on the built zip every release, because the check is invisible until
someone opens the preferences:

```python
# blender --background --factory-startup --python <script>, with a clean
# profile as in step 3. Install the zip, then *exercise* it -- load the solver
# and import a robot -- because an unimported module cannot be flagged and a
# lazy check looks clean while proving nothing.
import addon_utils
addon_utils._extensions_warnings_get._is_first = True
print(addon_utils._extensions_warnings_get())    # must be {}
```

Vendored source is fine; it just has to import under the add-on's own package name.
`tools/vendor.py` rewrites the trees' absolute self-imports to relative ones to make that
true, and fails the vendor run if any survive — `tests/integration/test_extension_policy.py`
asserts the same thing against the dev checkout.

The manifest **cannot be edited on the website** — a change means a new upload, or
converting the extension to a draft. Get `website`, `tagline`, `tags` and `permissions`
right before submitting.

## 6. Update the docs site

The site at <https://ebgenius.github.io/kinema/> lives on the **`github-page` branch**, not
`main`. Nothing links the two, so it does not update itself and it drifts silently — by
v0.1.0 the catalog page still described a fetcher that had been replaced two months earlier.

Create a feature branch from `github-page` and open a PR back into `github-page`, rather than pushing directly to `github-page`: that branch deploys on push, so a direct push publishes unreviewed. Note that the `copilot_review` ruleset
targets the default branch only, so nothing reviews these PRs automatically.

**Always:**

- `docs/getting-started/install.md` — **six** occurrences of the version across three
  filenames, plus the three sizes. Take the sizes from the release assets and note the page
  quotes **decimal MB**, which is what GitHub's own asset listing shows.

**Whenever the sidebar changed** — which is most releases, and the part that actually rots:

| File | What goes stale |
|---|---|
| `docs/reference/sidebar.md` | The panel reference. First to fall behind, and it states the panel *count* in its opening line. |
| `docs/concepts/tcp.md` | Any change to how the TCP is placed, or to what IK aims at. |
| `docs/concepts/ik.md` | Solver behaviour, the budget, what a solve costs. |
| `docs/tutorials/animate-ik.md` | Its "panel while you work" table mirrors the IK panel row for row. |
| `docs/tutorials/bake.md` | Mirrors the bake dialog's options. |
| `docs/getting-started/first-robot.md` | The five-minute tour names each panel in order. |
| `docs/assets/images/*.png` | `kinema_ik_solve.png` and `kinema_viewport_overview.png` both show the sidebar; the second is the site's hero image. |

Two traps:

- `mkdocs build --strict` is what CI runs, and it turns a broken internal link or a dead
  anchor into a build failure. Renaming a heading means updating every inbound link in the
  same commit. Run it locally first — `uv sync --group docs && uv run mkdocs build --strict`.
- The workflow's `paths:` filter is `docs/**`, `mkdocs.yml`, `pyproject.toml`, `uv.lock`,
  `.github/workflows/docs.yml`. A push touching only `README.md`, `src/`, `tests/` or
  `tools/` **does not deploy**. Use `workflow_dispatch` if you need it to.

## 7. After

- Confirm `gh release view vX.Y.Z` lists three assets.
- Confirm the docs site actually rebuilt: the *docs* workflow run should be green and the
  install page should show the new version.
