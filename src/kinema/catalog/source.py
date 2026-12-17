"""What importing a Catalog Folder entry reads (#105).

:func:`importable` is the one place an entry becomes something to import, so
every route that imports one -- the catalog search, and later the Asset Browser
-- reads entries the same way. Today that is always the entry's description
file, with the xacro arguments its index names. An entry with a built asset
``.blend`` (kinema_catalog's release zips, #118) is to be answered here too, and
nothing that calls this needs to change for it.

Packages aren't part of the answer. A description in a catalog is searched with
every repository in the catalog's ``src/``, which ``io.resolve`` works out from
the file's place (:func:`kinema.catalog.folder.containing`): one description
reaches into another's repository, as TurtleBot 4 does into Create 3's, and the
solver's later reload of the rig has to find the same packages. Where one of
those repositories isn't cloned, :func:`unresolved` says so once the import has
failed for it.

Nothing here uses the network, and nothing here imports ``bpy``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .folder import SOURCES, FolderEntry, inside, within

#: The clone command for one submodule, over anonymous HTTPS as kinema_catalog's
#: launcher clones them: every fork is public, and ``.gitmodules`` names SSH URLs,
#: which need a key.
CLONE = (
    'git -C "{root}" -c url."https://github.com/".insteadOf=git@github.com: '
    "submodule update --init -- {submodule}"
)

#: A submodule named so that the command needs no quoting in any shell it may be
#: pasted into: ``bash``, PowerShell or ``cmd``, whose quoting rules differ. The
#: catalog's are all like this; another is named with no command.
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_.+-]+(/[A-Za-z0-9_.+-]+)*")
#: What the catalog's directory, double-quoted and written with forward slashes,
#: which git takes on every system, may hold for the same: no quote, nor the
#: typographic double quotes PowerShell reads as one, nothing ``bash`` or
#: PowerShell expands inside double quotes, or ``cmd`` anywhere, and no
#: backslash, which ``bash`` reads as an escape there.
_QUOTED_PATH = re.compile(r'[^"\u201c\u201d\u201e$`%!\\\x00-\x1f]+')
#: How xacrodoc says it can't find a package, in whichever file of the
#: description named it.
_NOT_FOUND = re.compile(r"Package not found: ([\w.-]+)")


@dataclass(frozen=True)
class Importable:
    """An entry, as it is imported. ``problem`` is set when it can't be: the
    other fields then say nothing."""

    #: The description file.
    path: Path
    #: The entry's xacro arguments, in the syntax the import takes:
    #: ``name:=ur5e ur_type:=ur5e``.
    xacro_args: str = ""
    #: Why it can't be imported, in a line.
    problem: str = ""
    #: The command that would make it importable, to copy, where there is one.
    command: str = ""


def importable(entry: FolderEntry) -> Importable:
    """What importing ``entry`` reads, or why it can't."""
    from ..io.xacro_args import format_args

    submodule = Path(SOURCES, entry.submodule)
    # The schema asks only for strings: a path an index names must stay in it,
    # or a pick would read files from anywhere. By its spelling first, then
    # with its links followed.
    for field, value, path in (
        ("submodule", entry.submodule, submodule.as_posix()),
        ("entry", entry.entry, entry.entry),
        ("mesh_base", entry.mesh_base, entry.mesh_base),
    ):
        if path is None:
            continue
        if not within(path):
            return Importable(
                entry.path, problem=f"{entry.name}: its {field} {value} is outside the catalog"
            )
        if not inside(entry.root, path):
            return Importable(
                entry.path,
                problem=(
                    f"{entry.name}: its {field} {value} leads outside the catalog through a link"
                ),
            )
    try:
        cloned = _has_files(entry.root / submodule)
    except OSError as error:
        return Importable(
            entry.path, problem=f"{entry.name}: {submodule.as_posix()} can't be read: {error}"
        )
    if not cloned:
        return _not_there(entry, {entry.submodule: ()})
    try:
        present = entry.path.is_file()
    except OSError:
        present = False
    if not present:
        return Importable(entry.path, problem=f"{entry.name}: no {entry.relative_path}")
    return Importable(entry.path, xacro_args=format_args(dict(entry.args)))


def unresolved(entry: FolderEntry, error: str) -> Importable | None:
    """Why ``entry``'s import failed with ``error``, where that is a package in
    another of the catalog's submodules, not cloned: TurtleBot 4's description
    includes Create 3's, from ``create3_sim``. None for any other failure.

    Asked once the import has failed, as only the render knows what a
    description needs: a package named in a comment, or in a branch its
    arguments leave out, isn't needed, and one in the Package Search Paths is
    found there.

    The index doesn't say which submodule holds a package, and one not cloned
    can't be looked into, so the package is taken to be in the submodule of an
    entry whose path goes through a directory of its name, as
    ``irobot_create_description`` is in the Create 3 entry's."""
    from .folder import load

    found = _NOT_FOUND.search(error)
    if found is None:
        return None
    package = found.group(1)
    holders = set()
    for other in load(entry.folder).entries:
        if (
            other.root != entry.root
            or other.submodule == entry.submodule
            or not within(other.entry)
            or not within(Path(SOURCES, other.submodule).as_posix())
            # Nor one a link takes out of the catalog: it isn't looked into.
            or not inside(other.root, Path(SOURCES, other.submodule).as_posix())
        ):
            continue
        if package in PurePosixPath(other.entry.replace("\\", "/")).parts:
            holders.add(other.submodule)
    needed = {}
    for submodule in sorted(holders):
        try:
            cloned = _has_files(entry.root / SOURCES / submodule)
        except OSError:
            # The import's own message stands.
            continue
        if not cloned:
            needed[submodule] = (package,)
    return _not_there(entry, needed) if needed else None


def _not_there(entry: FolderEntry, submodules: dict[str, tuple[str, ...]]) -> Importable:
    """``entry``, needing ``submodules`` that aren't there: each with the
    packages it is needed for, or none where it is the entry's own."""
    # kinema_catalog clones its submodules on demand; an unpacked zip has no git
    # to clone them with.
    is_clone = (entry.root / ".git").exists()
    root = entry.root.as_posix()
    paths = [Path(SOURCES, name).as_posix() for name in submodules]
    what = " and ".join(
        f"{path}, for {', '.join(packages)}," if packages else path
        for path, packages in zip(paths, submodules.values(), strict=True)
    )
    verb = "aren't" if len(submodules) > 1 else "isn't"
    plain = all(_PLAIN_NAME.fullmatch(name) for name in submodules) and _QUOTED_PATH.fullmatch(
        root
    )
    return Importable(
        entry.path,
        problem=(
            f"{entry.name}: {what} {verb} cloned"
            if is_clone
            else f"{entry.name}: {what} {verb} in {entry.root}"
        ),
        command=CLONE.format(root=root, submodule=" ".join(paths)) if is_clone and plain else "",
    )


def _has_files(directory: Path) -> bool:
    """Whether ``directory`` holds anything: a submodule not yet cloned is an
    empty directory, or none. Raises OSError where it can't be looked into."""
    try:
        return any(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return False
