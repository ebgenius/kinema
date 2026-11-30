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
solver's later reload of the rig has to find the same packages.

Nothing here uses the network, and nothing here imports ``bpy``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .folder import SOURCES, FolderEntry, within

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
#: A package a description names: ``$(find name)`` in xacro, or a
#: ``package://name/`` path.
_PACKAGE = re.compile(r"\$\(find\s+([\w.-]+)\s*\)|package://([\w.-]+)/")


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
    # or a pick would read files from anywhere.
    for field, value, path in (
        ("submodule", entry.submodule, submodule.as_posix()),
        ("entry", entry.entry, entry.entry),
        ("mesh_base", entry.mesh_base, entry.mesh_base),
    ):
        if path is not None and not within(path):
            return Importable(
                entry.path, problem=f"{entry.name}: its {field} {value} is outside the catalog"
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
    needed = _needed(entry)
    if needed:
        return _not_there(entry, needed)
    return Importable(entry.path, xacro_args=format_args(dict(entry.args)))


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


def _needed(entry: FolderEntry) -> dict[str, tuple[str, ...]]:
    """The catalog's other submodules that ``entry``'s file names a package
    from and that aren't cloned, each with those packages: TurtleBot 4's
    description includes Create 3's, from ``create3_sim``.

    The index doesn't say which submodule holds a package, and one not cloned
    can't be looked into, so a package is taken to be in the submodule of an
    entry whose path goes through a directory of its name, as
    ``irobot_create_description`` is in the Create 3 entry's. Only the file
    itself is read: a package named only in a file it includes is left to the
    import to report."""
    from .folder import load

    try:
        text = entry.path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    names = {found or path for found, path in _PACKAGE.findall(text)}
    holders: dict[str, set[str]] = {}
    for other in load(entry.folder).entries:
        if (
            other.root != entry.root
            or other.submodule == entry.submodule
            or not within(other.entry)
            or not within(Path(SOURCES, other.submodule).as_posix())
        ):
            continue
        parts = PurePosixPath(other.entry.replace("\\", "/")).parts
        for name in names.intersection(parts):
            holders.setdefault(other.submodule, set()).add(name)
    needed = {}
    for submodule, packages in sorted(holders.items()):
        try:
            cloned = _has_files(entry.root / SOURCES / submodule)
        except OSError:
            # The import reads it, and says what it can't.
            continue
        if not cloned:
            needed[submodule] = tuple(sorted(packages))
    return needed


def _has_files(directory: Path) -> bool:
    """Whether ``directory`` holds anything: a submodule not yet cloned is an
    empty directory, or none. Raises OSError where it can't be looked into."""
    try:
        return any(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return False
