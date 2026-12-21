"""A local kinema_catalog: its ``catalog.json``, read and checked (#105).

kinema_catalog keeps its robots' descriptions in git and lists them in one index,
``catalog.json``, which its ``meshkit index`` builds. Pointed at a clone of it in
the preferences, as the **Catalog Folder**, Kinema's catalog search lists that
index's entries, with what the index says of each: its kind, a robot's category,
its format, its tags and its licence. Without one, there is nothing to search.

What an entry is, the index says in two fields (kinema_catalog #34). ``kind`` is
how it is used: a ``robot`` stands on its own, an ``end_effector`` or a ``hand``
mounts on a robot's flange. ``category`` says which robot, so only a robot has
one. A search row names a robot's category, or anything else's kind
(:attr:`FolderEntry.search_name`). Both are checked against fixed lists, so a
value kinema_catalog adds has to be added here too: until it is, an entry with
it is left out, and its problem shown.

The folder is valid when a ``catalog.json`` is at its top, as in a clone, or one
level down, as in the family release zips unpacked side by side, and lists
entries Kinema reads. Several are merged.

Every entry is checked field by field against what ``catalog.schema.json``
(schema version 2) asks, since Blender carries no JSON Schema validator. An entry
that fails is left out and its problem kept, to be shown, instead of the whole
folder failing. ``tests/unit/test_catalog_folder.py`` holds these checks to a copy
of the schema, so they can't drift apart unseen.

Nothing here uses the network, and nothing here imports ``bpy``.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

#: The index's file name, at the top of a catalog or of each unpacked zip.
INDEX = "catalog.json"
#: The directory beside an index holding its descriptions' repositories, one
#: submodule each.
SOURCES = "src"
#: The index's schema version that this module reads.
SCHEMA_VERSION = 2

#: The fields an index may have at its top; ``schema_version`` and ``entries`` it must.
INDEX_FIELDS = ("$schema", "schema_version", "generated_from", "entries")
#: Every field an entry must have. Of the optional ones, ``category`` a robot
#: must have, and nothing else may (:data:`ROBOT_KINDS`).
REQUIRED = (
    "id", "name", "kind", "family", "maker", "tags", "licence",
    "submodule", "entry", "format", "args", "mesh_base",
)
KINDS = ("robot", "end_effector", "hand", "base", "scene")
#: The kinds that stand on their own, and so have a category.
ROBOT_KINDS = ("robot",)
TOOL_KINDS = ("end_effector", "hand")
#: The URDF links an entry can name, by kind.
_MOUNT_FRAMES = {
    "flange_link": ROBOT_KINDS,
    "mount_link": TOOL_KINDS,
    "tcp_link": TOOL_KINDS,
}
OPTIONAL = ("category", "licence_note", *_MOUNT_FRAMES)
#: A robot's, and only a robot's. ``mobile`` is wheeled or tracked; ``humanoid``
#: covers bipeds and wheeled humanoids alike.
CATEGORIES = ("arm", "dual_arm", "mobile", "mobile_manipulator", "quadruped", "humanoid")
_ENTRY = {
    "xacro": re.compile(r"\.xacro$"),
    "urdf": re.compile(r"\.urdf$"),
    "mjcf": re.compile(r"\.xml$"),
}
FORMATS = tuple(_ENTRY)
_ANY_ENTRY = re.compile(r"\.(xacro|urdf|xml)$")

#: What a kind reads as in a list.
KIND_LABELS = {
    "robot": "Robot",
    "end_effector": "End Effector",
    "hand": "Hand",
    "base": "Base",
    "scene": "Scene",
}

#: What a problem says of an index or directory that couldn't be read, which may
#: be so only for the moment.
UNREAD = "can't be read"

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_NO_SPACE = re.compile(r"^[^ ]*$")
_NAME_NO_SPACE = re.compile(r"^[^ ]+$")


@dataclass(frozen=True)
class FolderEntry:
    """One entry of a catalog folder's index, as the index gives it."""

    id: str
    name: str
    kind: str
    #: A robot's; None for anything else.
    category: str | None
    family: str
    maker: str
    tags: tuple[str, ...]
    licence: str
    submodule: str
    entry: str
    format: str
    args: tuple[tuple[str, str], ...]
    mesh_base: str | None
    #: The directory holding the index this entry came from, which ``entry`` and
    #: ``mesh_base`` are relative to.
    root: Path
    #: The Catalog Folder it was found in: ``root``, or the directory above it.
    folder: Path
    licence_note: str = ""
    flange_link: str | None = None
    mount_link: str | None = None
    tcp_link: str | None = None

    @property
    def key(self) -> str:
        return self.id

    @property
    def label(self) -> str:
        """Its name, which carries its maker already: "ABB IRB 1200-5/0.9"."""
        return self.name

    @property
    def search_name(self) -> str:
        """Its name, with what it is and its format: "Universal Robots UR5e (arm ·
        xacro)", "Two-Finger Gripper (end effector · urdf)". What it is is a
        robot's category, or the kind of anything else. The search matches what
        is typed against this, so typing a category or a kind narrows it."""
        what = self.category if self.kind in ROBOT_KINDS and self.category else self.kind
        return f"{self.name} ({what.replace('_', ' ')} · {self.format})"

    @property
    def description(self) -> str:
        """Kind, a robot's category, tags and licence, as one line:
        "Robot · quadruped · BSD-3-Clause", "End Effector · gripper · MIT"."""
        parts = [KIND_LABELS.get(self.kind, self.kind)]
        if self.category:
            parts.append(self.category.replace("_", " "))
        parts += [tag.replace("_", " ") for tag in self.tags]
        parts.append(self.licence)
        return " · ".join(parts)

    @property
    def path(self) -> Path:
        """The description file to import."""
        return self.root / self.entry

    @property
    def relative_path(self) -> str:
        """The description file from the Catalog Folder, through the unpacked zip
        it is in, if any, with forward slashes."""
        return Path(self.root.relative_to(self.folder), self.entry).as_posix()


@dataclass(frozen=True)
class Folder:
    """A catalog folder as read: its indexes, their entries, and what was wrong."""

    path: Path
    indexes: tuple[Path, ...] = ()
    entries: tuple[FolderEntry, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        """An index was found with entries Kinema reads, so there is a catalog to
        list. One in another schema version lists nothing, and says why."""
        return bool(self.entries)

    def get(self, key: str) -> FolderEntry | None:
        return next((entry for entry in self.entries if entry.id == key), None)


def entry_problems(record) -> list[str]:
    """What is wrong with one record of an index, against schema version 2; none
    when it is a valid entry."""
    if not isinstance(record, dict):
        return ["not an object"]
    problems = [f"no '{name}'" for name in REQUIRED if name not in record]
    problems += [
        f"unknown field '{name}'" for name in record if name not in REQUIRED + OPTIONAL
    ]

    def text(name, pattern=None, choices=None) -> None:
        if name not in record:
            return
        value = record[name]
        if not isinstance(value, str):
            problems.append(f"'{name}' is not a string")
        elif choices is not None and value not in choices:
            problems.append(f"'{name}' is '{value}', not one of {', '.join(choices)}")
        elif pattern is not None and not pattern.search(value):
            problems.append(f"'{name}' is '{value}', which isn't allowed")
        elif not value:
            problems.append(f"'{name}' is empty")

    text("id", _NAME)
    text("name")
    text("kind", choices=KINDS)
    text("category", choices=CATEGORIES)
    # As the schema's if/then/else has it: a robot has a category, and nothing
    # else does. Without a kind, the schema asks for one, as for a robot; with
    # one it doesn't know, that is the problem to name.
    kind = record.get("kind", "robot")
    if kind not in KINDS:
        pass
    elif kind in ROBOT_KINDS and "category" not in record:
        problems.append(f"no 'category', which a {kind} has")
    elif kind not in ROBOT_KINDS and "category" in record:
        problems.append(f"a 'category', which only a robot has, on a {kind!r}")
    text("family", _NAME)
    text("maker")
    text("licence")
    text("licence_note")
    text("submodule")
    text("format", choices=FORMATS)
    fmt = record.get("format")
    text("entry", _ENTRY[fmt] if fmt in FORMATS else _ANY_ENTRY)
    # Only the category rule treats a missing kind as a robot.
    kind = record.get("kind")
    for name, kinds in _MOUNT_FRAMES.items():
        if name not in record:
            continue
        text(name)
        if fmt == "mjcf":
            problems.append(f"'{name}' is not allowed on an MJCF entry")
        elif kind in KINDS and kind not in kinds:
            problems.append(f"'{name}' is not allowed on a {kind!r}")
    if "tcp_link" in record and "mount_link" not in record:
        problems.append("'tcp_link' requires 'mount_link'")
    if "tags" in record:
        tags = record["tags"]
        if not isinstance(tags, list) or not all(isinstance(t, str) and t for t in tags):
            problems.append("'tags' is not a list of names")
    if "args" in record:
        args = record["args"]
        if not isinstance(args, dict) or not all(
            _NAME_NO_SPACE.search(name) and isinstance(value, str) and _NO_SPACE.search(value)
            for name, value in args.items()
        ):
            problems.append("'args' is not names to values without spaces")
        elif fmt == "mjcf" and args:
            problems.append("'args' must be empty for MJCF")
    if "mesh_base" in record and not (
        record["mesh_base"] is None or isinstance(record["mesh_base"], str)
    ):
        problems.append("'mesh_base' is neither a path nor null")
    elif fmt == "mjcf" and record.get("mesh_base") is not None:
        problems.append("'mesh_base' must be null for MJCF")
    return problems


def _entry(record: dict, root: Path, folder: Path) -> FolderEntry:
    return FolderEntry(
        id=record["id"],
        name=record["name"],
        kind=record["kind"],
        category=record.get("category"),
        family=record["family"],
        maker=record["maker"],
        tags=tuple(record["tags"]),
        licence=record["licence"],
        licence_note=record.get("licence_note", ""),
        flange_link=record.get("flange_link"),
        mount_link=record.get("mount_link"),
        tcp_link=record.get("tcp_link"),
        submodule=record["submodule"],
        entry=record["entry"],
        format=record["format"],
        args=tuple(record["args"].items()),
        mesh_base=record["mesh_base"],
        root=root,
        folder=folder,
    )


def read_index(
    path: Path, folder: Path | None = None
) -> tuple[list[FolderEntry], list[str]]:
    """The valid entries of one ``catalog.json``, and the problems with the rest.

    An index that can't be read, or that has another schema version, gives no
    entries and one problem."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        return [], [f"{path}: {UNREAD} ({error})"]
    except ValueError as error:
        return [], [f"{path}: isn't JSON ({error})"]
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return [], [f"{path}: has no list of entries"]
    unknown = [name for name in data if name not in INDEX_FIELDS]
    if unknown:
        return [], [f"{path}: unknown field '{unknown[0]}'"]
    for name in ("$schema", "generated_from"):
        if name in data and not isinstance(data[name], str):
            return [], [f"{path}: '{name}' is not a string"]
    version = data.get("schema_version")
    # JSON's true is no version, though Python's True == 1.
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        return [], [
            f"{path}: schema version {data.get('schema_version')!r}; "
            f"Kinema reads version {SCHEMA_VERSION}"
        ]
    entries, problems = [], []
    for position, record in enumerate(data["entries"]):
        wrong = entry_problems(record)
        if wrong:
            name = record.get("id") if isinstance(record, dict) else None
            problems.append(f"{path}: entry {name or position}: {'; '.join(wrong)}")
        else:
            entries.append(_entry(record, path.parent, folder or path.parent))
    return entries, problems


def find_indexes(folder: Path, problems: list | None = None) -> list[Path]:
    """The folder's ``catalog.json``: at its top, else one in each directory one
    level down, in name order. What couldn't be looked into goes in ``problems``."""
    problems = [] if problems is None else problems
    top = folder / INDEX
    if _is_file(top, problems):
        return [top]
    try:
        children = sorted(folder.iterdir())
    except OSError as error:
        problems.append(f"{folder}: {UNREAD} ({error})")
        return []
    # One directory that can't be looked into loses only its own index.
    return [child / INDEX for child in children if _is_file(child / INDEX, problems)]


def _is_file(path: Path, problems: list) -> bool:
    try:
        return path.is_file()
    except OSError as error:
        problems.append(f"{path.parent}: {UNREAD} ({error})")
        return False


def _stamp(indexes) -> tuple:
    stamps = []
    for index in indexes:
        try:
            info = index.stat()
        except OSError:
            continue
        stamps.append((str(index), info.st_mtime_ns, info.st_size))
    return tuple(stamps)


_cache: dict[str, tuple[tuple, Folder]] = {}


def load(folder: str | Path) -> Folder:
    """The catalog in ``folder``, read again only when one of its indexes changes.

    Entries keep the first index's where two share an id; the second is named in
    the problems. So is an entry naming a file an earlier one names, with
    another ``mesh_base``: a description's meshes are found from its file's
    place alone (:func:`containing`), so one file has one ``mesh_base``."""
    path = Path(folder).absolute()
    if not str(folder).strip() or not path.is_dir():
        return Folder(path, problems=(f"{path}: not a folder",) if str(folder).strip() else ())
    probed: list[str] = []
    indexes = find_indexes(path, probed)
    # What couldn't be looked into is part of the stamp: a directory without an
    # index that can't be, or can be again, changes no index.
    stamp = (_stamp(indexes), tuple(probed))
    cached = _cache.get(str(path))
    if cached is not None and cached[0] == stamp:
        return cached[1]

    entries, problems, seen, bases = [], list(probed), {}, {}
    # An index that couldn't be read may be so only for the moment, and its time
    # and size don't change when it can be read again.
    unread = False
    for index in indexes:
        found, wrong = read_index(index, path)
        problems += wrong
        unread = unread or any(problem.startswith(f"{index}: {UNREAD}") for problem in wrong)
        for entry in found:
            if entry.id in seen:
                where = "earlier in it" if seen[entry.id] == index else f"in {seen[entry.id]}"
                problems.append(
                    f"{index}: entry {entry.id} is {where} too; the first is used"
                )
                continue
            file = (str(entry.root), _same(entry.entry))
            base = None if entry.mesh_base is None else _same(entry.mesh_base)
            first = bases.setdefault(file, (entry.id, base))
            if first[1] != base:
                problems.append(
                    f"{index}: entry {entry.id} names {first[0]}'s file with another "
                    "mesh_base; the first is used"
                )
                continue
            seen[entry.id] = index
            entries.append(entry)
    if not indexes and not probed:
        problems.append(f"{path}: no {INDEX} here or one level down")
    entries.sort(key=lambda entry: (entry.maker.lower(), entry.name.lower()))
    result = Folder(path, tuple(indexes), tuple(entries), tuple(problems))
    # Read again on the next look; one whose entries are wrong is read once.
    if not unread:
        _cache[str(path)] = (stamp, result)
    return result


def containing(path: str | Path) -> tuple[Path, FolderEntry | None] | None:
    """The catalog a description file is in: the directory of the nearest index
    above it, and the first entry naming the file there, or None for a file it
    doesn't name. None when no index is above it. Entries naming one file, the
    UR arms say, differ in their arguments, not in their ``mesh_base``:
    :func:`load` leaves out one that differs.

    Found from the file's place alone, so the solver's later reload of a rig
    finds what its import found, whatever the preferences say by then. A
    ``catalog.json`` that lists nothing Kinema reads isn't a catalog's, and the
    search goes on above it."""
    path = Path(path).resolve()
    for root in path.parents:
        index = root / INDEX
        if not _is_file(index, []):
            continue
        found = load(root)
        if not found.valid or found.indexes != (index,):
            continue
        name = _same(path.relative_to(root))
        for entry in found.entries:
            if _same(entry.entry) == name:
                return root, entry
        # Spelled differently, through a link say: the same file once resolved.
        target = _same(path)
        for entry in found.entries:
            if _same((root / entry.entry).resolve()) == target:
                return root, entry
        return root, None
    return None


def within(relative: str) -> bool:
    """Whether a path an index names, relative to its directory, stays in it:
    not absolute, and not climbing out with ``..``. Read the same on every
    system, since an index is written on one and read on another."""
    if PureWindowsPath(relative).anchor or PurePosixPath(relative).anchor:
        return False
    return posixpath.normpath(relative.replace("\\", "/")).split("/")[0] != ".."


def inside(root: Path, relative: str) -> bool:
    """Whether a path an index names, relative to ``root``, the index's
    directory, stays in it once its links are followed: a symbolic link or a
    junction leading out of the catalog takes it out, as ``..`` would.

    Links in a loop are left where the loop is, which reads nothing outside it:
    the file there isn't, and the import says so. A path that can't be resolved
    at all, as one with a NUL in it can't be on Linux or macOS, doesn't stay in."""
    try:
        return (root / relative).resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False


def _same(path) -> str:
    """A path as compared: one spelling of its separators and, on Windows, of
    its case."""
    return os.path.normcase(os.path.normpath(path))
