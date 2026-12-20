"""Inspect factory imports, class settings and installed payloads at registration."""

from __future__ import annotations

import base64
import csv
import dis
import hashlib
import importlib.util
import json
import stat
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path

from .provider_source import is_library as _is_library


def _regular(root: Path, relative: Path) -> Path:
    """Reject links and special files before opening any payload or manifest."""
    path = root / relative
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected an ordinary installed file")
    return path


def _measure(folder: Path) -> dict[Path, str]:
    """Verify the recorded payload against disk, including helpers and packaged data."""
    root = folder.parent.resolve(strict=True)
    if not folder.name.endswith(".dist-info"):
        raise ValueError("Expected unpacked wheel metadata")
    # Distribution.files silently omits missing files on Python 3.12.
    record = _regular(root, Path(folder.name) / "RECORD")
    payload: dict[Path, str] = {}
    seen: set[str] = set()
    with record.open(encoding="utf-8", newline="") as manifest:
        for name, expected, size in csv.reader(manifest, strict=True):
            relative = Path(name)
            if (
                not relative.parts
                or relative.is_absolute()
                or relative.as_posix() != name
                or ".." in relative.parts
                or "\\" in name
                or name in seen
            ):
                raise ValueError("Invalid wheel inventory")
            seen.add(name)
            if relative.parts[0] == folder.name or "__pycache__" in relative.parts:
                continue
            path = _regular(root, relative)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").digest()
            actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
            if expected != "sha256=" + actual or size != str(path.stat().st_size):
                raise ValueError("Installed payload differs from wheel inventory")
            payload[path] = actual
    return payload


@dataclass(frozen=True)
class ProviderIdentity:
    """The declaring installation and target module for one staged class."""

    folder: Path
    module: str

    def measure(self) -> dict[Path, str]:
        """Check the import path without executing a shadowed module or package."""
        payload = _measure(self.folder)
        search = None
        name = ""
        for component in self.module.split("."):
            name = f"{name}.{component}" if name else component
            loaded = sys.modules.get(name)
            spec = loaded.__spec__ if loaded else PathFinder.find_spec(name, search)
            if spec is None or not spec.origin or Path(spec.origin).resolve() not in payload:
                raise ValueError("Target outside installed payload")
            if loaded and _origin(name) not in payload:
                raise ValueError("Loaded target outside installed payload")
            search = spec.submodule_search_locations
        return payload

    def bind(self, payload: dict[Path, str], cls: type, fingerprint: str) -> str:
        """Include the defining class, re-export and root-independent file identities."""
        root = self.folder.parent.resolve(strict=True)
        origins = [_origin(name) for name in (self.module, cls.__module__)]
        if any(path not in payload for path in origins):
            raise ValueError("Class outside installed payload")
        files = sorted(
            (path.relative_to(root).as_posix(), value) for path, value in payload.items()
        )
        data = [
            "provider-v1",
            fingerprint,
            [p.relative_to(root).as_posix() for p in origins],
            files,
        ]
        return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def _origin(name: str) -> Path:
    """Locate the module actually imported in this process."""
    path = sys.modules[name].__file__
    if not path:
        raise ValueError("Missing installed module")
    return Path(path).resolve(strict=True)


def _code_names(code: types.CodeType) -> set[str]:
    """Every global and attribute name ``code`` and its nested code use."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _code_names(constant)
    return names


def _imported_modules(code: types.CodeType) -> set[tuple[str, int, tuple[str, ...]]]:
    """The imports ``code`` (and its nested code) makes, as ``(name, level, fromlist)``.

    ``level`` is the number of leading dots of a relative import
    (``from . import helper`` is ``("", 1, ("helper",))``). The compiler
    loads the level and then the ``fromlist`` as constants just before
    ``IMPORT_NAME``.
    """
    found: set[tuple[str, int, tuple[str, ...]]] = set()
    instructions = list(dis.get_instructions(code))
    for index, instruction in enumerate(instructions):
        if instruction.opname != "IMPORT_NAME" or not isinstance(instruction.argval, str):
            continue
        level = instructions[index - 2].argval if index >= 2 else 0
        fromlist = instructions[index - 1].argval if index >= 1 else None
        names: tuple[str, ...] = ()
        if isinstance(fromlist, tuple):
            names = tuple(n for n in fromlist if isinstance(n, str))
        found.add((instruction.argval, level if isinstance(level, int) else 0, names))
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            found |= _imported_modules(constant)
    return found


def _unloadable_module(name: str) -> str:
    """A module that fails to import, by its source file (found without running it)."""
    try:
        spec = importlib.util.find_spec(name)
    except Exception:  # noqa: BLE001 - a parent package may fail to import too
        return f"module {name}|not loadable"
    origin = spec.origin if spec is not None else None
    if not origin or not Path(origin).is_file():
        return f"module {name}|not found"
    return f"module {name}|{hashlib.sha256(Path(origin).read_bytes()).hexdigest()}"


def _is_submodule(name: str) -> bool:
    """Whether ``name`` is an importable submodule (found without importing it)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _absolute_name(name: str, level: int, factory: types.FunctionType) -> str:
    """The absolute module name of an import made inside ``factory``.

    Raises:
        ImportError: A relative import outside any package.
    """
    if level == 0:
        return name
    package = factory.__globals__.get("__package__") or ""
    if not package:
        module_name = str(factory.__globals__.get("__name__", ""))
        package = module_name.rpartition(".")[0]
    if not package:
        raise ImportError(f"relative import of {name!r} outside a package")
    return importlib.util.resolve_name("." * level + name, package)


def _factory_imports(factory: types.FunctionType) -> Iterator[tuple[str, types.ModuleType | str]]:
    """Yield each import with the resolved module or the reason it was unavailable."""
    # Modules imported inside the function (``from helpers import trees``)
    # are local names, not globals: find each by the import's module name,
    # loaded or not (a helper imported only when the factory runs).
    # A module imported inside the function is imported here, so it is always
    # described loaded and in full (the names it provides, followed into their
    # own files, re-exports included), the same before and after the factory
    # first runs and whatever the process imported before.
    for relative, level, fromlist in sorted(_imported_modules(factory.__code__)):
        name = "." * level + relative
        try:
            absolute = _absolute_name(relative, level, factory)
        except ImportError:
            yield name, f"module {name}|outside a package"
            continue
        try:
            imported = importlib.import_module(absolute)
            # ``from package import helper`` imports the submodule too, as the
            # import would (a library package's are left to its version).
            for attribute in fromlist if not _is_library(imported) else ():
                submodule = f"{absolute}.{attribute}"
                if attribute not in vars(imported) and _is_submodule(submodule):
                    importlib.import_module(submodule)
        except Exception:  # noqa: BLE001 - an optional import may fail any way it likes
            # A guarded optional import (a GPU library) can fail to load here,
            # on a branch the factory never takes: bind it by its file instead.
            yield name, _unloadable_module(absolute)
            continue
        yield name, imported


#: Class attributes Python sets itself, which say nothing about what a class builds.
_CLASS_BOOKKEEPING = frozenset(
    {
        "__module__",
        "__qualname__",
        "__doc__",
        "__dict__",
        "__weakref__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotations__",
        "__type_params__",
        # Generic bases (class F(dict[str, Any])), recorded by the typing machinery.
        "__orig_bases__",
        "__parameters__",
        # abc.ABCMeta's own state, recomputed from the class's methods.
        "_abc_impl",
        "__abstractmethods__",
        # dataclasses' metadata, derived from the fields (whose defaults are
        # class attributes, bound by value) and the generated methods.
        "__dataclass_params__",
        "__dataclass_fields__",
        "__match_args__",
    }
)


def _is_dunder_data(name: str) -> bool:
    """Whether ``name`` is a class attribute Python manages (not a setting)."""
    return name in _CLASS_BOOKKEEPING
