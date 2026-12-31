"""Fingerprint factories and installed payloads at registration."""

from __future__ import annotations

import base64
import csv
import dis
import enum
import functools
import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
import sysconfig
import types
from collections.abc import Iterator
from configparser import ConfigParser, Error
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path

from .provider_source import code_digest as _code_digest
from .provider_source import is_library as _is_library
from .provider_source import library_class as _library_class
from .provider_source import source_digest as _source_digest


def _regular(root: Path, relative: Path) -> Path:
    """Reject links and special files before opening any payload or manifest."""
    path = root / relative
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected an ordinary installed file")
    return path


def _verified(path: Path, expected: str, size: str) -> str:
    """Compare a regular file with its recorded SHA-256 and byte count."""
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").digest()
    actual = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    if expected != "sha256=" + actual or size != str(path.stat().st_size):
        raise ValueError("Installed payload differs from wheel inventory")
    return actual


class _EntryPoints(ConfigParser):
    """Preserve case so a different launcher cannot match by folding its name."""

    def optionxform(self, optionstr: str) -> str:
        """Compare the exact installed command name."""
        return optionstr


def _check_launchers(root: Path, metadata: Path, rows: dict[str, tuple[str, str]]) -> None:
    """Verify installer wrappers without admitting them as importable provider code."""
    paths = sysconfig.get_paths()
    directory = Path(paths["scripts"])
    # macOS exposes the same virtual environment under /var and /private/var.
    scripts = directory.parent.resolve(strict=True) / directory.name
    if root not in {Path(paths[key]).resolve() for key in ("purelib", "platlib")}:
        raise ValueError("Unexpected installation root")
    entry = metadata / "entry_points.txt"
    expected, size = rows.get(entry.as_posix(), ("", ""))
    source = _regular(root, entry)
    _verified(source, expected, size)
    config = _EntryPoints(interpolation=None, delimiters=("=",))
    try:
        config.read_string(source.read_text(encoding="utf-8"))
    except Error as exc:
        raise ValueError("Invalid console script metadata") from exc
    if config.defaults() or "console_scripts" not in config:
        raise ValueError("Missing console script declarations")
    allowed = {
        Path(os.path.relpath(scripts / key, root)).as_posix(): key
        for key, target in config["console_scripts"].items()
        if re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", key)
        and re.fullmatch(
            r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*",
            target,
            re.ASCII,
        )
    }
    for name, (expected, size) in rows.items():
        if ".." not in Path(name).parts:
            continue
        if name not in allowed:
            raise ValueError("Unexpected path outside wheel")
        _verified(_regular(scripts, Path(allowed[name])), expected, size)


def _measure(folder: Path) -> dict[Path, str]:
    """Verify the recorded payload against disk, including helpers and packaged data."""
    root = folder.parent.resolve(strict=True)
    if not folder.name.endswith(".dist-info"):
        raise ValueError("Expected unpacked wheel metadata")
    # Distribution.files silently omits missing files on Python 3.12.
    record = _regular(root, Path(folder.name) / "RECORD")
    payload: dict[Path, str] = {}
    rows: dict[str, tuple[str, str]] = {}
    with record.open(encoding="utf-8", newline="") as manifest:
        for name, expected, size in csv.reader(manifest, strict=True):
            relative = Path(name)
            if (
                not relative.parts
                or relative.is_absolute()
                or relative.as_posix() != name
                or "\\" in name
                or name in rows
            ):
                raise ValueError("Invalid wheel inventory")
            rows[name] = expected, size
    if any(".." in Path(name).parts for name in rows):
        _check_launchers(root, Path(folder.name), rows)
    for name, (expected, size) in rows.items():
        relative = Path(name)
        if (
            ".." in relative.parts
            or relative.parts[0] == folder.name
            or "__pycache__" in relative.parts
        ):
            continue
        path = _regular(root, relative)
        payload[path] = _verified(path, expected, size)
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


#: A process-specific address in a repr (``<_io.TextIOWrapper ... at 0x10a2...>``).
_ADDRESS = re.compile(r"0x[0-9a-fA-F]{6,}")
#: Values described by their repr, which carries their whole value.
_PLAIN = (type(None), bool, int, float, complex, str, bytes, enum.Enum)


class _Unstable(ValueError):
    """A value that cannot be described the same way in every process."""


def _object_state(value: object, seen: frozenset[int]) -> str:
    """A plain object's class and attributes, or :class:`_Unstable`.

    Only objects whose whole state is in ``__dict__`` qualify: a class with
    ``__slots__`` anywhere in its hierarchy keeps state a description would miss.
    """
    kind = type(value)
    if any("__slots__" in vars(base) for base in kind.__mro__ if base is not object):
        raise _Unstable(f"{kind.__qualname__} keeps its state in __slots__")
    state = getattr(value, "__dict__", None)
    if not isinstance(state, dict):
        raise _Unstable(f"{kind.__qualname__} has no attributes to describe it by")
    # The user's own class in full (its settings and methods, which the object
    # reads through attribute lookup); a library class by name.
    if _is_library(kind):
        described_class = f"{kind.__module__}.{kind.__qualname__}"
    else:
        described_class = _fingerprint(kind, seen)
    return f"object {described_class}" + _stable(dict(state), seen)


def _stable(value: object, seen: frozenset[int] = frozenset()) -> str:
    """``value`` described the same way in every process, or :class:`_Unstable`.

    A closed set of forms: plain values (numbers, strings, enums, ``None``) by
    repr; lists, tuples, sets and dicts element by element; functions,
    partials and bound methods by what they do (:func:`factory_fingerprint`);
    classes and modules by name; and other objects by their class and
    attributes, unless their state is out of reach (``__slots__``). Anything
    else is refused rather than guessed.
    """
    if id(value) in seen:
        return "<recursion>"
    if isinstance(value, types.FunctionType | types.MethodType | functools.partial):
        # _fingerprint guards recursion itself; marking it seen here would
        # make it describe the function as "<recursion>" and lose its body.
        return _fingerprint(value, seen)
    if isinstance(value, type):
        # A class of the user's own is bound by its code (same caveat as
        # above); a library class by name, its version recorded with the run.
        if not _is_library(value):
            return _fingerprint(value, seen)
        return f"class {value.__module__}.{value.__qualname__}"
    seen = seen | {id(value)}
    if isinstance(value, _PLAIN):
        return f"{type(value).__qualname__}:{value!r}"
    if isinstance(value, list | tuple):
        return f"{type(value).__name__}[" + ",".join(_stable(v, seen) for v in value) + "]"
    if isinstance(value, set | frozenset):
        return f"{type(value).__name__}{{" + ",".join(sorted(_stable(v, seen) for v in value)) + "}"
    if isinstance(value, dict):
        items = sorted((_stable(k, seen), _stable(v, seen)) for k, v in value.items())
        return "dict{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, types.ModuleType):
        return f"module {value.__name__}"
    if isinstance(value, types.BuiltinFunctionType):
        return f"builtin {getattr(value, '__module__', None)}.{value.__qualname__}"
    if isinstance(value, types.CodeType):
        return _code_digest(value)
    if _is_library(type(value)):
        return _library_value(value, seen)
    return _object_state(value, seen)


def _array_value(value: object, seen: frozenset[int]) -> str | None:
    """An array's dtype, shape and contents, or ``None`` if ``value`` is not an array.

    Raw bytes only when they are the values: an array holding Python objects
    has pointers for bytes, which differ in every process, so its values are
    described instead (nested lists and tuples, through :func:`_stable`).
    """
    tobytes = getattr(value, "tobytes", None)
    dtype = getattr(value, "dtype", None)
    shape = getattr(value, "shape", None)
    if not callable(tobytes) or dtype is None or shape is None:
        return None
    if getattr(dtype, "hasobject", False):
        tolist = getattr(value, "tolist", None)
        if not callable(tolist):
            raise _Unstable(f"{type(value).__qualname__} holds objects it cannot list")
        return f"{dtype}|{shape}|{_stable(tolist(), seen)}"
    content = tobytes()
    if not isinstance(content, bytes):
        return None
    return f"{dtype}|{shape}|{hashlib.sha256(content).hexdigest()}"


def _pandas_value(value: object, seen: frozenset[int]) -> str | None:
    """A pandas DataFrame, Series or Index by labels, dtypes and values, else ``None``."""
    pandas = sys.modules.get("pandas")
    if pandas is None:
        return None
    if isinstance(value, pandas.DataFrame):
        columns = _stable(list(value.columns), seen)
        dtypes = _stable([str(d) for d in value.dtypes], seen)
        index = _stable(value.index.tolist(), seen)
        rows = _stable(value.to_numpy(dtype=object).tolist(), seen)
        return f"DataFrame|{columns}|{dtypes}|{index}|{rows}"
    if isinstance(value, pandas.Series):
        index = _stable(value.index.tolist(), seen)
        values = _stable(value.tolist(), seen)
        return f"Series|{value.name!r}|{value.dtype}|{index}|{values}"
    if isinstance(value, pandas.Index):
        return f"Index|{value.dtype}|{_stable(value.tolist(), seen)}"
    return None


def _library_value(value: object, seen: frozenset[int]) -> str:
    """A value of a library class: its class (with version) and whatever describes it.

    A pandas DataFrame, Series or Index by its labels, dtypes and values,
    and an array (``numpy.ndarray``) by its dtype, shape and contents: its
    bytes, or, when it holds Python objects (``dtype=object``, a structured
    dtype with object fields), whose bytes are pointers, its values. An
    object whose state is in ``__dict__`` is described by it. Otherwise its repr, when
    the repr carries the value (``re.compile('\\d+')``,
    ``datetime.timezone.utc``) rather than an address; an object with neither
    (a stream such as ``sys.stderr``) is plumbing, named by its class.
    """
    kind = _library_class(type(value))
    table = _pandas_value(value, seen)
    if table is not None:
        return f"{kind}|{table}"
    array = _array_value(value, seen)
    if array is not None:
        return f"{kind}|{array}"
    try:
        return f"{kind}|{_object_state(value, seen)}"
    except _Unstable:
        pass
    described = repr(value)
    if _ADDRESS.search(described):
        return f"{kind}|opaque"
    return f"{kind}|{described}"


def _object_setting(value: object, seen: frozenset[int]) -> str:
    """A module-level object a factory reads, as a setting.

    A config object (of the user's own class, or a library one such as an
    ``argparse.Namespace``) is bound by its attributes. The user's own object
    that cannot be described is refused. A library object whose state cannot
    be read (a logger holding a lock) is named instead: it configures
    plumbing, not the model, and refusing it would refuse every factory that
    logs.
    """
    try:
        return _stable(value, seen)
    except _Unstable:
        if not _is_library(type(value)):
            raise
        kind = type(value)
        return f"opaque {kind.__module__}.{kind.__qualname__}"


#: Marks an attribute a module does not have.
_MISSING = object()


def _is_value(value: object) -> bool:
    """Whether ``value`` is a plain setting: a number, string, enum or container."""
    return isinstance(value, _PLAIN + (tuple, frozenset, list, dict, set))


def _module_reads(module: types.ModuleType, names: set[str], seen: frozenset[int]) -> str:
    """A user module as a factory reads it: its file and the attributes it names.

    ``names`` are every name the factory's code uses (``config.SIZE`` puts
    ``SIZE`` there), so a setting changed at startup, after the file was
    written, is bound by its current value. A library module adds nothing.
    """
    if _is_library(module):
        return f"module {module.__name__}"
    if id(module) in seen:
        return f"module {module.__name__}|<recursion>"
    seen = seen | {id(module)}
    values: dict[str, str] = {}
    for attribute in sorted(names):
        value = vars(module).get(attribute, _MISSING)
        if value is _MISSING:
            continue
        if isinstance(value, types.ModuleType):
            # A submodule it reaches through (package.helper.trees): follow it.
            values[attribute] = _module_reads(value, names, seen)
            continue
        if _is_value(value) or isinstance(
            value, types.FunctionType | functools.partial | type | staticmethod | property
        ):
            values[attribute] = _member(value, seen)
        else:
            values[attribute] = _object_setting(value, seen)
    return f"module {module.__name__}|{_source_digest(module)}|{sorted(values.items())!r}"


def _referenced_settings(factory: types.FunctionType, seen: frozenset[int]) -> str:
    """What ``factory``'s module-level names refer to: settings, helpers and modules.

    Values (settings, config dicts, config objects of the user's own
    classes) are bound by value, the user's functions and classes by their
    own fingerprint (so an imported helper's edits count, with or without a
    source file), and modules by their source file when it is the user's own
    code. Library objects add nothing the recorded library versions do not
    already bind. Mutable values are read as they are when the factory is
    registered: :func:`register` fingerprints it once, so a factory that
    appends to a log as it builds keeps its identity, and a setting changed
    later takes effect (and changes the identity) when registered again.
    """
    names = _code_names(factory.__code__)
    described: dict[str, str] = {}
    for name, imported in _factory_imports(factory):
        described[f"import {name}"] = (
            imported if isinstance(imported, str) else _module_reads(imported, names, seen)
        )
    for name in sorted(names):
        if name not in factory.__globals__:
            continue  # an attribute or a builtin, not a module-level name
        value = factory.__globals__[name]
        if isinstance(value, _PLAIN + (tuple, frozenset, list, dict, set)):
            # A setting (N_TREES = 100, CONFIG = {...}), as it is when the
            # factory is registered (register() fingerprints it once).
            described[name] = _stable(value, seen)
        elif isinstance(value, functools.partial) or (
            isinstance(value, types.FunctionType | type) and not _is_library(value)
        ):
            # A helper of the user's own, with or without a file: bound by
            # what it does, transitively.
            described[name] = _fingerprint(value, seen)
        elif isinstance(value, types.FunctionType | type):
            # A library function or class: its version is recorded with the run.
            described[name] = f"{value.__module__}.{value.__qualname__}"
        elif isinstance(value, types.ModuleType):
            # A module it reads from (``config.SIZE``): for user code, its file
            # and the current value of each attribute the code names.
            described[name] = _module_reads(value, names, seen)
        else:
            described[name] = _object_setting(value, seen)
    return repr(sorted(described.items()))


def _member(member: object, seen: frozenset[int]) -> str:
    """One member of a user class: a method by fingerprint, anything else by value."""
    if isinstance(member, staticmethod | classmethod):
        member = member.__func__
    if isinstance(member, property):
        return "property:" + ",".join(
            _fingerprint(f, seen) if f is not None else "-"
            for f in (member.fget, member.fset, member.fdel)
        )
    if isinstance(member, types.FunctionType):
        return _fingerprint(member, seen)
    return _stable(member, seen)


def _fingerprint(factory: object, seen: frozenset[int]) -> str:
    """The digest :func:`factory_fingerprint` returns (``seen`` guards recursion)."""
    if id(factory) in seen:
        return "<recursion>"
    seen = seen | {id(factory)}
    if isinstance(factory, functools.partial):
        parts = [
            "partial",
            _stable(factory.func, seen),
            _stable(factory.args, seen),
            _stable(dict(factory.keywords), seen),
        ]
    elif isinstance(factory, types.MethodType):
        bound = factory.__self__
        owner = bound if isinstance(bound, type) else type(bound)
        parts = [
            "method",
            _stable(factory.__func__, seen),
            _stable(bound, seen),
            # The class it is bound through: its settings and other methods,
            # which the method may read through self (the user's own class).
            _fingerprint(owner, seen) if not _is_library(owner) else owner.__qualname__,
        ]
    elif isinstance(factory, types.FunctionType):
        cells = [c.cell_contents for c in factory.__closure__ or ()]
        names = _code_names(factory.__code__)
        parts = [
            "function",
            _code_digest(factory.__code__),
            _stable(factory.__defaults__, seen),
            _stable(factory.__kwdefaults__, seen),
            # A captured module (a config module) by what the code reads from it.
            repr(
                [
                    _module_reads(cell, names, seen)
                    if isinstance(cell, types.ModuleType)
                    else _stable(cell, seen)
                    for cell in cells
                ]
            ),
            _referenced_settings(factory, seen),
            _source_digest(factory),
        ]
    elif isinstance(factory, type):
        # A class used as the factory: its name and file, and each class in its
        # MRO, decided class by class. The user's own class is bound by every
        # member: each method's full fingerprint (code, defaults, closure, what
        # it reads) and each class attribute's value. A library class (the
        # factory itself, or a base of a user class: CatBoostClassifier, dict,
        # a slotted class) is bound by its name and its installed
        # distribution's version, its members never walked: C descriptors or
        # slots have no stable description, and an upgrade changes the version.
        methods: list[tuple[str, str]] = []
        for klass in factory.__mro__:
            if klass is object:
                continue
            if _is_library(klass):
                methods.append((klass.__qualname__, _library_class(klass)))
                continue
            methods.extend(
                (f"{klass.__qualname__}.{name}", _member(member, seen))
                for name, member in vars(klass).items()
                if not _is_dunder_data(name)
            )
        methods.sort()
        parts = [
            "class",
            f"{factory.__module__}.{factory.__qualname__}",
            repr(methods),
            _source_digest(factory),
        ]
    elif isinstance(factory, types.BuiltinFunctionType):
        parts = ["builtin", _stable(factory, seen)]
    else:
        # A factory object: its class, what its __call__ does, and its state.
        kind = type(factory)
        # The nearest __call__ in the class hierarchy (read off the class, not called).
        call = next((vars(b)["__call__"] for b in kind.__mro__ if "__call__" in vars(b)), None)
        parts = [
            "callable",
            # The user's own class in full (members, settings, what its methods
            # read); a library class by its __call__ code.
            _fingerprint(kind, seen)
            if not _is_library(kind)
            else (_code_digest(call.__code__) if isinstance(call, types.FunctionType) else ""),
            _object_state(factory, seen),
        ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def factory_fingerprint(factory: object) -> str:
    """A digest of what a registered factory does, the same in every process on one Python.

    A factory must be one of a closed set of forms, each described by
    everything that decides what it builds and never by an address or a
    source path:

    - a function: its bytecode, names and constants (nested functions
      included), default arguments, the values its closure captured, the
      plain module-level settings it reads, and its source file;
    - a ``functools.partial``: its function, arguments and keywords;
    - a bound method: its function and the object it is bound to;
    - a class: its name, the code of its methods and its source file;
    - a builtin: its qualified name;
    - a callable object: its class's ``__call__``, its attributes and the
      class's source file.

    A source file is bound whole (any edit to it retrains), unless it is
    library code, which the run's library versions bind instead.

    Captured values follow the same rules (:func:`_stable`). An unchanged
    factory gives the same digest in every process, and one with other code
    or other settings a different digest.

    Raises:
        ValueError: The factory is, or captures, something that cannot be
            described this way (an object keeping state in ``__slots__``, or
            one with no attributes), so it has no stable identity.
    """
    try:
        return _fingerprint(factory, frozenset())
    except _Unstable as error:
        raise ValueError(f"the factory has no stable identity: {error}") from error
