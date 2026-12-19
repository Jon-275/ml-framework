"""Describe installed and local provider code without loading saved artifacts."""

import functools
import hashlib
import importlib.metadata
import inspect
import sys
import types
from collections.abc import Mapping
from pathlib import Path


def _constant(value: object) -> str:
    """A compiled constant, described the same way under every hash seed.

    ``x in {"a", "b"}`` compiles to a ``frozenset`` constant whose repr order
    depends on the seed, so sets are sorted; tuples and nested code recurse.
    """
    if isinstance(value, types.CodeType):
        return code_digest(value)
    if isinstance(value, frozenset | set):
        return "frozenset{" + ",".join(sorted(_constant(v) for v in value)) + "}"
    if isinstance(value, tuple):
        return "(" + ",".join(_constant(v) for v in value) + ")"
    return repr(value)


def code_digest(code: types.CodeType) -> str:
    """A digest of ``code``'s bytecode, names and constants, nested code included."""
    digest = hashlib.sha256()
    digest.update(code.co_code)
    digest.update(repr((code.co_names, code.co_varnames, code.co_freevars)).encode())
    for constant in code.co_consts:
        digest.update(_constant(constant).encode())
    return digest.hexdigest()


def _library_roots() -> tuple[Path, ...]:
    """Where installed libraries and the standard library live.

    Their code is bound by the library versions a run records, so a factory
    defined there is not hashed by file.
    """
    import site
    import sysconfig

    paths = {*site.getsitepackages(), site.getusersitepackages()}
    paths |= {sysconfig.get_paths()[key] for key in ("stdlib", "platstdlib", "purelib")}
    return tuple(Path(path).resolve() for path in paths if path)


def _source_file(obj: object) -> Path | None:
    """The source file ``obj`` was defined in, when one exists on disk."""
    code = getattr(obj, "__code__", None)
    filename = code.co_filename if isinstance(code, types.CodeType) else None
    if filename is None and isinstance(obj, types.ModuleType):
        filename = getattr(obj, "__file__", None)
    if filename is None and isinstance(obj, type):
        filename = next(
            (
                member.__code__.co_filename
                for member in vars(obj).values()
                if isinstance(member, types.FunctionType)
            ),
            None,
        )
        if filename is None:
            try:
                filename = inspect.getsourcefile(obj)
            except TypeError:  # a builtin class has no source file
                filename = None
    if not filename or not Path(filename).is_file():
        return None
    return Path(filename).resolve()


def is_library(obj: object) -> bool:
    """Whether ``obj`` is library code (installed packages, the standard library).

    Builtins count as library code. The user's code, with a file or without
    one (defined in a notebook or compiled from a string), does not.
    """
    if isinstance(obj, types.BuiltinFunctionType):
        return True
    if isinstance(obj, type) and obj.__module__ == "builtins":
        return True
    path = _source_file(obj)
    if path is None:
        # No Python source: a built-in module, or a class of a C extension
        # (``_io.TextIOWrapper``, ``numpy.ndarray``). Classify it by the module
        # that defines it, which is library code when it is built in or its
        # file (a ``.so`` too) lies in the standard library or site-packages.
        module_name = obj.__name__ if isinstance(obj, types.ModuleType) else None
        if module_name is None and isinstance(obj, type):
            module_name = obj.__module__
        if module_name is None:
            return False
        return _is_library_module(module_name)
    return any(path.is_relative_to(r) for r in _library_roots())


def _is_library_module(name: str) -> bool:
    """Whether module ``name`` is built in, or its file lies among the library roots."""
    top = name.partition(".")[0]
    if name in sys.builtin_module_names or top in sys.builtin_module_names:
        return True
    module = sys.modules.get(name) or sys.modules.get(top)
    filename = getattr(module, "__file__", None) if module is not None else None
    if filename is None:
        spec = getattr(module, "__spec__", None)
        filename = getattr(spec, "origin", None)
    if not filename or not Path(filename).exists():
        return False
    path = Path(filename).resolve()
    return any(path.is_relative_to(r) for r in _library_roots())


def source_digest(obj: object) -> str:
    """A digest of the source file ``obj`` is defined in, if it is the user's own code.

    The whole file is bound, so a module setting, a helper or a class next
    to the factory changes the digest when edited. Library code (site
    packages, the standard library) and code with no file give ``""``.
    """
    path = _source_file(obj)
    if path is None or is_library(obj):
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@functools.cache
def _distributions_of() -> Mapping[str, list[str]]:
    """Top-level module -> the installed distributions that provide it (read once)."""
    return importlib.metadata.packages_distributions()


def library_class(cls: type) -> str:
    """A library class by its module, name and the version of the distribution behind it.

    Any installed package counts, not only the catalog's libraries (a custom
    estimator installed from a wheel, say), so upgrading it changes a run's
    identity. The standard library and builtins are named without a version.
    """
    top = cls.__module__.partition(".")[0]
    versions = []
    for distribution in sorted(_distributions_of().get(top, [])):
        try:
            versions.append(f"{distribution}=={importlib.metadata.version(distribution)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    # Its own plain Python methods by code too (descriptors, slots and C
    # methods are skipped): a plug-in installed into site-packages without a
    # version bump still changes the identity when its code changes.
    methods = sorted(
        f"{name}:{code_digest(member.__code__)}"
        for name, member in vars(cls).items()
        if isinstance(member, types.FunctionType)
    )
    return f"library {cls.__module__}.{cls.__qualname__}|{','.join(versions)}|{','.join(methods)}"
