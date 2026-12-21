"""Read one inert workflow and seal its typed values without provider imports."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Literal

import yaml
from ml_contracts import load_contract
from ml_contracts.workflow import ETS, Clusters, FitModel, Forest, Logistic, Ridge, WorkflowSpec
from ml_framework import algorithm_catalog
from yaml import events

MAX_BYTES = 256 * 1024
_MAX_NODES = 10000
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_AMBIGUOUS = re.compile(
    r"(?i)(?:yes|no|on|off|y|n|null|true|false|~|[-+]?(?:\.?(?:inf|nan)|0[xbo][0-9a-f_]+"
    r"|[0-9_]+(?::[0-9_.]+)+|(?:[0-9_]+(?:\.[0-9_]*)?|\.[0-9_]+)(?:e[+-]?\d+)?)"
    r"|\d{4}-\d\d?-\d\d?(?:[t ].*)?)"
)
_PRIVATE = re.compile(
    r"(?i)\$|[{}]|\x00|(?:password|passwd|secret|token|api[-_ ]?key)\s*[:=]"
    r"|bearer\s+\S+|(?:sk-|gh[pousr]_|AKIA)[\w-]{12,}|-----BEGIN|://[^ /]+@"
)
type Source = Literal["yaml", "json", "python"]
type Scalar = int | float | str | bool | None


@dataclass(frozen=True)
class Leaf:
    """Location and normalized scalar for a private, authorized design review."""

    path: str
    origin: str
    line: int | None
    column: int | None
    value: Scalar
    conversion: str


@dataclass(frozen=True)
class RunSpec:
    """Immutable resolution. Reopen from sealed bytes on every outward read."""

    canonical: bytes
    config_id: str
    source_digest: str
    algorithm: str | None
    parameters: tuple[tuple[str, Scalar], ...]
    readiness: Literal["ready", "missing", "version_mismatch", "requires_evidence"]
    provenance: tuple[Leaf, ...]

    def document(self) -> dict[str, Any]:
        """Return an independent, editable JSON tree."""
        data: dict[str, Any] = json.loads(self.canonical)
        return data

    def spec(self) -> WorkflowSpec:
        """Recover a freshly validated, typed design."""
        return WorkflowSpec.model_validate_json(self.canonical)


def _text(value: str) -> None:
    """Reject oversized or potentially active content even inside quoted text."""
    if len(value) > 512 or _PRIVATE.search(value):
        raise ValueError("use short literal values without credentials or interpolation")


def _scalar(event: events.ScalarEvent, path: str = "") -> Scalar:
    """Only JSON scalars are implicit. All ambiguous strings must be quoted."""
    token = event.value
    _text(token)
    if event.style is not None:
        # JSON writers can encode a non-BMP scalar as two UTF-16 escapes.
        return token.encode("utf-16-le", "surrogatepass").decode("utf-16-le")
    if token in ("true", "false", "null") or _NUMBER.fullmatch(token):
        value: Scalar = json.loads(token)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite number")
        return value
    if path == "execution.schedule.local_time" and re.fullmatch(
        r"(?:[01]\d|2[0-3]):[0-5]\d", token
    ):
        return token
    if not token or _AMBIGUOUS.fullmatch(token):
        raise ValueError("quote ambiguous text")
    return token


type Locations = dict[str, tuple[int | None, int | None, Scalar]]


def _decode(raw: bytes, locations: Locations) -> dict[str, Any]:
    """Count events and depth before constructing the bounded plain-data tree."""
    if len(raw) > MAX_BYTES:
        raise ValueError("workflow too large")
    tokens: list[events.Event] = []
    depth = 0
    nodes = 0
    documents = 0
    for token in yaml.parse(raw.decode("utf8"), Loader=yaml.SafeLoader):
        if isinstance(token, events.DocumentStartEvent):
            documents += 1
            if documents != 1 or token.tags or token.version:
                raise ValueError("use a single document without directives")
        if isinstance(token, events.NodeEvent):
            nodes += 1
            if nodes > _MAX_NODES or token.anchor or isinstance(token, events.AliasEvent):
                raise ValueError("oversized document or alias")
        if isinstance(token, (events.ScalarEvent, events.CollectionStartEvent)):
            if token.tag is not None:
                raise ValueError("tagged value")
            if isinstance(token, events.CollectionStartEvent):
                depth += 1
                if depth > 32:
                    raise ValueError("excessive nesting")
            else:
                _text(token.value)
            tokens.append(token)
        elif isinstance(token, events.CollectionEndEvent):
            depth -= 1
            tokens.append(token)
    position = 0

    def read(path: str) -> object:
        """Consume exactly one value, rejecting duplicate keys before assignment."""
        nonlocal position
        event = tokens[position]
        position += 1
        if isinstance(event, events.ScalarEvent):
            value = _scalar(event, path)
            mark = event.start_mark
            if mark is None:
                raise ValueError("missing source mark")
            locations[path] = (mark.line + 1, mark.column + 1, value)
            return value
        if isinstance(event, events.SequenceStartEvent):
            rows: list[object] = []
            while not isinstance(tokens[position], events.SequenceEndEvent):
                rows.append(read(f"{path}.{len(rows)}"))
            position += 1
            return rows
        if not isinstance(event, events.MappingStartEvent):
            raise ValueError("invalid mapping")
        mapping: dict[str, object] = {}
        while not isinstance(tokens[position], events.MappingEndEvent):
            node = tokens[position]
            position += 1
            if not isinstance(node, events.ScalarEvent):
                raise ValueError("simple keys required")
            key = _scalar(node)
            if not isinstance(key, str) or key in mapping or key == "<<":
                raise ValueError("use distinct text keys")
            mapping[key] = read(f"{path}.{key}" if path else key)
        position += 1
        return mapping

    if not tokens:
        raise ValueError("empty document")
    data = read("")
    if not isinstance(data, dict) or position != len(tokens):
        raise ValueError("expected one mapping")
    return data


def _native(value: object, depth: int = 0, budget: int = _MAX_NODES) -> int:
    """Disallow implicit conversion of numeric keys, tuples and arbitrary objects."""
    if depth > 32 or budget <= 0:
        raise ValueError("excessive nesting")
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("non-string key")
            budget = _native(item, depth + 1, budget - 1)
    elif type(value) is list:
        for item in value:
            budget = _native(item, depth + 1, budget - 1)
    elif type(value) is str:
        _text(value)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise ValueError("non-JSON value")
    return budget - 1


def _provenance(document: object, source: Source, locations: Locations) -> tuple[Leaf, ...]:
    """Walk normalized and source values together, retaining typed default origins."""
    result: list[Leaf] = []

    def walk(value: Any, path: str) -> None:
        """Name nested array elements by ordinal, preserving order."""
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else key)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                walk(item, f"{path}.{i}")
        elif path in locations:
            line, col, original = locations[path]
            if source == "python":
                line = col = None
            conversion = (
                "identity" if type(value) is type(original) and value == original else "normalized"
            )
            result.append(Leaf(path, source, line, col, value, conversion))
        else:
            result.append(Leaf(path, "workflow/1", None, None, value, "default"))

    walk(document, "")
    return tuple(result)


def _seal(data: dict[str, Any], raw: bytes, source: Source, locations: Locations) -> RunSpec:
    """Bind the typed draft and reviewed catalog defaults to independent identities."""
    spec = load_contract("workflow", json.dumps(data, allow_nan=False))
    if not isinstance(spec, WorkflowSpec):
        raise ValueError("unexpected contract")
    # Match optional profile fields by value. Authorship stays in provenance.
    document = spec.model_dump(mode="json", exclude_defaults=True)
    document["execution"].update(threads=1, concurrency=1)
    document["output"]["include_row_scores"] = False
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    model = spec.model
    algorithm = None
    parameters: dict[str, Scalar] = {}
    readiness: Literal["ready", "missing", "version_mismatch", "requires_evidence"] = (
        "requires_evidence"
    )
    leaves = _provenance(document, source, locations)
    if isinstance(model, FitModel):
        entry, task = algorithm_catalog.resolve(model.algorithm, model.task)
        expected = {
            Logistic: "logistic-regression",
            Forest: "random-forest",
            Ridge: "ridge",
            Clusters: "kmeans",
            ETS: "autoets",
        }
        if entry.id != expected[type(model.parameters)] or entry.library.lower() != model.library:
            raise ValueError("parameter or library mismatch")
        algorithm = entry.id
        if not isinstance(model.parameters, ETS):
            parameters.update(algorithm_catalog.defaults(algorithm, task))
        supplied = model.parameters.model_dump(mode="json")
        leaves += tuple(
            Leaf(f"model.parameters.{k}", "catalog", None, None, v, "default")
            for k, v in sorted(parameters.items())
            if k not in supplied
        )
        parameters.update(supplied)
        try:
            readiness = (
                "ready" if version(model.library) == model.implementation else "version_mismatch"
            )
        except PackageNotFoundError:
            readiness = "missing"
    return RunSpec(
        canonical,
        spec.digest(),
        sha256(raw).hexdigest(),
        algorithm,
        tuple(sorted(parameters.items())),
        readiness,
        leaves,
    )


def resolve(
    payload: bytes | dict[str, object], *, kind: Literal["yaml", "json"] | None = None
) -> RunSpec:
    """Parse exactly one source. Never echo decoder exceptions or user-supplied tokens."""
    try:
        locations: Locations = {}
        source: Source
        if isinstance(payload, dict):
            if kind is not None:
                raise ValueError("choose one input")
            _native(payload)
            raw = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
            source = "python"
        else:
            if kind not in (None, "yaml", "json") or not isinstance(payload, bytes):
                raise ValueError("unsupported syntax")
            raw = payload
            source = kind or "yaml"
        data = _decode(raw, locations)
        if source == "json" and json.loads(raw) != data:
            raise ValueError("ambiguous JSON")
        return _seal(data, raw, source, locations)
    except (ValueError, TypeError, OverflowError, RecursionError, IndexError, yaml.YAMLError):
        pass
    raise ValueError("invalid workflow, check syntax, settings and model compatibility")
