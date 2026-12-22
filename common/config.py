"""JSON config loader that refuses to guess.

All tunable numbers live in one JSON file (default: config/mahjongmate.json).
Values that are not measured yet are written as null in the file.

Rules:
- A missing key or a null (TBD) value stops the program with a clear message.
- There are no defaults in code.
- Unknown keys are an error too, so a typo such as "safe_z " is not ignored.

Keys are nested; access them with dotted paths, e.g. cfg.get("robot.safe_z").
Keys starting with "_" (e.g. "_comment") are notes and are never read.
"""
from __future__ import annotations

import json
import os
from typing import Any, Iterable

DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "mahjongmate.json")


class ConfigError(Exception):
    """Raised for a missing, TBD (null), wrongly typed or unknown config value."""


_MISSING = object()


class Config:
    def __init__(self, data: dict, source: str = "<dict>"):
        if not isinstance(data, dict):
            raise ConfigError("%s: top level must be a JSON object" % source)
        self._data = data
        self.source = source

    # ---- loading -----------------------------------------------------
    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        path = path or DEFAULT_PATH
        if not os.path.exists(path):
            raise ConfigError("config file not found: %s" % path)
        return cls(_load_data(path, ()), path)

    # ---- access ------------------------------------------------------
    def _lookup(self, key: str) -> Any:
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return _MISSING
            node = node[part]
        return node

    def has(self, key: str) -> bool:
        value = self._lookup(key)
        return value is not _MISSING and value is not None

    def get(self, key: str, typ: type | tuple | None = None) -> Any:
        """Return the value at `key`. Stop with ConfigError if missing or TBD."""
        value = self._lookup(key)
        if value is _MISSING:
            raise ConfigError("%s: required key '%s' is missing" % (self.source, key))
        if value is None:
            raise ConfigError(
                "%s: '%s' is TBD (null). Measure it and write "
                "the value." % (self.source, key))
        if typ is not None:
            ok_types = typ if isinstance(typ, tuple) else (typ,)
            # JSON has one number type: allow int where float is asked,
            # but never bool where a number is asked.
            if float in ok_types and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            if isinstance(value, bool) and bool not in ok_types:
                raise ConfigError("%s: '%s' must be %s, got bool"
                                  % (self.source, key, _type_names(ok_types)))
            if not isinstance(value, ok_types):
                raise ConfigError("%s: '%s' must be %s, got %s"
                                  % (self.source, key, _type_names(ok_types),
                                     type(value).__name__))
        return value

    def get_vector(self, key: str, length: int) -> list[float]:
        """A list of `length` numbers (e.g. a pose [x, y, z, rx, ry, rz])."""
        value = self.get(key, list)
        if len(value) != length or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            raise ConfigError("%s: '%s' must be a list of %d numbers, got %r"
                              % (self.source, key, length, value))
        return [float(v) for v in value]

    def section(self, key: str) -> "Config":
        return Config(self.get(key, dict), "%s[%s]" % (self.source, key))

    # ---- whole-file checks ---------------------------------------------
    def require(self, keys: Iterable[str]) -> None:
        """Check many keys at once and report every problem in one message."""
        problems = []
        for key in keys:
            value = self._lookup(key)
            if value is _MISSING:
                problems.append("  missing: %s" % key)
            elif value is None:
                problems.append("  TBD (null): %s" % key)
        if problems:
            raise ConfigError("%s: %d value(s) not set:\n%s"
                              % (self.source, len(problems), "\n".join(problems)))

    def check_known(self, known: Iterable[str]) -> None:
        """Error on any leaf key not in `known` (catches typos)."""
        known = set(known)
        unknown = [k for k in _leaf_keys(self._data) if k not in known]
        if unknown:
            raise ConfigError("%s: unknown key(s): %s"
                              % (self.source, ", ".join(sorted(unknown))))


def _load_data(path: str, seen: tuple) -> dict:
    """The JSON object of `path`. An overlay file (12/15) has only
      {"_base": "<file in the same folder>", "values": {"dotted.key": value, ...}}
    and is the base file with these values changed; every key must already exist in the base
    (a typo stops), so an overlay can never add a value the base does not have."""
    if not os.path.exists(path):
        raise ConfigError("config file not found: %s" % path)
    if os.path.abspath(path) in seen:
        raise ConfigError("%s: _base loop (%s)" % (path, " -> ".join(seen)))
    with open(path, encoding="utf-8") as fp:
        try:
            data = json.load(fp)
        except json.JSONDecodeError as exc:
            raise ConfigError("%s: invalid JSON (%s)" % (path, exc)) from exc
    if not isinstance(data, dict) or "_base" not in data:
        return data
    extra = [k for k in data if not k.startswith("_") and k != "values"]
    values = data.get("values", {})
    if extra or not isinstance(values, dict):
        raise ConfigError("%s: an overlay has only _base and values, got %s" % (path, extra))
    base = _load_data(os.path.join(os.path.dirname(path), data["_base"]),
                      seen + (os.path.abspath(path),))
    for key, value in values.items():
        node, parts = base, key.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or parts[-1] not in node:
            raise ConfigError("%s: overlay key '%s' does not exist in %s"
                              % (path, key, data["_base"]))
        node[parts[-1]] = value
    return base


def _leaf_keys(node: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in node.items():
        if k.startswith("_"):
            continue
        path = prefix + k
        if isinstance(v, dict):
            out.extend(_leaf_keys(v, path + "."))
        else:
            out.append(path)
    return out


def _type_names(types: tuple) -> str:
    return " or ".join(t.__name__ for t in types)
