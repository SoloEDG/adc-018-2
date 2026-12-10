"""Hierarchical measure import.

A stream of newline-terminated JSON records declares named fragments:

* ``{"type":"leaf","name":...,"leaves":[{"id":...,"point":[...]}]}``
  names a leaf fragment.  Leaf identities are global: only records carrying the
  exact same identity merge; identical coordinates with different identities
  stay distinct.
* ``{"type":"group","name":...,"items":[{"ref":...,"share":...}]}``
  names a group.  Every share is a non-negative finite number and describes the
  *relative* split inside the group; the absolute mass of a group is whatever
  mass its parent hands to the reference pointing at it.  Empty groups and zero
  shares are legal and simply carry no mass.
* ``{"type":"problem","id":...,"x_ref":...,"x_mass":...,"y_ref":...,"y_mass":...,
  "epsilon":...}``
  names the two roots of one complete transport problem together with their
  external total weights.

References may point at declarations that arrive later.  Nothing is published
until the stream ends, at which point every problem is resolved: unresolved
names, reference cycles, duplicate declaration names, and identity/point
conflicts are reported instead of partial data.  Each reference produces an
independent mass contribution; contributions merge only by leaf identity.
"""
import json
import math

from masslab import LineFramer, _object, validate

LEAF = "leaf"
GROUP = "group"
PROBLEM = "problem"


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _compile_leaf(record):
    if set(record) != {"type", "name", "leaves"}:
        raise ValueError("leaf fields must be type,name,leaves")
    name = record["name"]
    if not isinstance(name, str) or not name:
        raise ValueError("declaration name must be a nonempty string")
    leaves = record["leaves"]
    if not isinstance(leaves, list) or not leaves:
        raise ValueError("leaf fragment %r must contain at least one leaf" % name)
    entries = []
    seen = set()
    width = None
    for leaf in leaves:
        if not isinstance(leaf, dict) or set(leaf) != {"id", "point"}:
            raise ValueError("leaf entry in %r must have id and point" % name)
        identity = leaf["id"]
        point = leaf["point"]
        if not isinstance(identity, str) or not identity:
            raise ValueError("leaf id in %r must be a nonempty string" % name)
        if identity in seen:
            raise ValueError("duplicate leaf identity %r in fragment %r" % (identity, name))
        if not isinstance(point, list) or not point:
            raise ValueError("leaf point in %r must be a nonempty list" % name)
        if any(not _is_number(v) for v in point):
            raise ValueError("leaf point in %r must contain finite numbers" % name)
        if width is None:
            width = len(point)
        elif len(point) != width:
            raise ValueError("leaf points in %r have mixed dimensions" % name)
        seen.add(identity)
        entries.append((identity, list(point)))
    return ("leaf", entries)


def _compile_group(record):
    if set(record) != {"type", "name", "items"}:
        raise ValueError("group fields must be type,name,items")
    name = record["name"]
    if not isinstance(name, str) or not name:
        raise ValueError("declaration name must be a nonempty string")
    items = record["items"]
    if not isinstance(items, list):
        raise ValueError("group %r items must be a list" % name)
    compiled = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"ref", "share"}:
            raise ValueError("group item in %r must have ref and share" % name)
        ref = item["ref"]
        share = item["share"]
        if not isinstance(ref, str) or not ref:
            raise ValueError("group reference in %r must be a nonempty string" % name)
        if not _is_number(share) or share < 0:
            raise ValueError("group share in %r must be a non-negative finite number" % name)
        compiled.append((ref, float(share)))
    total = math.fsum(share for _, share in compiled)
    return ("group", compiled, total)


class HierarchyRegistry:
    """Holds named declarations and memoizes their compiled subtrees."""

    def __init__(self):
        self.declarations = {}
        self.templates = {}

    def add(self, record):
        if not isinstance(record, dict) or "type" not in record:
            raise ValueError("hierarchy record must be an object with a type")
        kind = record["type"]
        if kind not in (LEAF, GROUP):
            raise ValueError("declaration type must be leaf or group")
        name = record.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("declaration name must be a nonempty string")
        if name in self.declarations:
            raise ValueError("duplicate declaration name %r" % name)
        # Only structural validation happens here; groups are compiled lazily so
        # forward references and cycle detection work uniformly.
        if kind == LEAF:
            self.templates[name] = _compile_leaf(record)
        else:
            _compile_group(record)
        self.declarations[name] = record

    def compile(self, name):
        """Resolve a declaration, compiling referenced subtrees once.

        Templates are memoized as tuples; the string sentinel ``"visiting"``
        marks a frame on the current DFS path so reference cycles fail instead
        of looping.
        """
        template = self.templates.get(name)
        if template == "visiting":
            raise ValueError("reference cycle through %r" % name)
        if isinstance(template, tuple):
            return template
        if name not in self.declarations:
            raise ValueError("undefined reference %r" % name)
        record = self.declarations[name]
        if record["type"] == LEAF:
            template = _compile_leaf(record)
            self.templates[name] = template
            return template
        template = _compile_group(record)
        self.templates[name] = "visiting"
        try:
            for ref, _share in template[1]:
                self.compile(ref)
        except ValueError:
            self.templates.pop(name, None)
            raise
        self.templates[name] = template
        return template

    def expand(self, root, mass):
        """Expand ``root`` with external total ``mass`` into identity contributions.

        Returns an insertion-ordered dict ``identity -> [point, mass]``.  Every
        reference is walked independently; the same identity reached through
        different references accumulates mass, while different identities keep
        separate entries even when their coordinates coincide.
        """
        if not _is_number(mass) or mass <= 0:
            raise ValueError("external mass must be a positive finite number")
        root_template = self.compile(root)
        contributions = {}

        def give(identity, point, amount):
            if amount <= 0:
                return
            existing = contributions.get(identity)
            if existing is None:
                contributions[identity] = [list(point), amount]
            elif existing[0] != point:
                raise ValueError("leaf identity %r is declared with conflicting points" % identity)
            else:
                existing[1] += amount

        # Stack frames: ("leaf", name, mass) or ("group", name, mass, next_index).
        root_template = self.compile(root)
        stack = [("group", root, float(mass), 0)] if root_template[0] == "group" \
            else [("leaf", root, float(mass))]
        while stack:
            frame = stack.pop()
            if frame[0] == "leaf":
                _, name, amount = frame
                entries = self.templates[name][1]
                share = amount / len(entries)
                for identity, point in entries:
                    give(identity, point, share)
                continue
            _, name, amount, index = frame
            _kind, items, total = self.templates[name]
            if index >= len(items) or total == 0.0:
                continue
            ref, share = items[index]
            stack.append(("group", name, amount, index + 1))
            if share > 0.0:
                child_amount = amount * share / total
                child = self.templates[ref]
                stack.append(("group", ref, child_amount, 0) if child[0] == "group"
                             else ("leaf", ref, child_amount))
        return contributions

    def build_problem(self, record):
        if not isinstance(record, dict) or record.get("type") != PROBLEM:
            raise ValueError("problem record type must be problem")
        required = {"type", "id", "x_ref", "x_mass", "y_ref", "y_mass", "epsilon"}
        if set(record) != required:
            raise ValueError("problem fields must be id,x_ref,x_mass,y_ref,y_mass,epsilon")
        identifier = record["id"]
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("problem id must be a nonempty string")
        for key in ("x_ref", "y_ref"):
            if not isinstance(record[key], str) or not record[key]:
                raise ValueError("%s must be a nonempty reference string" % key)
            if record[key] not in self.declarations:
                raise ValueError("undefined reference %r" % record[key])
        for key in ("x_mass", "y_mass", "epsilon"):
            if not _is_number(record[key]) or record[key] <= 0:
                raise ValueError("%s must be a positive finite number" % key)
        x_mass, y_mass = float(record["x_mass"]), float(record["y_mass"])
        self.compile(record["x_ref"])
        self.compile(record["y_ref"])
        x_side = self.expand(record["x_ref"], x_mass)
        y_side = self.expand(record["y_ref"], y_mass)
        if not x_side or not y_side:
            raise ValueError("problem %r has an empty side (empty group or all-zero shares)"
                             % identifier)
        x_total = math.fsum(item[1] for item in x_side.values())
        y_total = math.fsum(item[1] for item in y_side.values())
        for side, total, wanted in (("x", x_total, x_mass), ("y", y_total, y_mass)):
            if not math.isclose(total, wanted, rel_tol=1e-12, abs_tol=0.0):
                raise ValueError(
                    "problem %r side %s loses mass to empty/zero-share members: %.15g != %.15g"
                    % (identifier, side, total, wanted))
        flat = dict(
            id=identifier,
            x=[item[0] for item in x_side.values()],
            y=[item[0] for item in y_side.values()],
            a=[item[1] for item in x_side.values()],
            b=[item[1] for item in y_side.values()],
            epsilon=float(record["epsilon"]),
        )
        if len(flat["x"][0]) != len(flat["y"][0]):
            raise ValueError("problem %r mixes embedding dimensions" % identifier)
        return validate(flat)


class HierarchyReader:
    """Streaming strict reader for hierarchical measure documents.

    Feeding arbitrary UTF-8 byte chunks never publishes anything until the
    final chunk confirms the whole document; a truncated tail, bad JSON, an
    undefined reference, a cycle, or a duplicate name fails the reader
    permanently and no problem is released.
    """

    def __init__(self, limit=4 * 1024 * 1024):
        self.framer = LineFramer(limit)
        self.registry = HierarchyRegistry()
        self.pending = []
        self.failed = False

    def feed(self, data, final=False):
        if self.failed:
            raise ValueError("hierarchy reader already failed")
        try:
            for here, raw in self.framer.feed(data, final):
                try:
                    record = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
                except (ValueError, UnicodeError) as error:
                    raise ValueError("byte %d: %s" % (here, error)) from error
                if not isinstance(record, dict) or "type" not in record:
                    raise ValueError("byte %d: record must be an object with a type" % here)
                if record["type"] in (LEAF, GROUP):
                    self.registry.add(record)
                elif record["type"] == PROBLEM:
                    self.pending.append((here, record))
                else:
                    raise ValueError("byte %d: unknown record type %r" % (here, record["type"]))
            if not final:
                return []
            published = []
            for here, record in self.pending:
                try:
                    published.append(self.registry.build_problem(record))
                except ValueError as error:
                    raise ValueError("problem at byte %d: %s" % (here, error)) from error
            return published
        except Exception:
            self.failed = True
            raise


def hierarchy_records(path, chunk=4096):
    reader = HierarchyReader()
    with open(path, "rb") as source:
        while True:
            data = source.read(chunk)
            if not data:
                return reader.feed(b"", final=True)
            reader.feed(data)
