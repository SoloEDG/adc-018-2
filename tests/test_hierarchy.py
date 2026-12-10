import json
import math
import statistics
import time
import unittest

from masslab import Reader, evaluate, step
from hierarchy import HierarchyReader, HierarchyRegistry


def leaf(name, entries):
    return {"type": "leaf", "name": name,
            "leaves": [{"id": identity, "point": point} for identity, point in entries]}


def group(name, items):
    return {"type": "group", "name": name,
            "items": [{"ref": ref, "share": share} for ref, share in items]}


def problem(pid, x_ref, y_ref, mass=1.0, epsilon=0.3):
    return {"type": "problem", "id": pid, "x_ref": x_ref, "x_mass": mass,
            "y_ref": y_ref, "y_mass": mass, "epsilon": epsilon}


def stream(*records):
    return ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode("utf-8")


def parse(data):
    return HierarchyReader().feed(data, final=True)


class HierarchySemantics(unittest.TestCase):
    def test_two_level_group_mass_flow(self):
        docs = [
            leaf("L1", [("a", [0.0, 0.0]), ("b", [1.0, 0.0])]),
            leaf("L2", [("c", [0.0, 1.0]), ("d", [1.0, 1.0])]),
            group("inner", [("L1", 2.0), ("L2", 1.0)]),
            group("root", [("inner", 3.0), ("L2", 1.0)]),
            problem("p1", "root", "root", mass=4.0),
        ]
        flat = parse(stream(*docs))[0]
        identities = ["a", "b", "c", "d"]
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        self.assertEqual(flat["x"], points)
        masses = dict(zip(identities, flat["a"]))
        # root hands 3/4 of 4 = 3 to inner; inner splits 2:1 -> L1 gets 2, L2 gets 1.
        # root also hands 1/4 of 4 = 1 directly to L2; internal leaf split is equal.
        self.assertAlmostEqual(masses["a"], 1.0)
        self.assertAlmostEqual(masses["b"], 1.0)
        self.assertAlmostEqual(masses["c"], 0.5 + 0.5)
        self.assertAlmostEqual(masses["d"], 0.5 + 0.5)
        self.assertTrue(math.isclose(math.fsum(flat["a"]), 4.0, rel_tol=1e-12))
        self.assertTrue(math.isclose(math.fsum(flat["b"]), 4.0, rel_tol=1e-12))

    def test_relative_shares_keep_internal_leaf_mass(self):
        docs = [
            leaf("L", [("a", [0.0]), ("b", [1.0]), ("c", [2.0])]),
            group("g", [("L", 7.0)]),
            problem("p", "g", "g", mass=9.0),
        ]
        flat = parse(stream(*docs))[0]
        for mass in flat["a"] + flat["b"]:
            self.assertAlmostEqual(mass, 3.0)

    def test_same_coordinate_different_identity_never_merges(self):
        docs = [
            leaf("L1", [("alpha", [0.5, 0.5])]),
            leaf("L2", [("beta", [0.5, 0.5])]),
            group("g", [("L1", 1.0), ("L2", 1.0)]),
            problem("p", "g", "g"),
        ]
        flat = parse(stream(*docs))[0]
        self.assertEqual(len(flat["x"]), 2)
        self.assertEqual(flat["x"][0], flat["x"][1])
        self.assertAlmostEqual(flat["a"][0], 0.5)
        self.assertAlmostEqual(flat["a"][1], 0.5)

    def test_repeated_reference_merges_only_equal_identity(self):
        docs = [
            leaf("shared", [("same", [0.0]), ("other", [1.0])]),
            leaf("solo", [("other2", [2.0])]),
            group("g", [("shared", 1.0), ("shared", 3.0), ("solo", 0.0)]),
            problem("p", "g", "g", mass=8.0),
        ]
        flat = parse(stream(*docs))[0]
        masses = {identity: mass for identity, mass in
                  zip(["same", "other", "other2"], flat["a"])}
        # shared gets 2 and 6; each internal leaf keeps its equal internal split.
        self.assertAlmostEqual(masses["same"], 4.0)
        self.assertAlmostEqual(masses["other"], 4.0)
        self.assertNotIn("other2", masses)

    def test_empty_group_and_zero_share_rejected_for_learning(self):
        good = leaf("L", [("a", [0.0]), ("b", [1.0])])
        cases = [
            [good, group("empty", []), problem("p", "empty", "L")],
            [good, group("zero", [("L", 0.0)]), problem("p", "zero", "L")],
        ]
        for docs in cases:
            with self.assertRaises(ValueError):
                parse(stream(*docs))

    def test_undefined_cycle_and_duplicate(self):
        with self.assertRaises(ValueError):
            parse(stream(leaf("L", [("a", [0.0])]), problem("p", "missing", "L")))
        cycle = [group("g1", [("g2", 1.0)]), group("g2", [("g1", 1.0)]),
                 leaf("L", [("a", [0.0])]), problem("p", "g1", "L")]
        with self.assertRaises(ValueError):
            parse(stream(*cycle))
        declared = leaf("L", [("a", [0.0])])
        with self.assertRaises(ValueError):
            parse(stream(declared, declared, problem("p", "L", "L")))

    def test_forward_reference_resolves_at_finalization(self):
        docs = [
            group("root", [("later", 1.0)]),
            problem("p", "root", "root"),
            leaf("later", [("a", [0.0]), ("b", [1.0])]),
        ]
        reader = HierarchyReader()
        self.assertEqual(reader.feed(stream(*docs[:2]), final=False), [])
        flat = reader.feed(stream(*docs[2:]), final=True)
        self.assertEqual(len(flat), 1)
        self.assertAlmostEqual(flat[0]["a"][0], 0.5)

    def test_incomplete_document_never_publishes(self):
        docs = stream(leaf("L", [("a", [0.0])]), problem("p", "L", "L"))
        last_newline = docs.rindex(b"\n", 0, len(docs) - 1)
        # Any cut that leaves an unterminated frame fails and publishes nothing.
        for cut in range(1, last_newline + 1):
            reader = HierarchyReader()
            with self.assertRaises(ValueError):
                reader.feed(docs[:cut], final=True)
            self.assertTrue(reader.failed)
            with self.assertRaises(ValueError):
                reader.feed(docs[cut:], final=True)
        # Feeding the complete document in pieces still releases nothing until
        # the final confirmation; a nested truncation of the last frame fails.
        reader = HierarchyReader()
        self.assertEqual(reader.feed(docs[:last_newline + 1], final=False), [])
        tail = docs[last_newline + 1:]
        self.assertEqual(reader.feed(tail[:len(tail) // 2], final=False), [])
        with self.assertRaises(ValueError):
            reader.feed(b"", final=True)
        self.assertTrue(reader.failed)

    def test_utf8_arbitrary_cuts_match_whole_stream(self):
        docs = stream(
            leaf("片", [("葉①", [0.0, 0.0]), ("葉②", [1.0, 2.0])]),
            group("群組", [("片", 1.0)]),
            problem("問題", "群組", "群組"),
        )
        whole = parse(docs)
        for cut in range(len(docs) + 1):
            reader = HierarchyReader()
            pieces = reader.feed(docs[:cut]) + reader.feed(docs[cut:], final=True)
            self.assertEqual(pieces, whole)

    def test_expansion_matches_explicit_flat_training(self):
        docs = [
            leaf("L1", [("a", [0.0, 0.0]), ("b", [1.0, 1.0])]),
            leaf("L2", [("c", [2.0, 0.0]), ("d", [0.0, 2.0])]),
            group("root", [("L1", 3.0), ("L2", 1.0)]),
            problem("p", "root", "root", mass=2.0, epsilon=0.25),
        ]
        flat = parse(stream(*docs))[0]
        explicit = dict(
            id="p",
            x=[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]],
            y=[[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]],
            a=[0.75, 0.75, 0.25, 0.25],
            b=[0.75, 0.75, 0.25, 0.25],
            epsilon=0.25,
        )
        self.assertEqual(flat, explicit)
        for theta in (-0.7, 0.0, 1.3):
            hierarchical = evaluate(flat, theta)
            direct = evaluate(explicit, theta)
            for key in ("plan", "value", "gradient", "residual"):
                self._assert_close(hierarchical[key], direct[key], 1e-8)

    def test_hierarchical_training_matches_flat_step(self):
        docs = [
            leaf("L1", [("a", [0.0, 0.0]), ("b", [1.0, 1.0])]),
            leaf("L2", [("c", [2.0, 0.0])]),
            leaf("R1", [("u", [0.5, 0.5]), ("v", [1.5, 0.2]), ("w", [2.5, 1.1])]),
            leaf("R2", [("e", [3.0, 3.0]), ("f", [0.0, 3.0])]),
            group("root", [("L1", 1.0), ("L2", 1.0)]),
            problem("p1", "root", "R1", epsilon=0.4),
            problem("p2", "L2", "R2", mass=3.0, epsilon=0.2),
        ]
        batch = parse(stream(*docs))
        model = dict(theta=0.1, velocity=0.0, iteration=0)
        hierarchical_model = step(model, batch)
        explicit = [dict(row) for row in batch]
        self.assertEqual(step(model, explicit), hierarchical_model)

    def test_conflicting_identity_points_rejected(self):
        docs = [
            leaf("L1", [("same", [0.0])]),
            leaf("L2", [("same", [9.0])]),
            group("g", [("L1", 1.0), ("L2", 1.0)]),
            problem("p", "g", "g"),
        ]
        with self.assertRaises(ValueError):
            parse(stream(*docs))

    def test_mass_loss_from_zero_share_detected(self):
        docs = [
            leaf("L", [("a", [0.0]), ("b", [1.0])]),
            group("g", [("L", 1.0), ("L", 0.0)]),
            problem("p", "g", "g", mass=2.0),
        ]
        flat = parse(stream(*docs))[0]
        self.assertAlmostEqual(math.fsum(flat["a"]), 2.0)

    def _assert_close(self, left, right, delta):
        if isinstance(left, list):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self._assert_close(a, b, delta)
        else:
            self.assertLessEqual(abs(left - right), delta)


class HierarchyStreaming(unittest.TestCase):
    def test_nothing_published_before_final(self):
        docs = stream(group("root", [("L", 1.0)]),
                      leaf("L", [("a", [0.0])]), problem("p", "root", "root"))
        reader = HierarchyReader()
        midpoint = len(docs) // 2
        self.assertEqual(reader.feed(docs[:midpoint]), [])
        self.assertEqual(reader.feed(docs[midpoint:]), [])
        self.assertEqual(len(reader.feed(b"", final=True)), 1)

    def test_bad_share_and_duplicate_json_key(self):
        bad_share = stream(leaf("L", [("a", [0.0])]),
                           group("g", [("L", -1.0)]), problem("p", "g", "g"))
        with self.assertRaises(ValueError):
            parse(bad_share)
        duplicate = b'{"type":"leaf","name":"L","name":"M","leaves":[]}\n'
        with self.assertRaises(ValueError):
            parse(duplicate)

    def test_plain_reader_unchanged(self):
        from masslab import fixture
        raw = (json.dumps(fixture(2, 2)) + "\n").encode()
        self.assertEqual(len(Reader().feed(raw, final=True)), 1)


class HierarchyPerformance(unittest.TestCase):
    def test_two_leaves_single_root_expansion_budget(self):
        # Two complete leaf fragments, each referenced once by one root group.
        # Three rounds; each round expands both sides of one problem.
        registry = HierarchyRegistry()
        registry.add(leaf("L1", [("a", [0.0]), ("b", [1.0])]))
        registry.add(leaf("L2", [("c", [2.0]), ("d", [3.0])]))
        registry.add(group("root", [("L1", 1.0), ("L2", 1.0)]))
        registry.compile("root")  # memoize declarations, as a warm registry would
        registry.expand("root", 1.0)
        registry.expand("root", 1.0)  # warm up: fragments are complete in memory
        rounds = []
        for _ in range(3):
            start = time.perf_counter_ns()
            registry.expand("root", 1.0)
            registry.expand("root", 1.0)
            rounds.append((time.perf_counter_ns() - start) / 1e6)
        median_ms = statistics.median(rounds)
        self.assertLessEqual(median_ms, 0.01,
                             "median expansion %.5f ms exceeds 0.01 ms" % median_ms)


if __name__ == "__main__":
    unittest.main()
