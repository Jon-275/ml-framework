"""Run the analyst examples under the synced environment or matching installed wheels."""

import hashlib
import json
import re
import subprocess
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ml_contracts import HistoryRecipe
from ml_framework.assessment import compare, example, inspect_report
from ml_framework.history import Fact, Query, build_history, build_recipe_history

GUIDE = Path(__file__).resolve().parents[1] / "docs/onboarding.md"
ASSESSMENT = "eca989ae037fd44be17a0d73303b9ceb09d41d6003d2e1fe3ddbd644ec35e482"
PREPARATION = "36d7e58cff952973df1fcddeea8661e3dc0251083ae191d822b8ce75c33a075c"


class ReviewedGuide(unittest.TestCase):
    """Flag guide changes without executing Markdown as shell input."""

    def setUp(self) -> None:
        """Update the fingerprint only after rerunning the edited commands on both builds."""
        blocks = re.findall(r"^```sh\n(.*?)^```$", GUIDE.read_text(), re.MULTILINE | re.DOTALL)
        self.assertEqual(
            hashlib.sha256("\0".join(blocks).encode()).hexdigest(),
            "18509d32f2af800655d6f006ce31cfcb597f135569a3d8a529ed072a23933c5d",
            "Onboarding commands changed. Verify each example on both clean builds.",
        )


class EngineExamples(ReviewedGuide):
    """The two Python examples need only the base engine installation."""

    def test_comparison(self) -> None:
        """Reject a mismatched digest and reproduce the retained report."""
        self.assertIn(ASSESSMENT, GUIDE.read_text())
        plan, panel = example()
        with self.assertRaisesRegex(ValueError, "assessment digest mismatch"):
            inspect_report(plan, panel, "0" * 64)
        result = inspect_report(plan, panel[::-1], ASSESSMENT)
        self.assertEqual(result, compare(plan, panel))
        self.assertEqual(
            (result.rows, result.units, result.gain, result.blockers), (12, 6, 0.2275, ())
        )

    def test_history(self) -> None:
        """Reopen the matching source and verify the original selected values."""
        self.assertIn(PREPARATION, GUIDE.read_text())
        key = ("west", "0042")
        start = datetime(2025, 1, 1, tzinfo=UTC)
        queries = [Query(key=(d,), entity=key, cutoff=start.replace(day=d)) for d in (3, 5)]
        facts = [
            Fact(
                entity=key,
                feature="sessions",
                effective_at=start,
                known_at=start.replace(day=d),
                value=v,
            )
            for d, v in [(2, 10), (5, 18)]
        ]
        recipe = HistoryRecipe(
            source_revision="usage-v3",
            observation_key=("integer",),
            entity_key=("string", "string"),
            features=("sessions",),
            absent="reject",
            null="keep",
        )
        with self.assertRaisesRegex(ValueError, "source revision differs"):
            build_recipe_history(
                queries,
                facts,
                recipe=recipe,
                source_revision="usage-v4",
                expected_digest=PREPARATION,
            )
        recovered = build_recipe_history(
            queries, facts, recipe=recipe, source_revision="usage-v3", expected_digest=PREPARATION
        )
        old = build_history(queries, facts, features=recipe.features, source_revision="usage-v3")
        self.assertEqual(recovered.history, old)
        self.assertNotEqual(recovered.digest, old.digest)
        self.assertEqual(
            [m.value for r in recovered.history.rows for m in r.matches if m], [10, 18]
        )


class ProfileExample(ReviewedGuide):
    """Exercise the installed command outside the source checkout."""

    def test_cli(self) -> None:
        """Remove an unsupported grouping and retain both snapshot files."""
        self.assertIn("--group-by usage", GUIDE.read_text())
        with TemporaryDirectory(prefix="private example ") as folder:
            tool = Path(sys.executable).with_name("ml-delivery")

            def run_cli(*args: str, code: int = 0) -> dict[str, Any]:
                """Validate the exit status and the correct output channel."""
                result = subprocess.run(
                    [tool, "--workspace", "lab", *args],
                    cwd=folder,
                    env={
                        "HOME": folder,
                        "TMPDIR": folder,
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    },
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, code)
                self.assertFalse(result.stdout if code else result.stderr)
                record: dict[str, Any] = json.loads(result.stderr if code else result.stdout)
                return record

            run_cli("init", "--example", "renewal-review", "--rows", "10")
            data = "lab/decisions/renewal-review/"
            inputs = ("--mapping", data + "fields.json", "--input", data + "example.csv")
            inspection = run_cli("inspect-data", *inputs)
            self.assertEqual(inspection["valid_rows"], 10)
            self.assertFalse(inspection["issues"])
            run_cli("freeze-data", *inputs, "--snapshot", "train")
            pair = Path(folder) / "lab/snapshots/train"
            before = {p.name: p.read_bytes() for p in pair.iterdir()}
            self.assertEqual(set(before), {"manifest.json", "data.parquet"})
            arguments = ("profile-data", "--snapshot", "train", "--task", "classification")
            rejection = run_cli(*arguments, "--group-by", "usage", code=2)
            self.assertEqual((rejection["code"], rejection["field"]), ("INVALID_INPUT", "group_by"))
            profile = run_cli(*arguments)
            self.assertEqual(
                [profile[k] for k in ("rows", "validation", "audit", "purged")], [6, 2, 2, 0]
            )
            self.assertEqual(profile["issue_counts"], {"warnings": 2, "blockers": 0, "withheld": 2})
            self.assertEqual(profile["coverage"]["withheld"], 1)
            self.assertIs(profile["authorized"], False)
            self.assertEqual({p.name: p.read_bytes() for p in pair.iterdir()}, before)


class GuideVerifier(unittest.TestCase):
    """Exercise refusal paths without building packages or executing guide content."""

    def test_changed_commands_require_review(self) -> None:
        """Reject prose that introduces even one extra command in a shell block."""
        from scripts.check_guides import GUIDES, reviewed

        for path, digest in GUIDES.items():
            text = path.read_text()
            reviewed(text, digest)
            with self.assertRaises(ValueError):
                reviewed(text.replace("```sh\n", "```sh\necho unexpected\n", 1), digest)

    def test_empty_or_partial_run_cannot_pass(self) -> None:
        """A successful process without its expected test count proves nothing."""
        from scripts.check_guides import check_count

        check_count("..\nRan 2 tests in 0.012s\n\nOK\n", 2)
        for text in ("", "Ran 1 test in 0.012s\n\nOK", "Ran 2 tests in 0.002s\n\nOK (skipped=1)"):
            with self.assertRaises(ValueError):
                check_count(text, 2)

    def test_bad_build_rejected_before_any_installed_code(self) -> None:
        """An empty or stale installation must not fall back to the checkout."""
        from scripts.check_guides import check_build

        with TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises((ValueError, FileNotFoundError)):
                check_build(path)
            (path / "inspection.json").write_text('{"revision":"unverified"}')
            with self.assertRaises(ValueError):
                check_build(path)


if __name__ == "__main__":
    unittest.main()
