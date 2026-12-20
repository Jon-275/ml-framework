"""Check the declared workload without launching any benchmark."""

from dataclasses import replace
from itertools import islice
from pathlib import Path

import pytest
from examples import capacity_profiles as profiles
from examples import scale_comparison

HOST = profiles.Host("Apple M5 Pro", "26.7.3", "arm64", "3.12.16", 15, 24, 6, 202, 2.1, 1)


def test_trial_order_and_legacy_scope() -> None:
    assert scale_comparison.SIZES == (100, 1000, 10000)
    assert profiles.SIZES == (10000, 40000, 80000)
    serial = list(profiles.trials("stages"))
    assert len(serial) == len(set(serial)) == 45
    assert serial[:5] == [
        (1, 10000, "repeated", 1, "serial"),
        (1, 10000, "gtm", 4, "serial"),
        (1, 10000, "gtm", 32, "serial"),
        (1, 10000, "finance", 4, "serial"),
        (1, 10000, "finance", 32, "serial"),
    ]
    assert [case[3] for case in serial[16:20]] == [32, 4, 32, 4]
    for study, count in (("alternatives", 12), ("recovery", 6)):
        pairs = list(profiles.trials(study))
        assert len(pairs) == len(set(pairs)) == count
        for left, right in zip(pairs[::2], pairs[1::2], strict=True):
            assert left[:-1] == right[:-1]
            modes = ("serial", "bounded") if study == "alternatives" else ("clean", "interrupted")
            assert (left[-1], right[-1]) == (modes if left[0] % 2 else modes[::-1])
    with pytest.raises(ValueError):
        list(profiles.trials("unknown"))


@pytest.mark.parametrize(("name", "periods"), [("gtm", 10), ("finance", 20)])
def test_width_pairs_hold_the_same_history(name: str, periods: int) -> None:
    small = list(profiles.training_rows(name, 10000, 4))
    wide = profiles.training_rows(name, 10000, 32)
    assert len(small) == len({row[0] for row in small}) == 10000
    assert {row[1] for row in small} == set(range(periods))
    assert {row[2] for row in small} == set(range(10000 // periods))
    assert [column.count(None) for column in list(zip(*small, strict=True))[4:]] == [500] * 4
    assert sum(row[1] < periods * 4 // 5 for row in small) == 8000
    for narrow, full in zip(small, wide, strict=True):
        assert len(full) == 36 and len(narrow) == 8
        assert narrow == tuple(islice(full, 8))
    outcomes = {row[3] for row in small}
    if name == "gtm":
        assert outcomes == {0, 1}
    else:
        assert min(outcomes) < 0 < max(outcomes)
    for size in profiles.SIZES:
        assert small[:2] == list(islice(profiles.training_rows(name, size, 4), 2))


def test_undeclared_inputs_refused() -> None:
    for args in (("other", 10000, 4), ("gtm", 100, 4), ("finance", 40000, 33)):
        with pytest.raises(ValueError):
            next(profiles.training_rows(*args))


def test_host_guard() -> None:
    assert not HOST.holds()
    for bad in (
        replace(HOST, cpu="other"),
        replace(HOST, cores=12),
        replace(HOST, memory_gib=16),
        replace(HOST, available_gib=3.99),
        replace(HOST, available_gib=float("nan")),
        replace(HOST, disk_gib=7.99),
        replace(HOST, load=12.1),
        replace(HOST, pressure=2),
    ):
        assert bad.holds()
    assert (
        profiles.available_memory(
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 4096.\nPages inactive: 61440.\nPages speculative: 8192."
        )
        == 1
    )
    with pytest.raises(ValueError):
        profiles.available_memory("Pages free: 4096.")


def test_preflight_holds_on_counter_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    for value, code in ((HOST, 0), (replace(HOST, pressure=2), 2)):
        monkeypatch.setattr(profiles, "observe", lambda host=value: host)
        assert profiles.main(["stages"]) == code
        plan = json.loads(capsys.readouterr().out)
        assert plan["holds"] == value.holds()
        assert len(plan["trials"]) == 45

    def missing() -> profiles.Host:
        raise OSError("private")

    monkeypatch.setattr(profiles, "observe", missing)
    assert profiles.main(["stages"]) == 2
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err


def test_repeated_fixture_retains_legacy_sampling() -> None:
    plan, features, labels = scale_comparison.inputs(profiles.SIZES[0])
    assert len(features) == len(labels) == 10000
    assert len({member.entity for member in plan.population}) == 5000
    assert sum(member.entity == "u0" for member in plan.population) == 2500
    assert (plan.seed, plan.draws, plan.required_groups) == (7, 1000, ("g0", "g1"))
    assert {value for _, value in features} == set(range(47))


def test_storage_bindings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.capacity_stages import storage_sample, verified_read

    order = list(profiles.trials("storage"))
    assert len(order) == 3 * 3 * 2 * 2 * 4
    assert [entry[-1] for entry in order[:4]] == [entry[-1] for entry in order[48:52]][::-1]
    monkeypatch.setattr(profiles, "SIZES", (100,))
    controls = set()
    for mode in ("csv", "sqlite", "duckdb", "parquet"):
        folder = tmp_path / mode
        folder.mkdir()
        sample = storage_sample(folder, 100, "gtm", 4, mode)
        assert sample.edges > 0 and sample.durable_bytes > 0 and sample.evaluated == 20
        controls.add((sample.source, sample.digest, sample.edges))
        original = folder / "source.csv"
        original.write_bytes(original.read_bytes().replace(b"0,", b"1,", 1))
        with pytest.raises(ValueError, match="revision"):
            verified_read(folder, mode, sample.source)
    assert len(controls) == 1


def test_storage_report_rejects_unmatched_trials(monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.capacity_summary import summary

    monkeypatch.setattr(profiles, "SIZES", (100,))
    records = [
        dict(
            repeat=str(repeat),
            rows=str(rows),
            name=name,
            width=str(width),
            mode=mode,
            source="a" * 64,
            digest="b" * 64,
            status="ok",
            pressure="1",
            load="2",
            available_gib="6",
            disk_gib="100",
            edges="200",
            evaluated="20",
            loss="0.5",
            cpu_ms="30",
            peak_mib="42",
            wall_ms="50",
            scratch_bytes="1000",
            durable_bytes="10",
            input_blocks="0",
            output_blocks="0",
            **dict.fromkeys(
                (
                    "fixture_ms",
                    "freeze_ms",
                    "cold_ms",
                    "warm_ms",
                    "validate_ms",
                    "fit_ms",
                    "predict_ms",
                    "compare_ms",
                    "search_ms",
                    "write_ms",
                    "retry_ms",
                ),
                "1",
            ),
        )
        for repeat, rows, name, width, mode in profiles.trials("storage")
    ]
    assert len(summary(records, "storage").splitlines()) == 17
    for loss in ("-1", "1.5"):
        with pytest.raises(ValueError):
            summary([r | {"loss": loss} for r in records], "storage")
    for field, bad in (
        ("source", "c" * 64),
        ("digest", "d" * 64),
        ("edges", "0"),
        ("cold_ms", "nan"),
        ("loss", "0.4"),
        ("status", "timeout"),
        ("load", "13"),
        ("durable_bytes", "-1"),
        ("peak_mib", "2000"),
    ):
        with pytest.raises(ValueError):
            summary([*records[:-1], records[-1] | {field: bad}], "storage")
    with pytest.raises(ValueError):
        summary(records[:-1], "storage")
