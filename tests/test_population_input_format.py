"""Prove that a population written to the published input format loads and runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from casmsocial.citysim.colorado_front_range_schedule_model import ACTIVITY_NAMES, PLANNED_ACTIVITY_NAMES
from scripts.create_colorado_front_range_fixture_ducklake import materialize_fixture
from tests.population_input_format import input_format_problems, load_input_format

ROOT = Path(__file__).parents[1]
MPI_LAUNCHER = shutil.which("mpiexec")
HOME_A, HOME_B, SCHOOL, WORK = 101, 102, 201, -301  # place identifiers may be negative


def _write_population(table_dir: Path) -> None:
    """Write two made-up households: two adults who work together and two children at one school."""
    table_dir.mkdir(parents=True)
    columns = {name: table["columns"] for name, table in load_input_format()["tables"].items()}
    polars_types = {"BIGINT": pl.Int64, "INTEGER": pl.Int32, "DOUBLE": pl.Float64, "VARCHAR": pl.String}
    # person: (household, home, daytime activity, daytime place)
    people = {
        1: (11, HOME_A, 1, WORK),
        2: (11, HOME_A, 2, SCHOOL),
        3: (12, HOME_B, 1, WORK),
        4: (12, HOME_B, 2, SCHOOL),
    }
    activities = []
    for person, (_, home, activity, place) in people.items():
        # Person 3 spends the evening at the other household's home.
        evening = [(7, 1050, 1200, HOME_A), (0, 1230, 1440, HOME_B)] if person == 3 else [(0, 1050, 1440, home)]
        stays = [(0, 0, 450, home), (activity, 500, 1000, place), *evening]
        activities += [
            (person, kind, order, start, end, where) for order, (kind, start, end, where) in enumerate(stays)
        ]
    rows = {
        "persons": [
            {
                "sp_id": person,
                "sp_hh_id": household,
                "sp_work_id": place if activity == 1 else None,
                "sp_school_id": place if activity == 2 else None,
            }
            for person, (household, _, activity, place) in people.items()
        ],
        "hh": [(11, HOME_A, 2), (12, HOME_B, 2)],
        "places": [
            (HOME_A, 0, "home", "home a", 0.00, 0.00),
            (HOME_B, 0, "home", "home b", 0.01, 0.00),
            (SCHOOL, 0, "school", "school", 0.00, 0.01),
            (WORK, 0, "work", "work", 0.01, 0.01),
        ],
        "activities": activities,
        "social_networks": [(1, 2, "household", "XX"), (1, 3, "work", "XX"), (2, 4, "school", "XX")],
    }
    for name, table in rows.items():
        schema = {column: polars_types[rule["type"]] for column, rule in columns[name].items()}
        pl.DataFrame(table, schema=schema, orient=None if name == "persons" else "row").write_parquet(
            table_dir / f"{name}.parquet"
        )


def _run(work_dir: Path, ducklake: Path, ranks: int) -> pl.DataFrame:
    """Run the example configuration and return occupancy per tick, summed over ranks."""
    output = work_dir / f"output-{ranks}"
    # An explicit copy of os.environ leaves out the variables mpi4py sets in this process,
    # which would make the child take itself for part of a running MPI job.
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith(("CASMSOCIAL_", "PMIX_", "PRTE_"))
    }
    environment |= {"CASMSOCIAL_DATA_PATH": str(work_dir), "CASMSOCIAL_DUCKLAKE_PATH": str(ducklake)}
    overrides = {"observers.output_dir": str(output), "partition.require_full_coverage": ranks > 1}
    config = ROOT / "config" / "colorado_front_range_fixture.yaml"
    result = subprocess.run(
        [MPI_LAUNCHER, "-n", str(ranks), sys.executable, "-m", "casmsocial", str(config), json.dumps(overrides)],
        cwd=work_dir,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    occupancy = pl.read_parquet(
        output / "colorado_front_range_fixture_schedule_occupancy.parquet", hive_partitioning=True
    )
    return (
        occupancy.group_by("tick")
        .agg(
            pl.col("active_person_count", "in_person_interaction_count", "remote_message_count").sum(),
            pl.col("max_place_occupancy").max(),
        )
        .sort("tick")
    )


def test_format_matches_the_model():
    input_format = load_input_format()

    assert input_format["casmsocial_input_version"] == 1
    assert list(input_format["activity_ids"].items()) == list(enumerate(ACTIVITY_NAMES))
    assert list(input_format["tables"]["persons"]["columns"]) == ["sp_id", *PLANNED_ACTIVITY_NAMES]


@pytest.mark.skipif(MPI_LAUNCHER is None, reason="MPI launcher unavailable")
def test_made_up_population_loads_and_runs_on_one_and_two_ranks(tmp_path: Path):
    tables = tmp_path / "runtime" / "casmsocial"
    _write_population(tables)
    assert input_format_problems(tables) == []
    outputs = {
        f"casmsocial/{path.name}": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in tables.glob("*.parquet")
    }
    (tmp_path / "runtime" / "manifest.json").write_text(json.dumps({"status": "passed", "outputs": outputs}))

    runs = {}
    for ranks in (1, 2):
        ducklake = tmp_path / f"ducklake-{ranks}"
        counts = materialize_fixture(tmp_path / "runtime", ducklake, partition_ranks=ranks)
        assert counts["persons"] == counts["places"] == counts["place_partitions"] == 4
        runs[ranks] = _run(tmp_path, ducklake, ranks)

    hours = runs[1].to_dicts()  # hourly ticks from midnight to midnight
    assert len(hours) == 25
    noon, evening = hours[12], hours[18]
    # At noon both work friends and both school friends are together; household ties are apart.
    assert (noon["active_person_count"], noon["max_place_occupancy"], noon["in_person_interaction_count"]) == (4, 2, 2)
    # At 18:00 the visitor joins the two people at the other home.
    assert (evening["active_person_count"], evening["max_place_occupancy"]) == (4, 3)
    assert runs[1].equals(runs[2])


@pytest.mark.parametrize(
    ("table", "change", "problem"),
    [
        ("persons", lambda frame: frame.drop("sp_other_id"), "persons.sp_other_id is missing"),
        (
            "hh",
            lambda frame: frame.with_columns(pl.col("hh_size").cast(pl.Int64)),
            "hh.hh_size is BIGINT, expected INTEGER",
        ),
        ("places", lambda frame: frame.with_columns(place_name=pl.lit(None, pl.String)), "places.place_name has nulls"),
        (
            "hh",
            lambda frame: frame.with_columns(sp_home_id=pl.lit(999, pl.Int64)),
            "hh.sp_home_id has values that are not in places.sp_id",
        ),
        ("places", lambda frame: pl.concat([frame, frame]), "places repeats a key (sp_id)"),
    ],
)
def test_format_check_reports_tables_that_break_it(tmp_path: Path, table, change, problem):
    _write_population(tmp_path / "tables")
    path = tmp_path / "tables" / f"{table}.parquet"
    change(pl.read_parquet(path)).write_parquet(path)

    assert input_format_problems(tmp_path / "tables") == [problem]
