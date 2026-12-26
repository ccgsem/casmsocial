import json
from pathlib import Path

import polars as pl

from casmsocial.datasets.colorado_front_range import build_profile_runtime, load_profile
from casmsocial.datasets.colorado_front_range.sources import sha256_file
from casmsocial.ducklake_utils import get_ducklake_connection
from tests.population_input_format import input_format_problems, load_input_format


def _profile():
    profile = load_profile("example-1k")
    population = profile.population.model_copy(update={"person_limit": 2, "minimum_persons_per_cbsa": 1})
    return profile.model_copy(update={"profile_id": "test-runtime-profile", "population": population})


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    profile_dir = tmp_path / "profile"
    destination_dir = tmp_path / "destinations"
    profile_dir.mkdir()
    destination_dir.mkdir()
    tables = {
        "places": pl.DataFrame({
            "sp_id": [101, 102],
            "place_type": ["Household"] * 2,
            "longitude": [0.0, 1.0],
            "latitude": [0.0, 1.0],
            "source_state": ["CO"] * 2,
        }),
        "hh": pl.DataFrame({
            "sp_id": [11, 12],
            "sp_home_id": [101, 102],
            "hh_size": [1, 1],
            "household_type": ["1", "1"],
            "source_state": ["CO", "CO"],
        }),
        "persons": pl.DataFrame(
            {
                "sp_id": [1, 2],
                "sp_hh_id": [11, 12],
                "sp_work_id": [None, None],
                "activity_assignment_kind": [None, None],
                "age": [30.0, 40.0],
                "gender": ["female", "male"],
                "assigned": [1, 1],
                "urban": [1, 1],
                "household_type": ["1", "1"],
                "home_longitude": [0.0, 1.0],
                "home_latitude": [0.0, 1.0],
                "source_state": ["CO", "CO"],
                "home_county_geoid": ["08013", "08031"],
                "home_cbsa_code": ["14540", "19740"],
                "age_group": ["25-64", "25-64"],
            },
            schema_overrides={"sp_id": pl.Int64, "sp_hh_id": pl.Int64, "sp_work_id": pl.Int64},
        ),
        "social_networks": pl.DataFrame({
            "person_id_a": [1],
            "person_id_b": [2],
            "network_kind": ["social"],
            "source_state": ["CO"],
        }),
    }
    manifested = {}
    for name, frame in tables.items():
        path = profile_dir / f"{name}.parquet"
        frame.write_parquet(path)
        manifested[name] = {"rows": frame.height, "sha256": sha256_file(path)}
    (profile_dir / "manifest.json").write_text(
        json.dumps({
            "status": "passed",
            "profile_id": _profile().profile_id,
            "profile_version": _profile().profile_version,
            "tables": manifested,
        })
    )

    supply = pl.DataFrame({
        "place_id": [101, 102, -1, -2],
        "activity_kind": ["home", "home", "shopping", "meal"],
        "latitude": [0.0, 1.0, 0.01, 0.02],
        "longitude": [0.0, 1.0, 0.01, 0.02],
        "cbsa_code": ["14540", "19740", "14540", "14540"],
        "base_capacity": [1, 1, 100, 100],
        "capacity": [1, 1, 1, 100],
        "supply_source": ["synthetic_home", "synthetic_home", "osm", "osm"],
    })
    activities = []
    for person, home in ((1, 101), (2, 102)):
        for day in ("weekday", "weekend"):
            activities.extend([
                (person, day, 0, "home", "home", 0, 300 if person == 1 else 2, home, "home_anchor", "test"),
                (
                    person,
                    day,
                    1,
                    "shopping",
                    "shopping",
                    300 if person == 1 else 2,
                    500,
                    -1,
                    "sampled_destination",
                    "test",
                ),
                (person, day, 2, "meal", "meal", 500, 700, -2, "sampled_destination", "test"),
                (person, day, 3, "home", "home", 700, 1440, home, "home_anchor", "test"),
            ])
    activity_frame = pl.DataFrame(
        activities,
        schema=[
            "person_id",
            "day_type",
            "activity_sequence",
            "activity_kind",
            "activity_purpose",
            "start_minute",
            "end_minute",
            "place_id",
            "location_source",
            "schedule_source",
        ],
        orient="row",
    ).with_columns(pl.col("person_id", "place_id").cast(pl.Int64))
    supply_path = destination_dir / "destination_supply.parquet"
    activity_path = destination_dir / "daily_activities_with_destinations.parquet"
    supply.write_parquet(supply_path)
    activity_frame.write_parquet(activity_path)
    (destination_dir / "manifest.json").write_text(
        json.dumps({
            "status": "passed",
            "profile_id": _profile().profile_id,
            "profile_version": _profile().profile_version,
            "outputs": {
                "destination_supply": {"sha256": sha256_file(supply_path)},
                "daily_activities": {"sha256": sha256_file(activity_path)},
            },
        })
    )
    return profile_dir, destination_dir


def test_build_runtime_routes_repairs_exports_catalogs_and_resumes(tmp_path: Path):
    profile_dir, destination_dir = _inputs(tmp_path)
    output = tmp_path / "runtime"
    manifest = build_profile_runtime(profile_dir, destination_dir, _profile(), output)
    resumed = build_profile_runtime(profile_dir, destination_dir, _profile(), output)

    assert manifest["status"] == "passed"
    assert manifest["acceptance"]["status"] == "passed"
    assert manifest["routing"]["retained_location_infeasible_trip"] > 0
    assert manifest["destination_resolution"] == "event_place_id"
    assert resumed["resumed"] is True
    assert manifest["counts"]["venue_occupancy"][0] == {
        "day_type": "weekday",
        "place_kind": "meal",
        "places_used": 1,
        "peak": 2,
        "peak_p99": 2,
        "over_nominal_size": 0,
    }
    input_format = load_input_format()
    assert manifest["casmsocial_input_version"] == input_format["casmsocial_input_version"]
    assert input_format_problems(output / "casmsocial") == []
    activity_map = json.loads((output / "casmsocial" / "activity_id_map.json").read_text())
    assert {int(key): value for key, value in activity_map.items()} == input_format["activity_ids"]
    exported = pl.read_parquet(output / "casmsocial" / "activities.parquet")
    assert exported.columns == [
        "sp_persons_id",
        "activity_id",
        "activity_sequence",
        "starttime_min",
        "endtime_min",
        "sp_act_id",
    ]
    connection = get_ducklake_connection(output / "ducklake")
    try:
        assert connection.execute("SELECT count(*) FROM colorado_front_range.persons").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM colorado_front_range.social_networks").fetchone()[0] == 1
    finally:
        connection.close()


def test_runtime_keeps_the_household_of_people_who_visit_another_home(tmp_path: Path):
    profile_dir, destination_dir = _inputs(tmp_path)
    supply_path = destination_dir / "destination_supply.parquet"
    supply = pl.read_parquet(supply_path).with_columns(
        pl.when(pl.col("place_id") == 102).then(0.01).otherwise(pl.col("latitude", "longitude")).name.keep(),
        # Any stay counted against a home would exceed this.
        pl.when(pl.col("activity_kind") == "home").then(0).otherwise(pl.col("capacity")).alias("capacity"),
    )
    supply.write_parquet(supply_path)
    # Person 1 wakes up as a guest of person 2 and goes home. Person 2 is a guest all day.
    rows = [
        (person, day, *stay, "test", "test")
        for day in ("weekday", "weekend")
        for person, stay in (
            (1, (0, "visit", "visit", 0, 600, 102)),
            (1, (1, "home", "home", 600, 1440, 101)),
            (2, (0, "visit", "visit", 0, 1440, 101)),
        )
    ]
    activity_path = destination_dir / "daily_activities_with_destinations.parquet"
    columns = pl.read_parquet_schema(activity_path)
    pl.DataFrame(rows, schema=columns, orient="row").write_parquet(activity_path)
    manifest_path = destination_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"] = {
        "destination_supply": {"sha256": sha256_file(supply_path)},
        "daily_activities": {"sha256": sha256_file(activity_path)},
    }
    manifest_path.write_text(json.dumps(manifest))

    result = build_profile_runtime(profile_dir, destination_dir, _profile(), tmp_path / "runtime")

    assert result["acceptance"]["checks"]["capacity_exceedances"] == 0
    assert result["acceptance"]["checks"]["mismatched_stationary_place_kinds"] == 0
    tables = tmp_path / "runtime" / "casmsocial"
    assert pl.read_parquet(tables / "persons.parquet").select("sp_id", "sp_hh_id", "sp_social_id").rows() == [
        (1, 101, None),
        (2, 102, None),
    ]
    assert pl.read_parquet(tables / "hh.parquet").rows() == [(101, 101, 1), (102, 102, 1)]
    assert pl.read_parquet(tables / "activities.parquet").select(
        "sp_persons_id", "activity_id", "sp_act_id"
    ).rows() == [
        (1, 7, 102),
        (1, 0, 101),
        (2, 7, 101),
    ]
    assert pl.read_parquet(tables / "places.parquet")["place_type"].to_list() == ["home", "home"]
    assert json.loads((tables / "activity_id_map.json").read_text())["7"] == "social"
