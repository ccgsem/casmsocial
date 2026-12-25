import json
import shutil
from pathlib import Path

import geopandas as gpd
import polars as pl
import pytest
from shapely.geometry import Point, box

from casmsocial.datasets.colorado_front_range import (
    BASE_CAPACITY,
    build_profile_destinations,
    load_profile,
)
from casmsocial.datasets.colorado_front_range.destination_supply import (
    MINIMUM_LOCAL_VENUES,
    _assign_destinations,
    _category,
    _measure_buildings,
    _nominal_capacity,
    extract_profile_osm_pois,
)
from casmsocial.datasets.colorado_front_range.sources import sha256_file


def _profile():
    profile = load_profile("example-1k")
    population = profile.population.model_copy(update={"person_limit": 4, "minimum_persons_per_cbsa": 1})
    return profile.model_copy(update={"profile_id": "test-destination-profile", "population": population})


def _write_profile(root: Path) -> Path:
    root.mkdir()
    cbsa_codes = ["14540", "19740", "22660", "24540"]
    frames = {
        "places": pl.DataFrame({
            "sp_id": [101, 102, 103, 104],
            "place_type": ["Household"] * 4,
            "longitude": [0.5, 2.5, 4.5, 6.5],
            "latitude": [0.5] * 4,
            "source_state": ["CO"] * 4,
        }),
        "hh": pl.DataFrame({
            "sp_id": [11, 12, 13, 14],
            "sp_home_id": [101, 102, 103, 104],
            "hh_size": [1] * 4,
            "household_type": ["1"] * 4,
            "source_state": ["CO"] * 4,
        }),
        "persons": pl.DataFrame(
            {
                "sp_id": [1, 2, 3, 4],
                "sp_hh_id": [11, 12, 13, 14],
                "sp_work_id": [None] * 4,
                "activity_assignment_kind": [None] * 4,
                "age": [30.0] * 4,
                "gender": ["female", "male", "female", "male"],
                "assigned": [1] * 4,
                "urban": [1] * 4,
                "household_type": ["1"] * 4,
                "home_longitude": [0.5, 2.5, 4.5, 6.5],
                "home_latitude": [0.5] * 4,
                "source_state": ["CO"] * 4,
                "home_county_geoid": ["08013", "08031", "08069", "08123"],
                "home_cbsa_code": cbsa_codes,
                "age_group": ["25-64"] * 4,
            },
            schema_overrides={"sp_id": pl.Int64, "sp_hh_id": pl.Int64, "sp_work_id": pl.Int64},
        ),
        "social_networks": pl.DataFrame(
            schema={
                "person_id_a": pl.Int64,
                "person_id_b": pl.Int64,
                "network_kind": pl.String,
                "source_state": pl.String,
            }
        ),
    }
    tables = {}
    for name, frame in frames.items():
        path = root / f"{name}.parquet"
        frame.write_parquet(path)
        tables[name] = {"path": f"{name}.parquet", "rows": frame.height, "sha256": sha256_file(path)}
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "passed",
                "profile_id": _profile().profile_id,
                "profile_version": _profile().profile_version,
                "tables": tables,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def _write_schedules(root: Path) -> Path:
    root.mkdir()
    rows = []
    for person_id, home_id in zip(range(1, 5), range(101, 105), strict=True):
        for day_type in ("weekday", "weekend"):
            for sequence, kind, start, end in (
                (0, "home", 0, 300),
                (1, "personal_care", 300, 400),
                (2, "shopping", 400, 500),
                (3, "travel", 500, 520),
                (4, "meal", 520, 600),
                (5, "home", 600, 1440),
            ):
                rows.append({
                    "person_id": person_id,
                    "day_type": day_type,
                    "activity_sequence": sequence,
                    "activity_kind": kind,
                    "start_minute": start,
                    "end_minute": end,
                    "place_id": None if kind == "travel" else home_id,
                    "location_source": "donor_travel_placeholder" if kind == "travel" else "home_anchor",
                    "schedule_source": "test",
                })
    schedule = pl.DataFrame(rows, schema_overrides={"person_id": pl.Int64, "place_id": pl.Int64})
    path = root / "daily_activities.parquet"
    schedule.write_parquet(path)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "passed",
                "profile_id": _profile().profile_id,
                "profile_version": _profile().profile_version,
                "outputs": {"daily_activities": {"path": path.name, "sha256": sha256_file(path)}},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def _write_counties(path: Path, west: float = 0) -> None:
    geoids = [
        "08013",
        "08001",
        "08005",
        "08014",
        "08019",
        "08031",
        "08035",
        "08039",
        "08047",
        "08059",
        "08093",
        "08069",
        "08123",
    ]
    inhabited = {
        "08013": box(0, 0, 1, 1),
        "08031": box(2, 0, 3, 1),
        "08069": box(4, 0, 5, 1),
        "08123": box(6, 0, 7, 1),
    }
    counties = gpd.GeoDataFrame(
        {"GEOID": geoids, "STATEFP": ["08"] * len(geoids)},
        geometry=[inhabited.get(geoid, box(20 + index, 0, 21 + index, 1)) for index, geoid in enumerate(geoids)],
        crs="EPSG:4326",
    )
    counties.set_geometry(counties.translate(west)).to_file(path, driver="GPKG")


def _write_osm_candidates(path: Path) -> None:
    categories = [
        {"shop": "supermarket"},
        {"shop": "convenience"},
        {"amenity": "restaurant"},
        {"amenity": "clinic"},
        {"leisure": "park"},
        {"amenity": "library"},
        {"amenity": "bank"},
    ]
    centers = [0.5, 2.5, 4.5, 6.5]
    rows = []
    geometries = []
    osm_id = 1
    for center in centers:
        for index, tags in enumerate(categories):
            rows.append({
                "osm_id": osm_id,
                "amenity": tags.get("amenity"),
                "shop": tags.get("shop"),
                "leisure": tags.get("leisure"),
                "tourism": None,
                "healthcare": None,
                "other_tags": None,
            })
            geometries.append(Point(center + index * 0.01, 0.5))
            osm_id += 1
    gpd.GeoDataFrame(rows, geometry=geometries, crs="EPSG:4326").to_file(path, layer="points", driver="GPKG")


def test_osm_tag_mapping_and_base_capacity_contract():
    assert _category({"shop": "supermarket"}) == "shopping"
    assert _category({"amenity": "restaurant"}) == "meal"
    assert _category({"healthcare": "clinic"}) == "healthcare"
    assert _category({"leisure": "park"}) == "recreation"
    assert _category({"amenity": "library"}) == "social"
    assert _category({"amenity": "bank"}) == "errand"
    assert _category({"amenity": "bicycle_parking"}) is None
    assert BASE_CAPACITY["recreation"] == 125


def test_build_destinations_assigns_administrative_cbsas_and_event_places(tmp_path: Path):
    profile_dir = _write_profile(tmp_path / "profile")
    schedule_dir = _write_schedules(tmp_path / "schedules")
    counties = tmp_path / "counties.gpkg"
    candidates = tmp_path / "osm_candidates.gpkg"
    _write_counties(counties)
    _write_osm_candidates(candidates)
    output = tmp_path / "destinations"

    manifest = build_profile_destinations(
        profile_dir,
        schedule_dir,
        candidates,
        counties,
        _profile(),
        output,
        minimum_places_per_activity_kind=1,
    )
    resumed = build_profile_destinations(
        profile_dir,
        schedule_dir,
        candidates,
        counties,
        _profile(),
        output,
        minimum_places_per_activity_kind=1,
    )
    pois = pl.read_parquet(output / "osm_pois.parquet")
    supply = pl.read_parquet(output / "destination_supply.parquet")
    activities = pl.read_parquet(output / "daily_activities_with_destinations.parquet")

    assert manifest["status"] == "passed"
    assert manifest["assignment"]["acceptance"]["status"] == "passed"
    assert manifest["assignment"]["policy"] == "event_level_deterministic_nearest_venue_cells_by_size"
    assert manifest["routing_status"] == "ready_for_step_10_routing"
    assert manifest["governance"]["distribution_policy"] == "local_build_only"
    assert manifest["governance"]["redistribution_authorized"] is False
    assert manifest["governance"]["license"] == "ODbL-1.0"
    notice = (output / "OPENSTREETMAP_ATTRIBUTION.md").read_text()
    assert "© OpenStreetMap contributors" in notice
    assert "Local build only" in notice
    assert manifest["outputs"]["osm_attribution"]["sha256"] == sha256_file(output / "OPENSTREETMAP_ATTRIBUTION.md")
    assert resumed["resumed"] is True
    assert pois.height == 28
    assert set(pois["cbsa_code"]) == {"14540", "19740", "22660", "24540"}
    assert {"home", "shopping", "meal", "healthcare", "recreation", "social", "errand", "other"} <= set(
        supply["activity_kind"]
    )
    assert "travel" not in set(activities["activity_kind"])
    assert activities.filter(pl.col("activity_kind").is_in(["shopping", "meal"]))["place_id"].max() < 0
    assert set(activities["place_id"]) <= set(supply["place_id"])
    assert activities.filter(pl.col("activity_purpose") == "personal_care").select(
        "activity_kind", "location_source"
    ).unique().row(0) == ("home", "home_anchor")
    assert (
        activities.filter((pl.col("person_id") == 1) & (pl.col("activity_kind") == "shopping"))["place_id"].n_unique()
        == 2
    )

    (output / "OPENSTREETMAP_ATTRIBUTION.md").write_text("tampered\n")
    with pytest.raises(FileExistsError, match="not resumable"):
        build_profile_destinations(
            profile_dir,
            schedule_dir,
            candidates,
            counties,
            _profile(),
            output,
            minimum_places_per_activity_kind=1,
        )


def _visit_assignment(root: Path, ties: list[tuple[int, int]], host_away: tuple[int, ...] = ()) -> tuple:
    """Assign one weekday visit by person 1, who lives alone at home 101.

    Homes 102 to 104 share the grid cell of home 101, home 105 is 9 km away and home 106 is 80 km away.
    """
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    homes = [101, 102, 103, 104, 105, 106]
    latitudes = [40.01, 40.011, 40.012, 40.013, 40.09, 40.73]
    people = range(1, 7)
    pl.DataFrame({
        "sp_id": people,
        "sp_hh_id": [home - 90 for home in homes],
        "home_cbsa_code": ["14540"] * 6,
        "home_latitude": latitudes,
        "home_longitude": [-105.01] * 6,
    }).write_parquet(root / "persons.parquet")
    pl.DataFrame({"sp_id": [home - 90 for home in homes], "sp_home_id": homes}).write_parquet(root / "hh.parquet")
    pl.DataFrame(ties, schema={"person_id_a": pl.Int64, "person_id_b": pl.Int64}, orient="row").write_parquet(
        root / "social_networks.parquet"
    )
    pl.DataFrame({
        "place_id": [*homes, -1],
        "activity_kind": ["home"] * 6 + ["social"],
        "latitude": [*latitudes, 40.01],
        "longitude": [-105.01] * 7,
        "cbsa_code": ["14540"] * 7,
        "supply_source": ["synthetic_home"] * 6 + ["openstreetmap_scenario_capacity"],
    }).with_columns(pl.lit(50).alias("base_capacity")).write_parquet(root / "supply.parquet")
    rows = []
    for person, home in zip(people, homes, strict=True):
        middle = "visit" if person == 1 else "social" if person in host_away else "home"
        for sequence, (kind, start, end) in enumerate((("home", 0, 600), (middle, 600, 720), ("social", 720, 1440))):
            rows.append((person, "weekday", sequence, kind, start, end, home, "home_anchor", "test"))
    columns = "person_id day_type activity_sequence activity_kind start_minute end_minute place_id location_source"
    pl.DataFrame(rows, schema=[*columns.split(), "schedule_source"], orient="row").write_parquet(
        root / "daily_activities.parquet"
    )
    report = _assign_destinations(root, root, root / "supply.parquet", root / "assigned.parquet")
    assigned = pl.read_parquet(root / "assigned.parquet").filter(pl.col("person_id") == 1)
    return report, assigned.select("activity_kind", "place_id", "location_source").rows()


def test_visits_go_to_a_tied_household_and_public_social_stays_do_not(tmp_path: Path):
    report, stays = _visit_assignment(tmp_path / "work", [(5, 1)])

    assert stays == [
        ("home", 101, "home_anchor"),
        ("visit", 105, "tied_household"),
        ("social", -1, "sampled_destination"),
    ]
    assert report["visits"]["to_tied_household_with_host_at_home"] == 1
    assert report["acceptance"]["checks"]["visits_without_another_household"] == 0


def test_visits_prefer_a_tied_host_who_is_at_home(tmp_path: Path):
    ties = [(1, 2), (1, 3), (1, 4)]

    for at_home in (2, 3, 4):
        away = tuple({2, 3, 4} - {at_home})
        _, stays = _visit_assignment(tmp_path / "work", ties, host_away=away)
        assert stays[1] == ("visit", 100 + at_home, "tied_household")
    report, stays = _visit_assignment(tmp_path / "work", ties, host_away=(2, 3, 4))
    assert stays[1][2] == "tied_household"
    assert report["visits"]["to_tied_household_with_host_at_home"] == 0


@pytest.mark.parametrize("ties", [[], [(1, 6)]])
def test_visits_without_a_reachable_tie_use_a_nearby_household(tmp_path: Path, ties):
    report, stays = _visit_assignment(tmp_path / "work", ties)
    _, repeated = _visit_assignment(tmp_path / "work", ties)

    assert stays[1][1] in {102, 103, 104}
    assert stays[1][2] == "nearby_household"
    assert stays == repeated
    assert report["visits"]["to_nearby_household"] == 1


def _write_osm_outlines(path: Path) -> None:
    """Write an OSM extract in which every place is a closed way and none is a point."""
    nodes, ways = [], []

    def outline(x: float, y: float, size: float, tags: dict[str, str]) -> None:
        first = len(nodes) + 1
        for dx, dy in ((0, 0), (size, 0), (size, size), (0, size)):
            nodes.append(f'<node id="{len(nodes) + 1}" version="1" lon="{x + dx:.7f}" lat="{y + dy:.7f}"/>')
        refs = "".join(f'<nd ref="{ref}"/>' for ref in (*range(first, first + 4), first))
        text = "".join(f'<tag k="{key}" v="{value}"/>' for key, value in tags.items())
        ways.append(f'<way id="{len(ways) + 1}" version="1">{refs}{text}</way>')

    for x in (-105.8, -103.8, -101.8, -99.8):
        for index, tags in enumerate((
            {"shop": "supermarket"},
            {"amenity": "restaurant"},
            {"healthcare": "clinic"},
            {"leisure": "park"},
            {"amenity": "place_of_worship", "building": "church"},
            {"amenity": "bank"},
        )):
            outline(x + index * 0.01, 0.5, 0.001, tags)
    # A plain building with a cafe drawn inside it, about 1,200 by 1,100 metres and 11 by 11 metres.
    outline(-105.7, 0.2, 0.01, {"building": "yes"})
    outline(-105.698, 0.202, 0.0001, {"amenity": "cafe"})
    outline(-105.7, 0.6, 0.001, {"leisure": "swimming_pool"})
    outline(-105.7, 0.7, 0.001, {"leisure": "swimming_pool", "access": "private"})
    outline(-105.7, 0.8, 0.00005, {"leisure": "swimming_pool"})  # about 30 square metres
    path.write_text(
        '<?xml version="1.0"?><osm version="0.6" generator="test"><bounds minlat="0" minlon="-106" maxlat="1" maxlon="-99"/>'
        + "".join(nodes + ways)
        + "</osm>"
    )


def test_places_drawn_as_outlines_join_the_supply(tmp_path: Path):
    _write_counties(tmp_path / "counties.gpkg", west=-106)
    _write_osm_outlines(tmp_path / "extract.osm")

    report = extract_profile_osm_pois(
        tmp_path / "extract.osm",
        tmp_path / "counties.gpkg",
        _profile(),
        tmp_path / "pois.parquet",
        minimum_places_per_activity_kind=1,
    )
    pois = pl.read_parquet(tmp_path / "pois.parquet")

    # Six places in each of four CBSAs, a cafe, and a public pool; the private and tiny pools are out.
    assert pois.group_by("poi_category").len().sort("poi_category").rows() == [
        ("errand", 4),
        ("healthcare", 4),
        ("meal", 5),
        ("recreation", 5),
        ("shopping", 4),
        ("social", 4),
    ]
    assert pois["source_id"].sort().to_list() == sorted(f"osm:way:{way}" for way in (*range(1, 25), 26, 27))
    # Churches are buildings of about 12,300 square metres; the cafe is a 123 square metre unit.
    sizes = {row["source_id"]: (row["size_source"], row["base_capacity"]) for row in pois.iter_rows(named=True)}
    assert sizes["osm:way:5"] == ("own_building", 2000)  # the upper limit
    assert sizes["osm:way:26"] == ("inside_building", pytest.approx(20, abs=1))
    assert sizes["osm:way:27"] == ("outdoor", 125)
    assert sizes["osm:way:1"] == ("unknown", 75)
    assert report["excluded_features"] == 2


def test_venue_search_widens_until_there_is_a_choice(tmp_path: Path):
    people = 400
    pl.DataFrame({
        "sp_id": range(1, people + 1),
        "sp_hh_id": [1] * people,
        "home_cbsa_code": ["14540"] * people,
        "home_latitude": [40.01] * people,
        "home_longitude": [-105.01] * people,
    }).write_parquet(tmp_path / "persons.parquet")
    pl.DataFrame({"sp_id": [1], "sp_home_id": [101]}).write_parquet(tmp_path / "hh.parquet")
    pl.DataFrame(schema={"person_id_a": pl.Int64, "person_id_b": pl.Int64}).write_parquet(
        tmp_path / "social_networks.parquet"
    )
    # One venue in the home cell, enough others in the next cell, and one further away.
    near = MINIMUM_LOCAL_VENUES - 1
    latitudes = [40.01, *[40.06] * near, 40.11]
    pl.DataFrame({
        "place_id": [101, *range(-1, -near - 3, -1)],
        "activity_kind": ["home"] + ["social"] * (near + 2),
        "latitude": [40.01, *latitudes],
        "longitude": [-105.01] * (near + 3),
        "cbsa_code": ["14540"] * (near + 3),
        "supply_source": ["synthetic_home"] + ["openstreetmap_scenario_capacity"] * (near + 2),
        "base_capacity": [1] + [50] * (near + 2),
    }).write_parquet(tmp_path / "supply.parquet")
    pl.DataFrame({
        "person_id": range(1, people + 1),
        "day_type": ["weekday"] * people,
        "activity_sequence": [0] * people,
        "activity_kind": ["social"] * people,
        "start_minute": [0] * people,
        "end_minute": [1440] * people,
        "place_id": [101] * people,
        "location_source": ["home_anchor"] * people,
        "schedule_source": ["test"] * people,
    }).write_parquet(tmp_path / "daily_activities.parquet")

    _assign_destinations(tmp_path, tmp_path, tmp_path / "supply.parquet", tmp_path / "assigned.parquet")
    chosen = pl.read_parquet(tmp_path / "assigned.parquet")["place_id"].value_counts()

    assert set(chosen["place_id"]) == set(range(-1, -MINIMUM_LOCAL_VENUES - 1, -1))
    assert chosen["count"].max() < people / 4


def test_venues_are_measured_by_the_building_they_occupy():
    def square(x: float, size: float):
        return box(x, 0, x + size, size)

    buildings = gpd.GeoDataFrame(
        geometry=[square(0, 40), square(100, 30), square(210, 20), square(240, 10), square(400, 50)], crs="EPSG:26913"
    )
    rows = [
        ("own_building", square(0, 40), True, False, 1600.0),
        ("inside_building", Point(110, 10), False, False, 450.0),  # two shops share 900 square metres
        ("inside_building", Point(120, 20), False, False, 450.0),
        ("buildings_on_grounds", square(200, 100), False, False, 500.0),  # a campus with two buildings
        ("inside_building", box(405, 5, 415, 15), False, False, 100.0),  # a unit drawn inside a mall
        ("outdoor", square(600, 80), False, True, None),
        ("unknown", Point(900, 0), False, False, None),
    ]
    venues = gpd.GeoDataFrame(
        {"is_building": [row[2] for row in rows], "is_outdoor": [row[3] for row in rows]},
        geometry=[row[1] for row in rows],
        crs="EPSG:26913",
    )

    area, source = _measure_buildings(venues, buildings)

    assert source.tolist() == [row[0] for row in rows]
    assert [None if value != value else value for value in area] == [row[4] for row in rows]


def test_capacity_follows_building_size_within_bounds():
    assert _nominal_capacity("social", 1200.0) == 240
    assert _nominal_capacity("social", None) == 180
    assert _nominal_capacity("meal", 5.0) == 10
    assert _nominal_capacity("shopping", 500_000.0) == 2000


def test_larger_venues_draw_more_people(tmp_path: Path):
    people = 4000
    pl.DataFrame({
        "sp_id": range(1, people + 1),
        "sp_hh_id": [1] * people,
        "home_cbsa_code": ["14540"] * people,
        "home_latitude": [40.01] * people,
        "home_longitude": [-105.01] * people,
    }).write_parquet(tmp_path / "persons.parquet")
    pl.DataFrame({"sp_id": [1], "sp_home_id": [101]}).write_parquet(tmp_path / "hh.parquet")
    pl.DataFrame(schema={"person_id_a": pl.Int64, "person_id_b": pl.Int64}).write_parquet(
        tmp_path / "social_networks.parquet"
    )
    capacity = {-1: 700, -2: 200, -3: 100}
    pl.DataFrame({
        "place_id": [101, *capacity],
        "activity_kind": ["home"] + ["social"] * 3,
        "latitude": [40.01] * 4,
        "longitude": [-105.01] * 4,
        "cbsa_code": ["14540"] * 4,
        "supply_source": ["synthetic_home"] + ["openstreetmap_scenario_capacity"] * 3,
        "base_capacity": [1, *capacity.values()],
    }).write_parquet(tmp_path / "supply.parquet")
    pl.DataFrame({
        "person_id": range(1, people + 1),
        "day_type": ["weekday"] * people,
        "activity_sequence": [0] * people,
        "activity_kind": ["social"] * people,
        "start_minute": [0] * people,
        "end_minute": [1440] * people,
        "place_id": [101] * people,
        "location_source": ["home_anchor"] * people,
        "schedule_source": ["test"] * people,
    }).write_parquet(tmp_path / "daily_activities.parquet")

    _assign_destinations(tmp_path, tmp_path, tmp_path / "supply.parquet", tmp_path / "assigned.parquet")
    chosen = dict(pl.read_parquet(tmp_path / "assigned.parquet")["place_id"].value_counts().iter_rows())

    for place, size in capacity.items():
        assert chosen[place] / people == pytest.approx(size / 1000, abs=0.03)
