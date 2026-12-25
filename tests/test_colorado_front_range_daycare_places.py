"""Tests for limiting Colorado daycares to their listed enrollment."""

from pathlib import Path

import polars as pl
import pytest

from casmsocial.datasets.colorado_front_range.daycare_places import assign_daycare_places, site_ties
from casmsocial.datasets.colorado_front_range.osf_tables import _limit_enrollment, _rebuild_ties

SCHOOLS = pl.DataFrame({
    "sp_id": [201, 202],
    "longitude": [-105.0, -105.0],
    "latitude": [40.0, 40.02],
    "enrollment": [1, 3],
    "youngest": [5, 5],
    "oldest": [11, 11],
})
SITES = pl.DataFrame({
    "sp_id": [101, 102, 103],
    "longitude": [-105.0, -105.0, -105.0],
    "latitude": [40.0, 40.05, 41.0],  # 102 is about 6 km from 101; 103 is over 100 km away
    "enrollment": [3, 2, 50],
})


def _children(count: int, site: int = 101) -> pl.DataFrame:
    return pl.DataFrame({
        "sp_id": range(1, count + 1),
        "sp_hh_id": [(child + 1) // 2 for child in range(1, count + 1)],  # pairs of siblings
        "sp_work_id": [site] * count,
        "home_longitude": [-105.0] * count,
        "home_latitude": [40.001] * count,
    })


def test_children_over_the_limit_fill_nearby_openings_and_the_rest_have_no_place():
    assignments, report = assign_daycare_places(_children(8), SITES)

    assert dict(assignments.sort("sp_id").iter_rows()) == {
        1: 101, 2: 101, 3: 101, 4: 102, 5: 102, 6: None, 7: None, 8: None
    }  # fmt: skip
    assert report["kept_at_source_site"] == 3
    assert report["moved_to_another_site"] == 2
    assert report["without_a_place"] == 3
    assert report["places_left_open"] == 50


def test_children_stay_put_when_there_is_room():
    assignments, report = assign_daycare_places(_children(8, site=103), SITES)

    # The site is far beyond the limit on moves, which does not apply to the source assignment.
    assert set(assignments["place_id"]) == {103}
    assert report["moved_to_another_site"] == 0


def test_children_with_an_unknown_site_or_home_are_handled():
    children = _children(2, site=999).with_columns(
        pl.when(pl.col("sp_id") == 2).then(None).otherwise("home_latitude").alias("home_latitude")
    )

    assignments, _ = assign_daycare_places(children, SITES)

    assert dict(assignments.iter_rows()) == {1: 101, 2: None}


def test_daycares_must_list_an_enrollment():
    sites = SITES.with_columns(pl.Series("enrollment", [3, None, 50]))

    with pytest.raises(ValueError, match="enrollment"):
        assign_daycare_places(_children(2), sites)


def test_daycare_ties_follow_the_source_network_form():
    roster = pl.DataFrame({
        "sp_id": range(1, 1008),
        "place_id": [1] * 1000 + [2] * 4 + [3] + [None] * 2,
    })

    ties = site_ties(roster, "daycare", "co")
    site = dict(roster.iter_rows())
    degree = pl.concat([ties["person_id_a"].alias("sp_id"), ties["person_id_b"].alias("sp_id")]).value_counts()

    assert all(site[a] == site[b] for a, b in ties.select("person_id_a", "person_id_b").iter_rows())
    assert (ties["person_id_a"] < ties["person_id_b"]).all()
    assert ties.unique().height == ties.height
    # Four children all know each other, one child knows nobody, and 1,000 average 4 x 1.3.
    assert ties.filter(pl.col("person_id_a").is_between(1001, 1004)).height == 6
    assert degree.filter(pl.col("sp_id") > 1004).is_empty()
    large = degree.filter(pl.col("sp_id") <= 1000)["count"]
    assert large.min() == 4
    assert large.mean() == pytest.approx(5.2, abs=0.1)
    assert site_ties(roster.sample(fraction=1, shuffle=True, seed=1), "daycare", "co").equals(ties)


def test_import_rewrites_children_and_only_the_ties_of_changed_sites(tmp_path: Path):
    persons, networks = tmp_path / "persons.parquet", tmp_path / "social_networks.parquet"
    pl.concat([
        _children(8).with_columns(pl.lit("daycare").alias("activity_assignment_kind")),
        pl.DataFrame({
            "sp_id": [20, 21, 30, 41, 42, 43],
            "sp_hh_id": [20, 21, 30, 41, 42, 43],
            "sp_work_id": [103, 103, 500, 201, 201, 201],
            "home_longitude": [-105.0] * 6,
            "home_latitude": [41.0] * 3 + [40.0] * 3,
            "activity_assignment_kind": ["daycare", "daycare", "work"] + ["school"] * 3,
        }),
    ]).with_columns(pl.when(pl.col("sp_id") > 40).then(8.0).otherwise(2.0).alias("age")).write_parquet(persons)
    ties = pl.DataFrame(
        [
            (1, 8, "daycare", "CO"),
            (1, 8, "household", "CO"),
            (20, 21, "daycare", "CO"),
            (8, 30, "work", "CO"),
            (41, 42, "school", "CO"),
        ],
        schema=["person_id_a", "person_id_b", "network_kind", "source_state"],
        orient="row",
    )
    ties.write_parquet(networks)

    changes, _ = _limit_enrollment(persons, SITES, SCHOOLS)
    report = _rebuild_ties(networks, "CO", changes)

    people = pl.read_parquet(persons)
    assert people["sp_id"].to_list() == [*range(1, 9), 20, 21, 30, 41, 42, 43]
    assert people["sp_work_id"].to_list() == [101, 101, 101, 102, 102, None, None, None, 103, 103, 500, 201, 202, 202]
    assert people["activity_assignment_kind"].to_list() == [
        *["daycare"] * 5,
        *[None] * 3,
        *["daycare"] * 2,
        "work",
        *["school"] * 3,
    ]
    assert sorted(pl.read_parquet(networks).select(ties.columns[:3]).iter_rows()) == [
        (1, 2, "daycare"),
        (1, 3, "daycare"),
        (1, 8, "household"),
        (2, 3, "daycare"),
        (4, 5, "daycare"),
        (8, 30, "work"),
        (20, 21, "daycare"),
        (42, 43, "school"),
    ]
    assert report == {
        "daycare": {"source_ties": 2, "ties": 5, "sites_with_rebuilt_ties": 2},
        "school": {"source_ties": 1, "ties": 1, "sites_with_rebuilt_ties": 2},
    }
