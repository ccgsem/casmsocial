"""Tests for spreading Colorado children over schools by listed enrollment."""

import polars as pl
import pytest

from casmsocial.datasets.colorado_front_range.school_places import assign_school_places


def _schools(rows: list[tuple[int, float, int, int, int]]) -> pl.DataFrame:
    """Rows are ID, latitude, enrollment, and the youngest and oldest age."""
    return pl.DataFrame(
        rows, schema=["sp_id", "latitude", "enrollment", "youngest", "oldest"], orient="row"
    ).with_columns(pl.lit(-105.0).alias("longitude"))


def _children(count: int, *, age: float = 8.0, school: int = 1, latitude: float = 40.0) -> pl.DataFrame:
    return pl.DataFrame({
        "sp_id": range(1, count + 1),
        "sp_hh_id": range(1, count + 1),
        "sp_work_id": [school] * count,
        "age": [age] * count,
        "home_longitude": [-105.0] * count,
        "home_latitude": [latitude] * count,
    })


def _sizes(assignments: pl.DataFrame) -> dict[int, int]:
    return dict(assignments.group_by("place_id").len().iter_rows())


def test_children_over_the_limit_move_to_the_closest_school_that_takes_their_age():
    schools = _schools([(1, 40.0, 10, 5, 11), (2, 40.01, 50, 15, 17), (3, 40.03, 30, 5, 11), (4, 40.05, 30, 5, 11)])

    assignments, report = assign_school_places(_children(25), schools)

    assert _sizes(assignments) == {1: 10, 3: 15}
    assert report["kept_at_source_school"] == 10
    assert report["moved_to_another_school"] == 15
    assert report["outside_listed_ages"] == 0


def test_every_child_attends_when_there_are_too_few_places():
    schools = _schools([(1, 40.0, 10, 5, 11), (2, 40.03, 30, 5, 11)])

    assignments, report = assign_school_places(_children(60), schools)

    # Both schools take 1.5 times their enrollment.
    assert _sizes(assignments) == {1: 15, 2: 45}
    assert report["first_allowance"] == 1.5


def test_children_one_year_outside_the_listed_ages_go_where_there_is_room():
    schools = _schools([(1, 40.0, 10, 12, 14), (2, 40.01, 100, 15, 17)])

    older, report = assign_school_places(_children(30, age=14.0), schools)
    younger, _ = assign_school_places(_children(30, age=13.0), schools)

    assert _sizes(older) == {1: 10, 2: 20}
    assert report["outside_listed_ages"] == 20
    # At 13 only the middle school will do, so it has to take them all.
    assert _sizes(younger) == {1: 30}


def test_children_are_not_sent_too_far_but_keep_a_distant_source_school():
    schools = _schools([(1, 40.0, 10, 5, 11), (2, 40.5, 100, 5, 11)])  # 55 km apart

    near, _ = assign_school_places(_children(30), schools)
    remote, _ = assign_school_places(_children(5, latitude=40.2), schools)

    assert _sizes(near) == {1: 30}
    assert _sizes(remote) == {1: 5}


def test_unusable_schools_and_children_are_rejected():
    schools = _schools([(1, 40.0, 10, 5, 11)])

    with pytest.raises(ValueError, match="enrollment"):
        assign_school_places(_children(1), schools.with_columns(pl.lit(0).alias("enrollment")))
    with pytest.raises(ValueError, match="known school"):
        assign_school_places(_children(1, school=9), schools)
    with pytest.raises(ValueError, match="takes their age"):
        assign_school_places(_children(1, age=16.0), schools)
