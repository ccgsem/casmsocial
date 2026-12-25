"""Spread children over schools in proportion to each school's listed enrollment.

The OSF population sends every child aged 5 to 17 to the closest school that takes their age,
however small it is. Everyone still goes to school here, but a full school passes children on to the
closest one with room. Listed places fall short of the number of children, so all schools start with
the same allowance above their enrollment, and it rises step by step until every child fits.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from casmsocial.datasets.colorado_front_range.daycare_places import admit, positions

# A child is not sent further than this, or than their source school if that is further away.
MAXIMUM_MOVE_KM = 10.0
ALLOWANCE_STEP = 0.1
# The source sends ages 12-14 to middle schools only, which have places for two in three of them.
# In reality many 14-year-olds are in high school and some 12-year-olds in elementary school.
AGE_SLACK = 1


def assign_school_places(
    children: pl.DataFrame, schools: pl.DataFrame, *, maximum_move_km: float = MAXIMUM_MOVE_KM
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Return ``sp_id`` and ``place_id`` for every child, and a report.

    ``children`` has sp_id, sp_hh_id, sp_work_id, age, home_longitude, and home_latitude.
    ``schools`` has sp_id, longitude, latitude, enrollment, youngest, and oldest.
    """
    if schools["enrollment"].null_count() or (schools["enrollment"] <= 0).any():
        raise ValueError("Every school must list its enrollment")
    # IDs are hashes, so this order is as good as random.
    children = children.sort("sp_hh_id", "sp_id")
    schools = schools.sort("sp_id")
    enrollment = schools["enrollment"].to_numpy().astype(np.int64)
    youngest, oldest = schools["youngest"].to_numpy(), schools["oldest"].to_numpy()
    sites = positions(schools["longitude"].to_numpy(), schools["latitude"].to_numpy())
    homes = positions(children["home_longitude"].to_numpy(), children["home_latitude"].to_numpy())
    ages = children["age"].to_numpy()
    source = (
        children
        .select(pl.col("sp_work_id").alias("sp_id"))
        .join(schools.select("sp_id").with_row_index("site"), on="sp_id", how="left", maintain_order="left")["site"]
        .cast(pl.Int64)
        .to_numpy()
    )
    if np.isnan(source.astype(float)).any() or not np.isfinite(homes).all():
        raise ValueError("Every school child needs a known school and home")
    source = source.astype(np.int64)
    # Their own school is always within reach, so it can take them in the end.
    if ((ages < youngest[source]) | (ages > oldest[source])).any():
        raise ValueError("Every school child needs a source school that takes their age")
    reach = np.maximum(maximum_move_km, np.linalg.norm(homes - sites[source], axis=1) + 1e-6)

    allowance = max(1.0, len(source) / max(1, int(enrollment.sum())))
    first_allowance = allowance
    limit = np.ceil(enrollment * allowance).astype(np.int64)
    assigned = np.where(admit(source, limit), source, -1)
    while (assigned < 0).any():
        openings = limit - np.bincount(assigned[assigned >= 0], minlength=len(limit))
        for slack in (0, AGE_SLACK):
            searching = np.flatnonzero(assigned < 0)
            # Each round either fills a school or places everyone who asked for it, so this ends.
            while len(searching):
                wanted = np.full(len(searching), -1, dtype=np.int64)
                for age in np.unique(ages[searching]):
                    pupils = np.flatnonzero(ages[searching] == age)
                    takes_age = (youngest - slack <= age) & (oldest + slack >= age)
                    available = np.flatnonzero((openings > 0) & takes_age)
                    if len(available):
                        distance, nearest = cKDTree(sites[available]).query(homes[searching[pupils]])
                        near = distance <= reach[searching[pupils]]
                        wanted[pupils[near]] = available[nearest[near]]
                admitted = admit(wanted, openings)
                assigned[searching[admitted]] = wanted[admitted]
                openings -= np.bincount(wanted[admitted], minlength=len(openings))
                searching = searching[(wanted >= 0) & ~admitted]
        allowance += ALLOWANCE_STEP
        limit = np.ceil(enrollment * allowance).astype(np.int64)

    share = np.bincount(assigned, minlength=len(enrollment)) / enrollment
    return children.select("sp_id", pl.Series("place_id", schools["sp_id"].to_numpy()[assigned])), {
        "policy": "source_school_then_closest_open_school_with_rising_allowance",
        "maximum_move_km": maximum_move_km,
        "children": children.height,
        "listed_enrollment": int(enrollment.sum()),
        "first_allowance": round(first_allowance, 4),
        "kept_at_source_school": int((assigned == source).sum()),
        "moved_to_another_school": int((assigned != source).sum()),
        "outside_listed_ages": int(((ages < youngest[assigned]) | (ages > oldest[assigned])).sum()),
        "largest_share_of_enrollment": round(float(share.max(initial=0)), 4),
        "schools_over_first_allowance": int((share > first_allowance + 1 / enrollment).sum()),
    }
