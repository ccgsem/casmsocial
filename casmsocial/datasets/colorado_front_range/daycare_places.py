"""Give children daycare places up to each site's listed enrollment.

The OSF population sends every child under five to the closest daycare, however small it is. Here
each site keeps children up to its enrollment, the others move to the closest site with a place
left, and children who find none within reach have no daycare.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0
# The source sends some rural children further than this, and they may stay; it limits moves only.
MAXIMUM_MOVE_KM = 15.0
# The OSF daycare and school ties form a Newman-Watts small world: a ring on which each child knows the two
# children on either side, and for each of those ties a 0.3 chance of one more elsewhere.
RING_REACH = 2
SHORTCUT_PROBABILITY = 0.3
SHORTCUT_SEED = 20260729


def positions(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Return points on the globe in kilometres, so that straight lines approximate distances."""
    lon, lat = np.radians(longitude), np.radians(latitude)
    return EARTH_RADIUS_KM * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def admit(wanted: np.ndarray, openings: np.ndarray) -> np.ndarray:
    """Return who gets in when children, in order of priority, each want one site (-1 for none)."""
    order = np.argsort(wanted, kind="stable")
    ordered = wanted[order]
    place_in_line = np.arange(len(ordered)) - np.searchsorted(ordered, ordered)
    admitted = np.zeros(len(wanted), dtype=bool)
    admitted[order] = (ordered >= 0) & (place_in_line < openings[ordered])
    return admitted


def assign_daycare_places(
    children: pl.DataFrame, sites: pl.DataFrame, *, maximum_move_km: float = MAXIMUM_MOVE_KM
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Return ``sp_id`` and ``place_id`` (null without a place) for every child, and a report.

    ``children`` has sp_id, sp_hh_id, sp_work_id, home_longitude, and home_latitude. ``sites`` has
    sp_id, longitude, latitude, and enrollment.
    """
    if sites["enrollment"].null_count() or (sites["enrollment"] < 0).any():
        raise ValueError("Every daycare must list its enrollment")
    # IDs are hashes, so this order is as good as random, and it keeps siblings together.
    children = children.sort("sp_hh_id", "sp_id")
    sites = sites.sort("sp_id")
    openings = sites["enrollment"].to_numpy().astype(np.int64).copy()
    site_ids = sites["sp_id"].to_numpy()
    site_positions = positions(sites["longitude"].to_numpy(), sites["latitude"].to_numpy())
    homes = positions(
        children["home_longitude"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
        children["home_latitude"].cast(pl.Float64).fill_null(np.nan).to_numpy(),
    )
    source = (
        children
        .select(pl.col("sp_work_id").alias("sp_id"))
        .join(sites.select("sp_id").with_row_index("site"), on="sp_id", how="left", maintain_order="left")["site"]
        .cast(pl.Int64)
        .fill_null(-1)
        .to_numpy()
    )

    assigned = np.where(admit(source, openings), source, -1)
    openings -= np.bincount(assigned[assigned >= 0], minlength=len(openings))
    stayed = int((assigned >= 0).sum())
    searching = np.flatnonzero((assigned < 0) & np.isfinite(homes).all(axis=1))
    # Each round either fills a site or places everyone who asked for it, so this ends.
    while len(searching) and (openings > 0).any():
        available = np.flatnonzero(openings > 0)
        distance, nearest = cKDTree(site_positions[available]).query(
            homes[searching], distance_upper_bound=maximum_move_km
        )
        reachable = np.isfinite(distance)
        searching = searching[reachable]
        wanted = available[nearest[reachable]]
        admitted = admit(wanted, openings)
        assigned[searching[admitted]] = wanted[admitted]
        openings -= np.bincount(wanted[admitted], minlength=len(openings))
        searching = searching[~admitted]

    placed = assigned >= 0
    result = children.select(
        "sp_id", pl.Series("place_id", np.where(placed, site_ids[assigned], 0)).replace(0, None).cast(pl.Int64)
    )
    return result, {
        "policy": "source_site_then_closest_open_site",
        "maximum_move_km": maximum_move_km,
        "children": children.height,
        "listed_enrollment": int(sites["enrollment"].sum()),
        "kept_at_source_site": stayed,
        "moved_to_another_site": int(placed.sum()) - stayed,
        "without_a_place": int((~placed).sum()),
        "places_left_open": int(openings.sum()),
    }


def site_ties(assignments: pl.DataFrame, network_kind: str, source_state: str) -> pl.DataFrame:
    """Build ties among the children at each daycare or school in the form the OSF networks use."""
    roster = assignments.filter(pl.col("place_id").is_not_null()).sort("place_id", "sp_id")
    people = roster["sp_id"].to_numpy()
    _, first, size = np.unique(roster["place_id"].to_numpy(), return_index=True, return_counts=True)
    start, count = np.repeat(first, size), np.repeat(size, size)
    seat = np.arange(len(people)) - start
    rng = np.random.default_rng(SHORTCUT_SEED)
    left, right = [], []
    for reach in range(1, RING_REACH + 1):
        left.append(people)
        right.append(people[start + (seat + reach) % count])
        # Shortcuts skip the ring neighbours. Groups too small for one already know each other.
        others = count - 2 * RING_REACH - 1
        chosen = (rng.random(len(people)) < SHORTCUT_PROBABILITY) & (others > 0)
        step = RING_REACH + 1 + rng.integers(0, np.maximum(others, 1))
        left.append(people[chosen])
        right.append(people[(start + (seat + step) % count)[chosen]])
    a, b = np.concatenate(left), np.concatenate(right)
    return (
        pl
        .DataFrame({"person_id_a": np.minimum(a, b), "person_id_b": np.maximum(a, b)})
        .filter(pl.col("person_id_a") != pl.col("person_id_b"))
        .unique()
        .sort("person_id_a", "person_id_b")
        .with_columns(pl.lit(network_kind).alias("network_kind"), pl.lit(source_state.upper()).alias("source_state"))
    )
