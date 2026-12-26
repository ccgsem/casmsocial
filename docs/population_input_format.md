# Population input format

This page defines the files a synthetic population must provide for casmsocial's
event-level schedule model,
`casmsocial.citysim.colorado_front_range_schedule_model.ColoradoFrontRangeScheduleModel`.
casmsocial owns the format because it reads the files. Anything that builds a
population can target it without importing casmsocial.

**Current version: 1.** The exact columns, types, keys and references are in
`casmsocial/input_formats/synthetic_population_v1.yaml`. Other casmsocial models
read similar tables but are not covered by this version.

## Tables

| Table | One row per | Columns |
| --- | --- | --- |
| `persons` | person | `sp_id`, `sp_hh_id`, and one nullable place column for each activity other than home, such as `sp_work_id` |
| `hh` | household | `sp_id`, `sp_home_id`, `hh_size` |
| `places` | place, including homes | `sp_id`, `rank`, `place_type`, `place_name`, `latitude`, `longitude` |
| `activities` | stay in a person's day | `sp_persons_id`, `activity_id`, `activity_sequence`, `starttime_min`, `endtime_min`, `sp_act_id` |
| `social_networks` | tie between two people | `person_id_a`, `person_id_b`, `network_kind`, optional `source_state` |

All five live in one DuckLake schema. The Colorado builder calls it
`colorado_front_range`; the run configuration names each table, so another name
works too.

Extra columns are allowed, but these names already mean something to casmsocial,
so don't use them for anything else: `rank`, `x`, `y`, `network` and
`minute_last_moved` in `persons`, `household_id` and `place_id` in `hh`, and
`tie_strength` in `social_networks`.

## Rules the column types don't show

- **Identifiers** are signed 64-bit integers and may be negative. Do not use 0
  for a place: casmsocial treats it as "no place".
- **Homes:** `persons.sp_hh_id` names a row in `hh`, and `hh.sp_home_id` names the
  place where that household lives. The two identifiers may be equal.
- **Schedules** cover one day, in minutes from 0 to 1440. A person's stays are in
  `activity_sequence` order, counted from 0, and do not overlap. A gap between
  two stays is travel. People whose household, home or schedule is missing are
  left out of the run, with an error in the log.
- **Destinations:** `activities.sp_act_id` decides where a stay happens, so one
  person can visit several places of the same kind. The place columns in
  `persons` must exist but don't affect stays that have a place, and in this
  format every stay has one.
- **Visits** to someone else's home are ordinary `social` stays whose
  `sp_act_id` is that home.
- **Ties** are undirected, with `person_id_a < person_id_b`, and each pair and
  `network_kind` appears once. See the
  [social-network input contract](social_networks.md).
- **Rank:** write 0 in `places.rank`. The partition table sets the real rank.

## Activity identifiers

| ID | Activity | ID | Activity |
| --- | --- | --- | --- |
| 0 | home | 6 | personal_care |
| 1 | work | 7 | social |
| 2 | school | 8 | recreation |
| 3 | daycare | 9 | healthcare |
| 4 | shopping | 10 | errand |
| 5 | meal | 11 | other |

## Partition table

A run on more than one rank also needs `partitions.<schema>_place_partitions`,
with `imputation` (1 unless the run sets another), `total_ranks`, `rank` and
`place_id`. It needs one row per place for each rank count you plan to use.

## Run configuration

`config/colorado_front_range_fixture.yaml` is a working example. These settings
connect a run to the tables:

| Setting | Value |
| --- | --- |
| `model.name` | the model named at the top of this page |
| `places.table`, `households.table`, `persons.table`, `activities.table`, `social_networks.table` | `<schema>.<table>` |
| `social_networks.enabled` | `true` to use the ties |
| `behavior.engine` | `schedule` |
| `partition.table` | empty, to use the name above |

The run finds the DuckLake through the `CASMSOCIAL_DUCKLAKE_PATH` environment
variable.

## Versions

A builder records the version it wrote as `casmsocial_input_version` in its
runtime manifest. casmsocial does not check that value yet.

- **Same version:** adding an optional column.
- **New version:** adding a required column, or renaming, removing, retyping or
  changing the meaning of a column or activity identifier. Add a new schema file
  rather than editing the old one.

`tests/test_population_input_format.py` runs a tiny made-up population in this
format on one and two ranks. The Colorado builder's tests check its output
against the same schema file.
