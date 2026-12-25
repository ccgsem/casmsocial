# Colorado Front Range data acquisition

CASMSocial ships the builder and source metadata, not the generated population
or identifier-bearing inputs. All commands below write beneath a local,
Git-ignored data directory.

## Inspect the source contract

```bash
casmsocial-data colorado sources
```

The inventory distinguishes two verification policies:

- `pinned_sha256`: the OSF population and education-site archives must match
  the checked-in byte count and SHA-256 digest.
- `record_sha256`: mutable or manually acquired inputs receive a local
  `*.provenance.json` sidecar recording their observed byte count and digest.

## Fetch automatic sources

Fetch one artifact at a time so a command cannot unexpectedly download every
large input:

```bash
casmsocial-data colorado fetch osf-colorado-population --data-dir data
casmsocial-data colorado fetch osf-colorado-education-sites --data-dir data
casmsocial-data colorado fetch census-2023-counties --data-dir data
casmsocial-data colorado fetch osm-geofabrik-colorado --data-dir data
```

Downloads use a temporary `.part` file. Checksum-pinned downloads use an HTTP
range request to resume when the server supports it; unpinned mutable downloads
restart so two source versions can never be spliced together. The final path is
replaced only after required size and checksum validation succeeds. Use
`--overwrite` to discard an existing partial download or replace an unverified
destination.

The Geofabrik URL is intentionally mutable. Its sidecar pins the resolved URL,
download time, size, and SHA-256 for the local run. Keep OpenStreetMap
attribution with derived work and review the ODbL distribution policy before
publishing any derived database.

## Register manual ATUS files

Download and extract the 2024 Respondent, Activity, and Roster files from the
[BLS ATUS page](https://www.bls.gov/tus/data/datafiles-2024.htm), placing them at:

```text
data/raw/atus/2024/atusresp_2024.dat
data/raw/atus/2024/atusact_2024.dat
data/raw/atus/2024/atusrost_2024.dat
```

Then record their local provenance:

```bash
casmsocial-data colorado record bls-atus-2024-respondents --data-dir data
casmsocial-data colorado record bls-atus-2024-activities --data-dir data
casmsocial-data colorado record bls-atus-2024-roster --data-dir data
```

## Verify staged inputs

```bash
casmsocial-data colorado verify osf-colorado-population --data-dir data
casmsocial-data colorado verify bls-atus-2024-roster --data-dir data
```

The command exits nonzero for a missing, unrecorded, or mismatched artifact.
Neither raw files nor provenance sidecars are included in release artifacts.

## Normalize the OSF archives

Install the optional geospatial builder dependencies and generate the four
canonical Colorado tables:

```bash
pip install 'casmsocial[data-builder]'
casmsocial-data colorado build-osf --data-dir data
```

The command requires both OSF archives to verify first, then writes
`places.parquet`, `hh.parquet`, `persons.parquet`, `social_networks.parquet`,
and `manifest.json` beneath
`data/local/osf-synthetic-population/source_state=CO/`. Social ties are
timeless potential household, school, daycare, and work relationships. The
source work network writes its first endpoint with the leading zero of the state
code and every other column without it, so person identifiers are compared
without leading zeros. Each tie is kept once. The manifest counts the mirrored
source rows (`duplicate_source_rows`) separately from ties that name a person
outside the archive (`excluded_unresolved_endpoint_rows`).

The source sends every child under five to the closest daycare, whatever its size,
which puts about three children in every listed place statewide. The import
therefore limits each daycare to the enrollment listed in the education-site
archive. Children over the limit move to the closest daycare with a place left,
up to 15 km from home, and the rest have no daycare and stay home on weekdays.
Siblings are placed together where possible. Which children get a place is
otherwise arbitrary: it does not depend on age, income, or whether the parents
work. Informal and home-based care may be missing from the listing, so the number
of children in care is probably too low. Wherever the children of a daycare
changed, its ties are rebuilt in the form the source uses: a ring on which each
child knows four others, plus a 0.3 chance of an extra tie for each ring tie. The
manifest reports the outcome under `daycare_places`.

Schools have the same problem, but every child aged 5 to 17 attends one and there
are 12% more children than listed places. All schools therefore start with 1.12
times their enrollment. Children over that limit move to the closest school with
room that takes their age, up to 10 km from home or as far as their source school.
Those who find none may use a school whose ages start or end one year off, because
the source sends ages 12 to 14 to middle schools only. The limit then rises for
all schools in steps of 0.1 until everyone has a school. A few small schools with
no alternative nearby stay far above their enrollment. School ties are rebuilt
like daycare ties, and the manifest reports the outcome under `school_places`.

Tables built under an earlier `tables_contract_version` are not reused. Rebuild
them with `build-all --overwrite`.

## Materialize the OSF DuckLake

After normalization, build the managed local catalog:

```bash
casmsocial-data colorado build-ducklake \
  --input-dir data/local/osf-synthetic-population \
  --catalog data/local/osf-synthetic-ducklake/metadata.ducklake \
  --data-path data/local/osf-synthetic-ducklake/files
```

Every `source_state=*` manifest and table hash is verified before loading. The
four schemas must agree across states. Acceptance requires complete household
and home-place references plus canonical, unique, endpoint-complete social
ties. Unresolved activity anchors are retained as a diagnostic because the OSF
source has known unresolved assignments.

The catalog is published only after acceptance passes. Repeating the command
with unchanged source manifests returns the accepted build as resumed. Changed
inputs or outputs require the explicit `--overwrite` option.

## Build a profile population

Select a supported geographic and population profile from the statewide lake:

```bash
casmsocial-data colorado build-population example-1k --data-dir data
casmsocial-data colorado build-population example-10k --data-dir data
casmsocial-data colorado build-population louisville --data-dir data
casmsocial-data colorado build-population north-corridor-full --data-dir data
```

The builder spatially assigns statewide home coordinates to the bundled 2023
county/CBSA boundary. Sample profiles reserve their configured minimum in each
CBSA, then fill remaining slots deterministically across CBSA, age-group, and
activity-assignment strata. Children under five form one stratum, with or without a
daycare place. Full profiles retain every resident whose home is
inside the selected CBSAs.

A profile can name a `home_municipality` to keep only the residents of one city.
The city limits come from the administrative boundary in the pinned OpenStreetMap
extract, and the build fails if any household is incomplete. The `louisville`
profile selects every household in Louisville. Use it for network studies: sample
profiles pick individuals and lose nearly all ties. Ties to people outside the
city are left out, which removes most work ties because most residents work
elsewhere. Residents keep workplaces and schools outside the city, but the
non-residents they would meet there are absent.

Each output contains `places`, `hh`, `persons`, and endpoint-complete
`social_networks` Parquet tables plus a manifest with input hashes, sampling
policy, CBSA coverage, and integrity checks. Known unresolved OSF activity
anchors remain diagnostic; schedule generation must fall them back to home.
Sample profiles also preserve one deterministic, household-preferred source
tie by swapping its missing endpoint for a non-seed resident in the same CBSA.
This keeps the exact population and CBSA counts while preventing an empty
induced network in runtime smoke examples.

The six-metro profile remains planned. It is rejected unless the operator uses
`--allow-planned`, and that override does not clear its routing and destination
coverage release blockers.

## Build weekday and weekend schedules

After recording and verifying all three official ATUS extracts, build the
profile's pre-routing schedule:

```bash
casmsocial-data colorado build-schedules example-1k --data-dir data
casmsocial-data colorado build-schedules example-10k --data-dir data
casmsocial-data colorado build-schedules north-corridor-full --data-dir data
```

The command stages the 2024 ATUS public-use extracts, normalizes each donor to
a contiguous day, assigns weighted weekday and weekend donors to adults of the
same age band, sex, and employment (people with a workplace count as employed),
and creates rule-based weekday school/daycare schedules for children.
Every person receives both day types and exactly one distinct weekday home.
ATUS travel intervals touching the 04:00 day boundary fall back to home because
the public diary does not identify a stationary endpoint outside the modeled
day; internal travel intervals remain explicit routing placeholders.

Each episode is placed by its ATUS location code (`TEWHERE`) first and by its
activity code second, so eating or working at home stays at home and lunch at the
workplace stays at work. A stay at someone else's home (`TEWHERE` 3) is a `visit`,
whatever the respondent did there. Worship, libraries, and other public social
stays are `social`. Leisure at an unnamed place counts as `social` only for
socializing and social events; films, museums, and shows are `recreation`, and
relaxing is `other`. ATUS does not collect a location for sleep and grooming;
those episodes stay where the respondent was until the next trip. Donors who spent
the whole day away from home are left out.

ATUS diaries run from 04:00 to 04:00 and the model clock starts at midnight. The
last four diary hours are therefore used as the first four hours of the same day,
and all schedule minutes count from midnight.

For groups of at least 200 people the build also rejects implausible weekdays:
too few or too many workers going to work, too few or too many place changes per
adult, adults away from home at 03:00, or workers absent at 10:00. The measured
values and bounds are in the manifest under `acceptance.plausibility`.

The accepted manifest hashes the profile population and ATUS inputs and records
donor fallback levels, coverage, continuity, interval, and place-reference
checks. Work, school, or daycare anchors missing from the profile's `places`
table fall back to home. Travel intervals remain explicit placeholders and
discretionary adult activities remain at home until the destination and routing
stage. These schedules are representative plans, not observed longitudinal
trajectories.

## Build and assign destination supply

Create the profile-bounded OSM supply after its population and schedules pass:

```bash
casmsocial-data colorado build-destinations example-1k --data-dir data
casmsocial-data colorado build-destinations example-10k --data-dir data
casmsocial-data colorado build-destinations north-corridor-full --data-dir data
```

The builder reads the verified Colorado Geofabrik extract directly, classifies
supported point and polygon features, and uses the verified 2023 Census county
polygons to assign each POI to an administrative CBSA. It rejects profiles that
do not meet the configured minimum supply for every discretionary activity kind
in every selected CBSA. The default breadth gate is 20 places per kind and CBSA;
the chosen value and observed coverage are recorded in the destination manifest.

Places drawn as outlines are read as well as points, since most churches, parks,
and large shops are outlines. Places tagged as private or for residents only, and
gardens and pools under 200 m², are left out.

Home and resolved work, school, and daycare anchors are combined with the OSM
supply. Discretionary destinations are selected independently for every event,
from the venues in the person's home grid cell. Where fewer than 10 are available,
the search widens one ring of cells at a time within the home CBSA. This
event-level contract deliberately permits one person to visit multiple places
for the same activity kind; person-level destination anchors are not created.
A `visit` goes to another household, not to a public venue. The host is a person
the visitor has a social tie with outside their own household, among those living
within 15 km. Hosts who are at home at the midpoint of the visit are preferred, and
the choice among them is deterministic for each event. A visitor without such a
tie goes to a household in their home grid cell, then in their CBSA, and never to
their own. The manifest counts both cases under `assignment.visits`. Hosts do not
change their own plans, so a visitor may find nobody at home. The 15 km limit and
the use of work and school ties as friendships are modelling assumptions. Sample
profiles keep few ties, so nearly all of their visits use the nearby household.

Travel placeholders are removed and stationary timing remains contiguous so
Step 10 can insert computed travel legs.

Within that search, people choose venues in proportion to their nominal size, so a
supermarket draws more of them than a corner shop. The size comes from the footprint
of the building the venue occupies: its own outline, its share of a building it is
inside, or the buildings on its grounds. The footprint is divided by a fixed area per
person for each kind (5 m² for social venues, 6 for shops and places to eat, 8 for
recreation, 15 for healthcare, 18 for errands) and kept between 10 and 2,000 people.
These areas are assumptions, not fire-code limits or measurements. Social venues are
mostly places of worship, so they are assumed to hold people more densely; a typical
one of 900 m² holds 180. Storeys are ignored because few buildings list
them. Parks, pitches, pools, and other outdoor places keep a fixed size, as do venues
without a building outline. The manifest counts each case under `extraction.sizes`.

OSM capacities are explicit scenario controls multiplied according to the
selected profile. They are not observed building capacities or occupancy.
Outputs remain local identifier-bearing OSM-derived simulation inputs and must
not be distributed by this workflow. Every successful destination build writes
`OPENSTREETMAP_ATTRIBUTION.md`, and the manifest hashes that notice alongside
the tables. Print the same bundled notice at any time with:

```bash
casmsocial-data colorado osm-attribution
```

A separately reviewed and explicitly implemented ODbL-compliant distribution
path is required before redistributing these derived tables or databases.
The planned six-metro profile additionally requires `--allow-planned` and
explicit positive `--capacity-multiplier` and
`--full-population-capacity-multiplier` values; these exploratory overrides do
not clear its release blockers.

## Route and build the CASMSocial runtime

Complete the local product after Step 9 passes:

```bash
casmsocial-data colorado build-runtime example-1k --data-dir data
casmsocial-data colorado build-runtime example-10k --data-dir data
casmsocial-data colorado build-runtime north-corridor-full --data-dir data
```

Routing uses the profile's straight-line speed and duration controls. A trip
that cannot fit before the next event retains the last reachable location and
records the original purpose instead of fabricating an unrealistically short
trip. Full builds use manifest-checked person partitions and resume completed
partitions from the `.building` directory after interruption.

The command rejects continuity, interval, place-type, or peak-capacity results
outside the profile limits. It then exports event-place-aware CASMSocial tables,
materializes them in a relocatable local DuckLake, and writes `casmsocial.yaml`.
Home stays and visits are left out of the capacity check, because the capacity of
a home is its number of residents. Visits are exported with the `social`
activity identifier; `sp_act_id` points to a place of type `home`. Each person's
`sp_hh_id` comes from the profile population, so a visit never changes a
person's household.
The accepted capacity can be many times a venue's nominal size, so the manifest
also reports the peak occupancy for each place kind, and how many places exceed
their nominal size, under `counts.venue_occupancy`.
Peak capacity is evaluated independently for weekday and weekend because these
are alternative daily plans, not simultaneous populations.
Run it from the runtime directory with:

```bash
CASMSOCIAL_DUCKLAKE_PATH=$PWD/ducklake \
mpirun -n 1 /path/to/casmsocial/.venv/bin/python -m casmsocial casmsocial.yaml
```

`activities.sp_act_id` remains authoritative. Person destination columns are
only deterministic compatibility fallbacks and do not collapse repeated
activity purposes to one venue.

## Verify the runtime

Run the profile's required MPI smoke and equivalence gates:

```bash
casmsocial-data colorado verify-runtime example-1k --data-dir data
casmsocial-data colorado verify-runtime example-10k --data-dir data
```

The verifier always disables person-level, behavior, and state-delta logs. It
retains only aggregate occupancy and interaction datasets, checks the expected
25 ticks for a 24-hour example, and requires active people, shared occupancy,
in-person interactions, and remote messages. Profiles requiring two-rank
verification compare aggregate interaction totals and peak occupancy exactly
against the single-rank run. Successful results are resumable by runtime
manifest hash.

## Build one profile end to end

After staging and verifying the source files, inspect the complete build plan
without writing any generated data:

```bash
casmsocial-data colorado build-all example-1k --data-dir data --plan
```

Then run every required stage in dependency order:

```bash
casmsocial-data colorado build-all example-1k --data-dir data
casmsocial-data colorado build-all example-10k --data-dir data
```

`build-all` does not download sources. If prerequisites are missing or have
unverified provenance, it exits before building and prints the action required
for every source. Accepted intermediate products are resumed using their
manifests. Profiles with runtime smoke gates also run the privacy-safe MPI
verification from the preceding section; use `--skip-runtime-verification`
only when intentionally deferring that acceptance step. A required but skipped
verification produces a `built_unverified` receipt rather than a passing one.

The command writes a compact receipt to
`data/local/colorado-front-range-builds/<profile>/manifest.json`. It records
the accepted manifest hash for each stage, the final runtime location, and the
local-only governance constraint. Repeating an unchanged build returns
`resumed: true`. Generated populations, OSM-derived destinations, DuckLake
files, runtimes, verification output, and receipts all remain local and must
not be committed or published.
