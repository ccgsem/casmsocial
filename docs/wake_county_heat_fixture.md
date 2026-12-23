# Wake County Heat Deployment Fixture

This runbook covers the minimum Wake County Heat dataset used to prove casmsocial
DuckLake deployments. The fixture lives at
`testdata/wake_county_heat_1000_households` and is the source of truth for both
local and production-style deployment tests.

## Scope

The fixture materializes these tables under the `wake_county_heat` schema:

| Table | Rows |
| --- | ---: |
| `persons_1000_households` | 2,223 |
| `hh_1000_households` | 1,000 |
| `activities_1000_households` | 5,264 |
| `places` | 380,396 |

The fixture contains synthetic population, household, activity, and place
records. It also contains coordinate/location fields.

## Data Approval Status

The project team reports that this 1,000-household sample was included in the
initial Public Release System (PRS) approval for casmsocial, PRS 26-1280, and the
manifest status is `approved_for_public_release`. The approval does not cover the
full Wake County population datasets. The approver and decision date are still to
be recorded in `manifest.yaml`.

## Home Places

A home activity (`activity_id` 0) must be at the `sp_home_id` of the person's
household, because the model starts people there. The loader rejects a fixture
where they differ. The July 2026 export had this mismatch for everyone; the
manifest's `corrections` entry records the repair.

## Fixture Package

The package layout is:

```text
testdata/wake_county_heat_1000_households/
  README.md
  manifest.yaml
  tables/
    activities_1000_households.parquet
    hh_1000_households.parquet
    persons_1000_households.parquet
    places.parquet
```

`manifest.yaml` records the schema, file paths, row counts, DuckDB-visible
columns, sizes, and SHA-256 checksums. The loader validates the manifest before
writing any DuckLake tables.

## Local DuckLake

Use this path to create or replace the four fixture tables in the local
DuckLake deployment under `data/datalakehouse`:

```bash
make wake-county-heat-materialize
```

`data/datalakehouse` is generated runtime state and is intentionally ignored by
Git. Rebuild it from the fixture instead of committing DuckLake metadata or
storage internals.

For a non-destructive check, write to a scratch ignored path:

```bash
uv run python scripts/materialize_wake_county_heat_fixture.py \
  --fixture-path testdata/wake_county_heat_1000_households \
  --ducklake-path data/datalakehouse_wake_county_heat_fixture_check
```

To validate the full local deployment path, including the shipped
`config/casmsocial.yaml` and a one-hour model smoke run, use:

```bash
make wake-county-heat
```

The validation rematerializes the fixture, runs the default config with a
one-hour override, and checks that the agent log contains 2,223 agents for one
tick. GitHub Actions runs this same target in the main CI workflow.

## Postgres Catalog And S3 Storage

Use this path to prove the production-style DuckLake deployment shape: Postgres
stores the DuckLake catalog and SeaweedFS provides S3-compatible object storage.

The Compose stack builds the casmsocial production image, starts Postgres and
SeaweedFS, creates the bucket, and runs the fixture loader. The Postgres and
SeaweedFS images are Docker Hardened Images (`dhi.io/postgres`,
`dhi.io/seaweedfs`), so log in to `dhi.io` once with your Docker Hub account
before the first run:

```bash
docker login dhi.io
```

```bash
make wake-county-heat-compose
```

`UV_INSECURE_HOST=download-r2.pytorch.org` is needed in environments whose
certificate store does not trust the PyTorch CPU wheel host. If your
environment trusts that host, omit the variable.

The expected loader output is:

```text
Materialized Wake County Heat fixture: target=postgres-s3 ... schema=wake_county_heat (persons_1000_households=2223, hh_1000_households=1000, activities_1000_households=5264, places=380396)
```

The loader redacts the Postgres password in its summary output.

Stop the stack after validation:

```bash
make wake-county-heat-compose-down
```

This removes containers and the network but preserves the named volumes:

```text
casmsocial-ducklake-fixture_ducklake-s3-data
casmsocial-ducklake-fixture_ducklake-s3-config
casmsocial-ducklake-fixture_ducklake-s3-tools
casmsocial-ducklake-fixture_ducklake-postgres16-data
```

Remove those volumes only when you no longer need to inspect the loaded
catalog/storage state:

```bash
docker volume rm \
  casmsocial-ducklake-fixture_ducklake-s3-data \
  casmsocial-ducklake-fixture_ducklake-s3-config \
  casmsocial-ducklake-fixture_ducklake-s3-tools \
  casmsocial-ducklake-fixture_ducklake-postgres16-data
```

Stacks from before the switch to `dhi.io/postgres` used
`casmsocial-ducklake-fixture_ducklake-postgres-data`, whose cluster belongs to
the official image's uid 999. The hardened image (uid 70) can't open it, so the
fixture now uses a new volume, and you can remove the old one. You can also
remove the old `ducklake-s3-data` volume, so S3 holds no files left over from
the old catalog.

## Environment Overrides

The Compose file has defaults suitable for local validation. Override these
when needed:

| Variable | Default |
| --- | --- |
| `CASMSOCIAL_DUCKLAKE_POSTGRES_DB` | `casmsocial_ducklake` |
| `CASMSOCIAL_DUCKLAKE_POSTGRES_USER` | `casmsocial` |
| `CASMSOCIAL_DUCKLAKE_POSTGRES_PASSWORD` | `casmsocial` |
| `CASMSOCIAL_DUCKLAKE_POSTGRES_PORT` | `55432` |
| `CASMSOCIAL_DUCKLAKE_POSTGRES_IMAGE` | `dhi.io/postgres:16@sha256:c7b1356f…` (pinned digest) |
| `CASMSOCIAL_DUCKLAKE_S3_BUCKET` | `casmsocial-ducklake` |
| `CASMSOCIAL_DUCKLAKE_S3_ACCESS_KEY_ID` | `casmsocial` |
| `CASMSOCIAL_DUCKLAKE_S3_SECRET_ACCESS_KEY` | `casmsocial-secret` |
| `CASMSOCIAL_DUCKLAKE_S3_REGION` | `us-east-1` |
| `CASMSOCIAL_DUCKLAKE_S3_API_PORT` | `59000` (the old `CASMSOCIAL_DUCKLAKE_MINIO_API_PORT` is still read when unset) |
| `CASMSOCIAL_DUCKLAKE_SEAWEEDFS_IMAGE` | `dhi.io/seaweedfs:4.48@sha256:cb6ec04e…` (pinned digest) |
| `CASMSOCIAL_DUCKLAKE_BUSYBOX_IMAGE` | `busybox:1.38.0-musl@sha256:80e38f9a…` (pinned digest; static, which the shell-less SeaweedFS image needs) |
| `CASMSOCIAL_DUCKLAKE_SEAWEEDFS_VOLUME_SIZE_LIMIT_MB` | `64` |

SeaweedFS has no web console, so there is no console port. The bucket is
private to the access key above; like the MinIO setup it replaced, the fixture
grants no anonymous access.

The stack follows casmdb's SeaweedFS layout (`casmdb/deploy`). The hardened
image has no shell, so a one-shot `ducklake-s3-prepare` job in the official
busybox image writes the S3 identity file, copies a static busybox into a
shared tools volume for the healthcheck and the bucket-init job, and hands the
image's non-root user (65532) a `/data/store` folder in the data volume, where
SeaweedFS keeps everything. (On a new volume's first mount, Podman resets the
owner of the volume's top level to match the image's root-owned `/data`, so a
subfolder is used.) The scripts are in
`docker/ducklake-fixture/seaweedfs/`. `CASMSOCIAL_DUCKLAKE_SEAWEEDFS_IMAGE` can
point at another image that runs `weed` as its entrypoint, such as casmdb's
pinned-source build or `chrislusf/seaweedfs:4.48` where Docker Hub policy
allows it.

The direct `postgres-s3` loader mode also accepts equivalent CLI options:

```bash
uv run python scripts/materialize_wake_county_heat_fixture.py \
  --target postgres-s3 \
  --fixture-path testdata/wake_county_heat_1000_households \
  --postgres-connection "host=ducklake-postgres port=5432 dbname=casmsocial_ducklake user=casmsocial password=casmsocial" \
  --s3-data-path s3://casmsocial-ducklake/wake_county_heat \
  --s3-endpoint ducklake-s3:9000 \
  --s3-access-key-id casmsocial \
  --s3-secret-access-key casmsocial-secret \
  --s3-region us-east-1 \
  --s3-url-style path \
  --no-s3-use-ssl
```

For containerized S3 storage, pass the endpoint as the Docker service name and port
without an `http://` prefix.

## Failure Triage

If fixture validation fails, inspect `manifest.yaml` first. The loader checks
checksums, row counts, and DuckDB-visible schemas before loading.

If Docker image build fails while downloading Torch, rerun with:

```bash
UV_INSECURE_HOST=download-r2.pytorch.org
```

The loader reads the fixture from a read-only mount of
`testdata/wake_county_heat_1000_households`; the image itself excludes
`testdata/`.

If uploads fail with HTTP 500, check the `ducklake-s3` log for "No writable
volumes and no free volumes left": SeaweedFS grows seven volumes at a time and
needs free disk for all of them (seven times
`CASMSOCIAL_DUCKLAKE_SEAWEEDFS_VOLUME_SIZE_LIMIT_MB`, plus a margin). If
SeaweedFS exits with "permission denied" under `/data/store`, check that
`ducklake-s3-prepare` completed.

If the loader cannot attach DuckLake, check that Postgres is healthy and that
the S3 init service (`ducklake-s3-init`) completed. The Compose command exits with the loader's
status, so a nonzero exit means the fixture was not fully loaded.
