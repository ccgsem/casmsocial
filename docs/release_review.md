# Release review

CASMSocial separates automated release checks from organizational approval. A
passing CI run shows that the recorded policies and artifacts agree. It does not
approve a distribution.

The release artifacts are the code, wheel, source distribution, documentation
site and production container.

## Check the current state

```bash
uv run python -m scripts.verify_release_readiness --expect-status review_required
```

CI runs the same check. Until approvals are supplied, the expected result is
`review_required`, with machine controls `passed` and two missing approvals:

1. `container_dependency_license_review`: confirms review of the generated
   Python and production-container inventories, the machine-readable container
   policy, retained notices, and native-package review queue for the intended
   distribution.
2. `final_distribution_plan`: approves public release of the code and build
   artifacts.

A third approval, `contributor_authority`, covered code taken from a private
repository. That code was part of the Colorado Front Range population builder and
left with it.

## Record approvals

Approvals are release records, not repository defaults. Store the completed
attestation in the releasing organization's review system and pass an exported
YAML file to the command. Do not commit names or approvals merely to make the
gate pass.

```yaml
schema_version: 1
release_version: 3.0.0
approvals:
  - id: container_dependency_license_review
    decision: approved
    approved_by: Responsible reviewer
    approved_at: '2026-08-03T12:05:00-06:00'
    evidence: release-review/container-license-record
  - id: final_distribution_plan
    decision: approved
    approved_by: Release authority
    approved_at: '2026-08-03T12:10:00-06:00'
    evidence: release-review/final-distribution-record
```

Evaluate the record:

```bash
uv run python -m scripts.verify_release_readiness \
  --attestations /path/to/release-attestations.yaml \
  --expect-status ready
```

The result is `ready` only when every machine expectation matches the recorded
gates and every approval is present, explicit, unique, timestamped with a UTC
offset, and linked to evidence. Unknown, duplicate or malformed approvals are
rejected, and so is an attestation for a different release version.

The authoritative contract is `release/release_review_policy.yaml`. The container
evidence record should reference the CI-produced SPDX artifact, the passing
`verify_container_sbom.py` summary, the reviewed native-package decisions, and any
notice or source-availability actions the chosen distribution needs. The
background is in [dependency licensing](dependency_licensing.md).
