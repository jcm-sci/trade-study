# Documentation versions and reproducible examples

Choose documentation that matches the code you run. `dev` follows the current
default branch; `latest` selects the newest published stable documentation.
Numeric versions retain the source of their release and are not overwritten.
A release tag identifies code; a documentation build receipt additionally records
its tooling source and any explicit documentation-only correction.

Each deployed tree includes `documentation-build.json`. Keep that receipt,
the source commit, Python and dependency versions, command, precision/backend,
inputs and raw outputs when reproducing an example. Development commits can share
the same package version, so a version string alone is insufficient.

## Publishing and backfilling

The release workflow starts the Docs workflow on the default branch only after PyPI
publication succeeds. Manual backfills use the Docs workflow on the default branch with an
exact `v`-prefixed published tag. Deployment checks the release metadata, tag,
published GitHub release and PyPI distribution before creating the numeric tree.
An existing version is refused; development deployment cannot move `latest`.
Both deployment modes export the complete Mike tree through GitHub Pages
artifacts. The existing Pages hosting mode is retained.

The initial 0.8.0 and 0.9.0 backfills replace stale development banners in the
original tags' documentation. The 0.9.0 documentation citation also records the
version DOI minted after its source tag; the original tagged CFF is unchanged.
Build receipts name these documentation errata. API modules
and executable examples still come from the tag; no tag is rewritten. Further
corrections to an already deployed immutable version need an explicitly identified
erratum rather than a silent rebuild. Historical 0.8.0 source remains available
at its tag; its matching notebook recipe is retained in the serosurvey guide.

Existing unversioned HTML page URLs redirect to the selected release (or `dev`
until the first release tree is deployed). A page introduced after an older
release may not exist when switching to that older version; use its home page
and capability index rather than assuming the new interface was available.

## Read an example as a contract

The serosurvey and trial-evidence notebooks introduce a design question and its
tradeoffs. Continue to replication planning for uncertainty assumptions, then
[fidelity and complete costs](fidelity.md) for screening, frozen promotion and
independent validation. Experimental burden, such as assays or follow-up time,
is a design objective. Fitting, compilation, failures and execution are compute
costs; keep both quantities explicit.

A short executable control demonstrates its stated equations or invariants.
It does not establish application calibration or a universal resource budget.
Guides should state optional extras, output-path behavior and expected runtime
scope, and distinguish quick CI checks from expensive or hardware-specific banks.
