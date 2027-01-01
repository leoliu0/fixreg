# Publishing a release

One tag builds and publishes everything: the Stata `net install` tree (branch `gh-pages`), and a
GitHub Release with the Stata zip, 25 Python wheels (CPython 3.10–3.14 × Linux x86-64/aarch64,
macOS arm64/x86-64, Windows x64), the Python sdist, the R source tarball (Rust crates vendored)
and R binaries for macOS arm64/x86-64 and Windows. The Python files go to PyPI too. The workflow is
`.github/workflows/release.yml`.

## Every release

1. Replace the old version with the new one (e.g. 0.3.0 → 0.3.1) in every file that has it: the
   Cargo workspace version (Rust crates, Stata plugin, Python package), `r/fixreg/DESCRIPTION`,
   `r/fixreg/src/rust/Cargo.toml`, `local rf_version` and the `*! version` headers in `stata/`,
   the mock plugin and its test, `crates/fixreg-stata/PROTOCOL.md`, and the release URLs in
   `README.md`. List them with `git grep -lF 0.3.0 -- ':!*.lock' ':!bench'` and check each hit.
   Then refresh both lock files and check that every version string agrees:

   ```sh
   cargo update -w
   sh scripts/sync-core.sh && (cd r/fixreg/src/rust && cargo update -p fixreg -p fixreg-core)
   sh scripts/check-versions.sh v0.3.1
   ```

2. Commit, push `main`, and wait for CI (`.github/workflows/ci.yml`) to pass on all jobs.
   Optionally rehearse the release without publishing:
   `gh workflow run release.yml --ref main -f dry_run=true`.
3. Tag and push the tag:

   ```sh
   git tag -a v0.3.1 -m "fixreg 0.3.1"
   git push origin v0.3.1
   ```

   The `version` job fails the run early if the tag and any version string disagree.

## PyPI

Done on 2027-01-01: the PyPI project `fixreg` accepts uploads from this repository's `release.yml` in the
environment `pypi` (a "trusted publisher", set at <https://pypi.org/manage/project/fixreg/settings/publishing/>), and
the repository variable `PYPI_PUBLISH` is `true`. Without the variable the `pypi` job is skipped and the
rest of the release still runs. If only the upload failed, repeat it with `gh run rerun <run> --failed`.

## Once: enable r-universe

1. Create the public repository `leoliu0/leoliu0.r-universe.dev` containing `packages.json`:

   ```json
   [{"package": "fixreg", "url": "https://github.com/leoliu0/fixreg", "subdir": "r/fixreg", "branch": "*release"}]
   ```

   (`"branch": "*release"` builds the latest GitHub release; without it r-universe builds `main`.)
2. Install the r-universe GitHub app for that account:
   <https://github.com/apps/r-universe/installations/new>.

Builds appear within about an hour at <https://leoliu0.r-universe.dev>, after which R users can
`install.packages("fixreg", repos = c("https://leoliu0.r-universe.dev", "https://cloud.r-project.org"))`.
r-universe runs `r/fixreg/bootstrap.R` (copies the Rust core into the package) before building.
