# Release Process

AbstractMusic releases are published through GitHub Actions. The workflow validates tests, package
builds, documentation, changelog content, and package version metadata before publishing.

## Version Source

The canonical package version is:

```text
src/abstractmusic/_version.py
```

`pyproject.toml` reads that value dynamically for packaging metadata. A release tag must use the
matching `v<version>` form.

## Local Preflight

Before triggering a release, run:

```bash
python -m pytest -q -m unit
python -m build
python -m twine check dist/*
mkdocs build --strict
```

When workflow files change, also run a workflow syntax checker such as `actionlint` if available.

## Documentation Files For The Release

Update these in the release change itself:

- `CHANGELOG.md`: a dated `## [<version>] - <YYYY-MM-DD>` section; fold `Unreleased` into it.
- `docs/README.md` and `mkdocs.yml` `nav`: list every page added or renamed.
- `llms.txt` and `llms-full.txt`: there is no generator for them. Edit both by hand from the
  updated docs: `llms.txt` is the curated link index, `llms-full.txt` the aggregated summary of each
  indexed document, in the same order, separated by `---`.
- `skills/abstractmusic/SKILL.md`: `metadata.package-version` and any recipe whose command, option
  or default changed.

## Rehearsal

Manual dispatch of `.github/workflows/release.yml` defaults to `publish=false`. This validates the
version, changelog, package build, and documentation build without creating a tag, publishing to
PyPI, creating a GitHub Release, or deploying docs.

## Publish

Publishing can be triggered by pushing a `v*.*.*` tag or by manual workflow dispatch with:

```text
version=<version>
publish=true
publish_confirmation=publish-abstractmusic-<version>
```

Publishing uses PyPI trusted publishing with the `pypi` environment. Documentation deployment uses
GitHub Pages with the `github-pages` environment.

## Repository Setup

The GitHub repository must have:

- PyPI trusted publisher configured for package `abstractmusic`, workflow
  `.github/workflows/release.yml`, and environment `pypi`
- GitHub Pages source set to GitHub Actions
- Optional environment protection rules for `pypi` and `github-pages`
