# Security Policy

## Reporting vulnerabilities

Report security issues privately. Do not open public GitHub issues for undisclosed
vulnerabilities.

- Organization policy:
  [CaptorAB SECURITY.md](https://github.com/CaptorAB/.github/blob/master/SECURITY.md)
- This repository: use
  [GitHub private vulnerability reporting](https://github.com/CaptorAB/openseries/security/advisories/new)
  when enabled, or contact the maintainers listed on PyPI.

## Supply chain controls in this repository

- **PyPI publishing** uses
  [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC from GitHub
  Actions), not long-lived API tokens in CI.
- **CI workflows** use hash-pinned actions, default read-only `contents`, and
  [zizmor](https://github.com/woodruffw/zizmor) audits.
- **Dependencies** are locked in `uv.lock`; CI runs `uv sync --locked` and
  supply-chain scans (`supply-chain.yml`) on pull requests that change lockfiles
  and on a weekly schedule.
- **Releases** build from the signed git tag, record `SHA256SUMS` for artifacts,
  and verify checksums before publish.
- **`pull_request_target` is not used**; PR CI runs on `pull_request` with
  read-only defaults and fork guards on cache restore and issue creation.
- **Validation workflows** (`tests.yml`, `supply-chain.yml`, `zizmor.yml`,
  `codeql.yml`) run on pull requests, not again on merge to `master`. Path
  filters skip heavy steps when the PR does not touch relevant files, while the
  jobs still report success so required checks are not left pending.
- **CodeQL** full analysis runs on pull requests that change Python sources and
  on a weekly schedule; it is not repeated on every push to `master`.
- **zizmor** audits run on pull requests that change `.github/` and on a weekly
  schedule, which keeps the code scanning results for `master` up to date.
- **Documentation** is published at
  [openseries.readthedocs.io](https://openseries.readthedocs.io/) (the URL in
  PyPI and conda-forge metadata) and also deployed to GitHub Pages by
  `docs.yml`. Pull requests build docs without deploying Pages.
- **Release tagging** is isolated in a reusable workflow (`release-tag.yml`);
  build and PyPI publish run in `deploy.yml` because PyPI Trusted Publishing
  does not support reusable workflows. `deploy.yml` is the only manual entry
  point and requires the `master` branch.
- **Runners** are GitHub-hosted (`ubuntu-latest`, `windows-latest`,
  `macos-latest`); each job gets a fresh ephemeral VM with no persistent state.
- **OIDC** (`id-token: write`) is granted only on GitHub Pages and PyPI publish
  jobs; all other workflows omit it.

## Organization and repository settings checklist

These settings require org/repo admin access and cannot be enforced from workflow
YAML alone:

1. **Actions → General → Workflow permissions**: set default to *Read repository
   contents and packages permissions* (read-only).
2. **Actions → General → Fork pull request workflows**: require approval for
   outside collaborators (or all first-time contributors) before running
   workflows from forks.
3. **Environments** (`release`, `testpypi`, `pypi`, `github-pages`, `codecov`):
   - Required reviewers before deployment
   - Restrict deployment branches to `master`
   - Do not expose secrets to fork PR workflows
   - `codecov` is used only by `codecov.yml` on `master` (not PR tests or
     `deploy.yml`)
4. **Branch protection on `master`**:
   - Require status checks from `tests.yml`, `supply-chain.yml`, and
     `zizmor.yml` before merge. Do not require the Read the Docs PR check.
     CodeQL may remain required; the `codeql.yml` job no-ops on PRs that do
     not change Python sources.
   - Require review for changes under `.github/workflows/`
   - Keep the Read the Docs GitHub integration so `latest` still builds; turn
     off **Build pull requests** in the RTD project so PRs are not double-built.
5. **Dependabot**: keep weekly updates with cooldown enabled (see
   `.github/dependabot.yml`).
6. **Audit log**: periodically review GitHub audit log for workflow or secret
   changes, especially around releases.

## Maintainer release checklist

1. Confirm GitHub environment protection on `release`, `testpypi`, and `pypi`
   (required reviewers).
2. Run `make audit` locally after dependency changes.
3. Run deploy workflow only from `master` with an intentional version bump in
   `pyproject.toml`.
4. After PyPI publish, verify the new version on
   [pypi.org/project/openseries](https://pypi.org/project/openseries/) and update
   conda-forge feedstock from that sdist.

## Incident response (unauthorized release)

1. **Stop**: Disable compromised workflows or revoke PyPI Trusted Publishers; do
   not publish further versions.
2. **PyPI**: Yank malicious versions; rotate/remove API tokens if any exist on the
   account.
3. **GitHub**: Rotate `GPG_PRIVATE_KEY`, `CODECOV_TOKEN`, and review audit log for
   workflow or secret changes.
4. **Notify**: GitHub Security Advisory + user-facing release/issue explaining
   affected versions and remediation.
5. **Conda-forge**: Request feedstock repodata/outdated markers for affected builds.

## Verifying installs

- Prefer installing a specific version: `pip install openseries==<version>`.
- Compare PyPI artifacts to the signed git tag and `SHA256SUMS` from the GitHub
  Actions release workflow when investigating tampering.
