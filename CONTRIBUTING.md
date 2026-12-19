# Contributing

Yap Studio is a Python project managed with uv. Use Python 3.11 or newer,
ffmpeg/ffprobe 6.1 or newer, and Node 22.19 or newer with npm. Install `espeak-ng`
for synthetic speech tests. See [Install](docs/install.md#requirements) for platform
requirements and [How it works](docs/how-it-works.md) for the project layout.

```console
uv sync --locked --extra asr --extra mcp
uv run yap-studio doctor
```

Scripts in `scripts/` need the project's environment. Run them with `uv run python scripts/<name>.py`.

PRs and main run lint, JavaScript tests, builds and the Python suite in ten macOS
shards. Release checks runs render, speech and helpers when matching paths changed
since each suite last passed on main; the nightly 07:17 UTC run checks all three.
To force all suites, dispatch Release checks with render, speech and helpers set to `full`.
Before merge, all required checks must pass and all review comments
must be resolved. A release tag needs green CI and Release checks on the tagged
commit, plus a clean workspace install that serves its home page.

Before opening a pull request, run the local gates:

```console
uv run ruff check src tests
uv run pytest -q -p no:cacheprovider -n 4 -m "not render"
node --test tests/js/*.mjs
```

If you change rendering, captions, graphics, timeline or assembly, also run:

```console
uv run yap-studio renderer install
YAP_STUDIO_RENDER_TESTS=1 uv run pytest -q -p no:cacheprovider -m render -n 4
```

For speech-engine changes, install the `asr` extra, cache the model with
`uv run yap-studio speech download`, and run the speech tests with
`YAP_STUDIO_ASR_TESTS=1 uv run pytest -q -p no:cacheprovider -m asr -n 4`.
Vision helper tests require macOS and Xcode command line tools. Tests that need
unavailable dependencies may skip; include those skips when reporting results.

The render suite stops before it starts when the disk holding the renderer has
less than 10 GB free (`YAP_STUDIO_TEST_MIN_FREE_GB` changes the limit, `0` turns
it off) or when the shared renderer is not installed. If the renderer disappears
during a run, the summary at the end says so. A sudden burst of render failures
that mention the renderer, GSAP or a missing module comes from that, not from the
tests: run `uv run yap-studio renderer install` and run the suite again.

After any change under `src/yap_studio/review/static/`, also run
`uv run pytest -q -p no:cacheprovider tests/test_review_js.py`. It checks the
rules every static page script must follow, such as no URL literals, and focused
tests don't catch those. When a script needs a fact such as how a phone
connected, send it from the saved record (for example its `via` field) instead
of working it out from a URL.

Code that depends on Mac hardware, such as VideoToolbox frame processing, must
find out whether the hardware works by running one tiny real operation through
the same code path. Never fall back to "supported" when the SDK can't say:
GitHub's macOS runners are virtual machines without that hardware, so a guessed
answer passes on every Apple silicon Mac and fails in CI. Tests for that code
skip when the helper honestly reports that it is unsupported, not when
`GITHUB_ACTIONS` is set. A `#if compiler(>=X)` branch for an older SDK doesn't
compile with a newer local toolchain, so check it in a scratch copy with the
condition forced (for example `compiler(>=99)`) before CI does.

Add a file named `changes/<short-slug>.<kind>.md`. Use lowercase letters, digits
and single hyphens for the slug. Choose feature, fix, performance, dependencies,
docs or tests for the kind. Write one or more one-line `- ` bullets. See
[change notes](changes/README.md) for an example. Don't edit CHANGELOG.md or the
version; they are set at release.

A daily workflow keeps one PR, on the `hyperframes-bump/latest` branch, that
pins the newest HyperFrames release. Each new release rebuilds that branch from
main, rewrites `changes/hyperframes.dependencies.md` for the new pin and closes
older bump PRs. The workflow starts CI and the full Release checks render suite on
its head. The PR is ready for review, so it can merge on the usual review gate.
It stays a draft only when a person has to look: a registry item changed or waits
for a test render, the upstream notes mention beats, or they could not be read. A commit pushed to
that branch stops the rebuilds until the PR is merged or closed.

The bump also re-reads every registry item at the new commit and refreshes
`src/yap_studio/hf_registry/triage.json`: each item's kind, whether Yap Studio could
use it as a card, title, caption look or helper, and why. New or changed items wait
for a test render. Run `uv run python scripts/triage_registry.py --stills DIR` on a
Mac to render them through the card adapter. It renders only pending items; `--all`
renders every usable item again. The triage never turns an item on.
Adding one to `catalog.json` with status `on` stays a person's call after review.

Releases are small and frequent, cut from a `release/vX.Y.Z` pull request whenever
main is green:

1. Branch `release/vX.Y.Z` from main once CI and Release checks have passed on
   main's latest commit.
2. Run `uv run python scripts/bump_version.py X.Y.Z`. It sets the version in
   pyproject.toml, uv.lock and the plugin and MCPB manifests. It moves the notes in
   `changes/` into the dated section under Features, Fixes, Performance,
   Dependencies, Docs and Tests and deletes those files. Notes still under
   Unreleased go first, as written.
3. In that section, add a one-line summary, sort any notes from Unreleased into
   their headings, and tidy. The Release workflow publishes this section as the
   release notes.
4. Merge the pull request once its checks pass and its review comments are resolved.
5. Run Release checks on the merge commit (`gh workflow run release-checks.yml
   --ref main`) or wait for the nightly run. When CI and Release checks pass on
   it, tag that commit and push the tag: `git tag vX.Y.Z <commit>` then
   `git push origin vX.Y.Z`.
6. The Release workflow builds the wheel, source archive, MCPB bundle and
   workspace zip, installs the zip in a clean folder and creates a draft release.
   Check its assets and notes, then publish it. Publishing the GitHub release also
   publishes its attached wheel and source archive to PyPI, without rebuilding them.

Before the first PyPI release, the owner must add a pending trusted publisher on
pypi.org under the account's Publishing page. Set the project name to `yap-studio`,
owner to `cathrynlavery`, repository to `yap-studio`, workflow file name to `pypi.yml`
and environment to `pypi`. The workflow uses that GitHub environment and OIDC;
no stored PyPI token is needed. See the [PyPI setup guide](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).

Code copied from another project, or written while reading it, stays credited in
NOTICE until a measured check shows it is gone. Never accept "rewritten clean"
without measuring it. Pair each function with its counterpart in the source at
the cited commit, count the identical and near-identical lines (a difflib ratio
of 0.8 or higher), and compare data lists such as folder or format lists on their
own. Lines that only repeat our public error fields and codes, standard library
calls or another program's error text are not copied code; list them in the
check. A real clean room has two sides. Someone who has read the source writes a
plain-language spec of the behaviour and interface, with no code and no
literals. Someone who has not read it implements the spec in an export of the
repository with the derived files and their history removed. A third person runs
the count again on the result. Release audits repeat the count for every file
whose history says it came from another project.

Use a patch version for fixes and small changes, a minor version when a release
adds features, and a major version when it breaks existing projects or styles.

Tests use synthetic speech and generated pictures. Keep fixtures synthetic and
do not commit real creator footage, transcripts or private taste files.

In the pull request, say what changed, how you checked it, and what remains.
Contributions use the project's Apache-2.0 license. Follow the
[code of conduct](CODE_OF_CONDUCT.md) and report vulnerabilities through the
[security policy](SECURITY.md).
