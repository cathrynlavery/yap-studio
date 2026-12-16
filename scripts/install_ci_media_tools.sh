#!/bin/sh
# Install the media and speech tools the macOS CI runners test with.
#
# ffmpeg is pinned to the Homebrew 9.0.2_1 bottle. Render pixel baselines, audio timings and
# the speech fixtures were recorded with that build, and hosted runner images upgrade ffmpeg
# on their own schedule (9.1 changed colour output, picture overlays and audio timings, and
# stalled some filter graphs). x265 is pinned from the same commit because the ffmpeg bottle
# links its exact library (libx265.217); runner images from 20261215 resolve x265 4.4, which
# ffmpeg 9.0.2 cannot load. Move the pins on purpose: update FORMULA_COMMIT, both SHA256 values
# and EXPECTED_VERSION together, then refresh any baselines the new build changes.
set -eu

FORMULA_COMMIT=e1b76dede00f5b34ee6488722499c7de7964daf1
FORMULA_SHA256=1f3e7264a319af3096a9487b6847cf8dc1f888c7798a66b5f91bde1459a7a421
X265_FORMULA_SHA256=f34703d7f7cb05d2374b19565b076c8b3d9a6968ccfab406905e435829662ed6
EXPECTED_VERSION=9.0.2
PIN_TAP=yap-ci/pins

# Retry once: bottle downloads occasionally fail on hosted runners.
retry() {
  "$@" || { sleep 20; "$@"; }
}

export HOMEBREW_NO_AUTO_UPDATE=1
export HOMEBREW_NO_INSTALL_UPGRADE=1
export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1

# Runner images may ship a newer ffmpeg or x265 already; remove them so the pinned builds are linked.
for name in ffmpeg x265; do
  if brew list --formula --versions "$name" >/dev/null 2>&1; then
    brew uninstall --formula --ignore-dependencies "$name"
  fi
done

if ! brew tap | grep -qx "$PIN_TAP"; then
  brew tap-new --no-git "$PIN_TAP" >/dev/null
fi
formulae="$(brew --repository "$PIN_TAP")/Formula"
retry curl -fsSL --retry 3 -o "$formulae/ffmpeg.rb" \
  "https://raw.githubusercontent.com/Homebrew/homebrew-core/$FORMULA_COMMIT/Formula/f/ffmpeg.rb"
retry curl -fsSL --retry 3 -o "$formulae/x265.rb" \
  "https://raw.githubusercontent.com/Homebrew/homebrew-core/$FORMULA_COMMIT/Formula/x/x265.rb"
echo "$FORMULA_SHA256  $formulae/ffmpeg.rb" | shasum -a 256 -c -
echo "$X265_FORMULA_SHA256  $formulae/x265.rb" | shasum -a 256 -c -
# The formulae now live outside homebrew/core, so point their bottles at the core bottle registry
# and make ffmpeg depend on the pinned x265. The bottle checksums still verify the downloads.
python3 - "$formulae" "$PIN_TAP" <<'EOF'
import sys
from pathlib import Path

folder, tap = Path(sys.argv[1]), sys.argv[2]
marker = "  bottle do\n"
for name in ("ffmpeg", "x265"):
    path = folder / f"{name}.rb"
    text = path.read_text()
    if text.count(marker) != 1:
        raise SystemExit(f"expected exactly one bottle block in the pinned {name} formula")
    text = text.replace(marker, marker + '    root_url "https://ghcr.io/v2/homebrew/core"\n')
    if name == "ffmpeg":
        dep = '  depends_on "x265"\n'
        if text.count(dep) != 1:
            raise SystemExit("expected exactly one x265 dependency in the pinned ffmpeg formula")
        text = text.replace(dep, f'  depends_on "{tap}/x265"\n')
    path.write_text(text)
EOF

# Homebrew trusts only formulae named on the install line, so trust the verified x265 dependency.
brew trust --formula "$PIN_TAP/x265"
retry brew install --formula "$PIN_TAP/ffmpeg" espeak-ng

found="$(ffmpeg -version | head -n 1)"
echo "$found"
case "$found" in
  "ffmpeg version $EXPECTED_VERSION "*) ;;
  *)
    echo "Expected ffmpeg $EXPECTED_VERSION on PATH, found: $found" >&2
    exit 1
    ;;
esac
