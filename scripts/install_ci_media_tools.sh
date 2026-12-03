#!/bin/sh
# Install the media and speech tools the macOS CI runners test with.
#
# ffmpeg is pinned to the Homebrew 9.0.2_1 bottle. Render pixel baselines, audio timings and
# the speech fixtures were recorded with that build, and hosted runner images upgrade ffmpeg
# on their own schedule (9.1 changed colour output, picture overlays and audio timings, and
# stalled some filter graphs). Move the pin on purpose: update FORMULA_COMMIT, FORMULA_SHA256
# and EXPECTED_VERSION together, then refresh any baselines the new build changes.
set -eu

FORMULA_COMMIT=e1b76dede00f5b34ee6488722499c7de7964daf1
FORMULA_SHA256=1f3e7264a319af3096a9487b6847cf8dc1f888c7798a66b5f91bde1459a7a421
EXPECTED_VERSION=9.0.2
PIN_TAP=yap-ci/pins

# Retry once: bottle downloads occasionally fail on hosted runners.
retry() {
  "$@" || { sleep 20; "$@"; }
}

export HOMEBREW_NO_AUTO_UPDATE=1
export HOMEBREW_NO_INSTALL_UPGRADE=1
export HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK=1

# Runner images may ship a newer ffmpeg already; remove it so the pinned build is the one linked.
if brew list --formula --versions ffmpeg >/dev/null 2>&1; then
  brew uninstall --formula --ignore-dependencies ffmpeg
fi

if ! brew tap | grep -qx "$PIN_TAP"; then
  brew tap-new --no-git "$PIN_TAP" >/dev/null
fi
formula="$(brew --repository "$PIN_TAP")/Formula/ffmpeg.rb"
retry curl -fsSL --retry 3 -o "$formula" \
  "https://raw.githubusercontent.com/Homebrew/homebrew-core/$FORMULA_COMMIT/Formula/f/ffmpeg.rb"
echo "$FORMULA_SHA256  $formula" | shasum -a 256 -c -
# The formula now lives outside homebrew/core, so point its bottle at the core bottle registry.
# The bottle checksums inside the formula still verify the download.
python3 - "$formula" <<'EOF'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
marker = "  bottle do\n"
if text.count(marker) != 1:
    raise SystemExit("expected exactly one bottle block in the pinned ffmpeg formula")
path.write_text(text.replace(marker, marker + '    root_url "https://ghcr.io/v2/homebrew/core"\n'))
EOF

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
