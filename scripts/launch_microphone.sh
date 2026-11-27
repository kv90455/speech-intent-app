#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYNEAT_ACTIVATE="${PYNEAT_ACTIVATE:-/home/sima/pyneat/bin/activate}"

if [[ ! -f "$PYNEAT_ACTIVATE" ]]; then
    printf 'Python environment activation file not found: %s\n' "$PYNEAT_ACTIVATE" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "$PYNEAT_ACTIVATE"

if ! command -v arecord >/dev/null 2>&1; then
    printf 'arecord is required for microphone capture but was not found on PATH.\n' >&2
    exit 1
fi

existing_app="$(pgrep -f '^python -m app --input microphone' || true)"
if [[ -n "$existing_app" ]]; then
    printf 'speech-intent-app is already running (PID %s) and may own the microphone.\n' "${existing_app%%$'\n'*}" >&2
    printf 'Stop that instance with Ctrl+C before launching another one.\n' >&2
    exit 1
fi

if [[ -n "${MIC_DEVICE:-}" ]]; then
    device="$MIC_DEVICE"
else
    capture_devices="$(arecord -l 2>&1 || true)"
    # Use ALSA's plug layer so devices that do not natively support mono 16 kHz
    # can still be converted to the format required by the app.
    device="$(printf '%s\n' "$capture_devices" \
        | sed -nE 's/^card ([0-9]+):.*device ([0-9]+):.*/plughw:\1,\2/p' \
        | sed -n '1p')"
    if [[ -z "$device" ]]; then
        printf 'No ALSA capture device was detected by arecord -l.\n' >&2
        printf '%s\n' "$capture_devices" >&2
        exit 1
    fi
fi

printf 'Launching speech-intent-app with microphone device %s\n' "$device" >&2
cd "$APP_DIR"
exec python -m app --input microphone --device "$device" --config "$APP_DIR/configs/default.yaml" --debug-level "${DEBUG_LEVEL:-1}" --show-timing "$@"