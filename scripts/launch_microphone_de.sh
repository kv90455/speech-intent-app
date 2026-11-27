#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Reuse microphone detection, environment activation, timing, and debug settings.
exec bash "$APP_DIR/scripts/launch_microphone.sh" --config "$APP_DIR/configs/default_de.yaml" "$@"