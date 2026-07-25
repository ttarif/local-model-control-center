#!/usr/bin/env bash
set -euo pipefail

readonly MANAGED_MARKER="# Managed by Local Model Control Center."
readonly SERVICE_NAME="local-model-server.service"
readonly DESKTOP_NAME="local-model-control-center.desktop"
TMP_FILES=()

cleanup() {
  local path
  for path in "${TMP_FILES[@]:-}"; do
    [[ -n "$path" ]] && rm -f -- "$path"
  done
  return 0
}
trap cleanup EXIT

usage() {
  cat <<'EOF'
Usage: ./uninstall.sh

Stops and removes only the managed per-user service and desktop entry.
Settings, the project, model weights, and the OpenVINO runtime are preserved.
EOF
}

die() {
  printf 'uninstall: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"
}

render_template() {
  local source=$1 destination=$2 line
  : >"$destination"
  while IFS= read -r line || [[ -n "$line" ]]; do
    line=${line//@PROJECT_DIR@/$PROJECT_DIR}
    printf '%s\n' "$line" >>"$destination"
  done <"$source"
}

make_legacy_service() {
  local source=$1 destination=$2 line first=1
  : >"$destination"
  while IFS= read -r line || [[ -n "$line" ]]; do
    if (( first )); then
      first=0
      [[ "$line" == "$MANAGED_MARKER" ]] || die "service template is missing its ownership marker"
      continue
    fi
    printf '%s\n' "$line" >>"$destination"
  done <"$source"
}

is_managed() {
  local destination=$1 rendered=$2 legacy=${3:-}
  [[ -L "$destination" ]] && return 1
  grep -Fqx -- "$MANAGED_MARKER" "$destination" && return 0
  cmp -s -- "$destination" "$rendered" && return 0
  [[ -n "$legacy" ]] && cmp -s -- "$destination" "$legacy" && return 0
  return 1
}

[[ $# -eq 0 ]] || {
  case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    *) die "this script accepts no options" ;;
  esac
}

(( EUID != 0 )) || die "run this uninstaller as the desktop user, not root"
[[ "$HOME" == /* ]] || die "HOME must be an absolute path"

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
readonly PROJECT_DIR
readonly EXPECTED_PROJECT_DIR="$HOME/Projects/local-model-control-center"
[[ "$PROJECT_DIR" == "$EXPECTED_PROJECT_DIR" ]] || \
  die "project must remain at $EXPECTED_PROJECT_DIR (found $PROJECT_DIR)"

require_command cmp
require_command grep
require_command mktemp
require_command systemctl
systemctl --user show-environment >/dev/null 2>&1 || die "the user systemd manager is unavailable"

readonly SYSTEMD_DIR="$HOME/.config/systemd/user"
readonly APPLICATIONS_DIR="$HOME/.local/share/applications"
readonly SERVICE_PATH="$SYSTEMD_DIR/$SERVICE_NAME"
readonly DESKTOP_PATH="$APPLICATIONS_DIR/$DESKTOP_NAME"
readonly SETTINGS_PATH="$HOME/.config/local-model-control/settings.json"

for install_path_component in \
  "$HOME/.config" \
  "$HOME/.config/systemd" \
  "$SYSTEMD_DIR" \
  "$HOME/.local" \
  "$HOME/.local/share" \
  "$APPLICATIONS_DIR"; do
  [[ ! -L "$install_path_component" ]] || die "refusing to uninstall through symlink: $install_path_component"
done

rendered_service=$(mktemp)
rendered_desktop=$(mktemp)
legacy_service=$(mktemp)
TMP_FILES+=("$rendered_service" "$rendered_desktop" "$legacy_service")
render_template "$PROJECT_DIR/packaging/$SERVICE_NAME.in" "$rendered_service"
render_template "$PROJECT_DIR/packaging/$DESKTOP_NAME.in" "$rendered_desktop"
make_legacy_service "$rendered_service" "$legacy_service"

service_removed=0
desktop_removed=0

if [[ -e "$SERVICE_PATH" || -L "$SERVICE_PATH" ]]; then
  if is_managed "$SERVICE_PATH" "$rendered_service" "$legacy_service"; then
    systemctl --user disable --now "$SERVICE_NAME" >/dev/null
    rm -f -- "$SERVICE_PATH"
    systemctl --user daemon-reload
    service_removed=1
  else
    printf 'Preserved unmanaged service: %s\n' "$SERVICE_PATH" >&2
  fi
else
  printf 'Service was already absent: %s\n' "$SERVICE_PATH"
fi

if [[ -e "$DESKTOP_PATH" || -L "$DESKTOP_PATH" ]]; then
  if is_managed "$DESKTOP_PATH" "$rendered_desktop"; then
    rm -f -- "$DESKTOP_PATH"
    desktop_removed=1
  else
    printf 'Preserved unmanaged desktop entry: %s\n' "$DESKTOP_PATH" >&2
  fi
else
  printf 'Desktop entry was already absent: %s\n' "$DESKTOP_PATH"
fi

cat <<EOF
Uninstall complete:
  Service removed: $service_removed
  Desktop entry removed: $desktop_removed
  Settings preserved: $SETTINGS_PATH
  Project preserved: $PROJECT_DIR

No model directory or OpenVINO runtime path was inspected, changed, or removed.
EOF
