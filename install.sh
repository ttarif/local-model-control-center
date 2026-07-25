#!/usr/bin/env bash
set -euo pipefail

readonly MANAGED_MARKER="# Managed by Local Model Control Center."
readonly SERVICE_NAME="local-model-server.service"
readonly DESKTOP_NAME="local-model-control-center.desktop"
readonly NIGHTLY_ROOT="$HOME/openvino-nightly/openvino_genai_ubuntu24_2026.4.0.0.dev20260717_x86_64"
readonly NIGHTLY_PYTHON="$HOME/openvino-nightly/venv/bin/python"

START_SERVICE=0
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
Usage: ./install.sh [--start]

Installs the per-user desktop entry, systemd service, and initial settings.
The service is enabled for future logins but is started only with --start.
Existing settings are always preserved.
EOF
}

die() {
  printf 'install: %s\n' "$*" >&2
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

check_destination() {
  local destination=$1 rendered=$2 legacy=${3:-}
  [[ -L "$destination" ]] && die "refusing to replace symlink: $destination"
  [[ -e "$destination" ]] || return 0
  cmp -s -- "$destination" "$rendered" && return 0
  [[ -n "$legacy" ]] && cmp -s -- "$destination" "$legacy" && return 0
  grep -Fqx -- "$MANAGED_MARKER" "$destination" && return 0
  die "refusing to overwrite unmanaged file: $destination"
}

atomic_install() {
  local source=$1 destination=$2 mode=$3 staged
  staged=$(mktemp "${destination}.tmp.XXXXXX")
  TMP_FILES+=("$staged")
  install -m "$mode" -- "$source" "$staged"
  mv -f -- "$staged" "$destination"
}

for argument in "$@"; do
  case "$argument" in
    --start) START_SERVICE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $argument" ;;
  esac
done

(( EUID != 0 )) || die "run this installer as the desktop user, not root"
[[ "$HOME" == /* ]] || die "HOME must be an absolute path"

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
readonly PROJECT_DIR
readonly EXPECTED_PROJECT_DIR="$HOME/Projects/local-model-control-center"
[[ "$PROJECT_DIR" == "$EXPECTED_PROJECT_DIR" ]] || \
  die "project must remain at $EXPECTED_PROJECT_DIR (found $PROJECT_DIR)"

require_command cmp
require_command curl
require_command gjs
require_command grep
require_command journalctl
require_command install
require_command mktemp
require_command mv
require_command systemctl
gjs -c "imports.gi.versions.Gtk='4.0'; imports.gi.versions.Adw='1'; imports.gi.versions.Soup='3.0'; void imports.gi.Gtk; void imports.gi.Adw; void imports.gi.Soup;" \
  >/dev/null 2>&1 || die "GJS requires GTK 4, libadwaita 1, and libsoup 3 introspection data"

for required in \
  "$PROJECT_DIR/app/main.js" \
  "$PROJECT_DIR/assets/io.omarchy.LocalModelControl.svg" \
  "$PROJECT_DIR/bin/local-model-server" \
  "$PROJECT_DIR/config/default-settings.json" \
  "$PROJECT_DIR/config/settings-schema.json" \
  "$PROJECT_DIR/packaging/$DESKTOP_NAME.in" \
  "$PROJECT_DIR/packaging/$SERVICE_NAME.in"; do
  [[ -f "$required" ]] || die "required project file is missing: $required"
done
[[ -x "$PROJECT_DIR/bin/local-model-server" ]] || die "server launcher is not executable"
[[ -d "$NIGHTLY_ROOT" ]] || die "required OpenVINO GenAI nightly bundle is missing: $NIGHTLY_ROOT"
[[ -x "$NIGHTLY_PYTHON" ]] || die "required nightly Python environment is missing: $NIGHTLY_PYTHON"
systemctl --user show-environment >/dev/null 2>&1 || die "the user systemd manager is unavailable"

readonly CONFIG_DIR="$HOME/.config/local-model-control"
readonly SETTINGS_PATH="$CONFIG_DIR/settings.json"
readonly SYSTEMD_DIR="$HOME/.config/systemd/user"
readonly SERVICE_PATH="$SYSTEMD_DIR/$SERVICE_NAME"
readonly APPLICATIONS_DIR="$HOME/.local/share/applications"
readonly DESKTOP_PATH="$APPLICATIONS_DIR/$DESKTOP_NAME"

for install_path_component in \
  "$HOME/.config" \
  "$HOME/.config/local-model-control" \
  "$HOME/.config/systemd" \
  "$SYSTEMD_DIR" \
  "$HOME/.local" \
  "$HOME/.local/share" \
  "$APPLICATIONS_DIR"; do
  [[ ! -L "$install_path_component" ]] || die "refusing to install through symlink: $install_path_component"
done

mkdir -p -- "$CONFIG_DIR" "$SYSTEMD_DIR" "$APPLICATIONS_DIR"

rendered_service=$(mktemp)
rendered_desktop=$(mktemp)
legacy_service=$(mktemp)
TMP_FILES+=("$rendered_service" "$rendered_desktop" "$legacy_service")
render_template "$PROJECT_DIR/packaging/$SERVICE_NAME.in" "$rendered_service"
render_template "$PROJECT_DIR/packaging/$DESKTOP_NAME.in" "$rendered_desktop"
make_legacy_service "$rendered_service" "$legacy_service"

# Validate every replacement before changing any existing artifact.
check_destination "$SERVICE_PATH" "$rendered_service" "$legacy_service"
check_destination "$DESKTOP_PATH" "$rendered_desktop"
if [[ -L "$SETTINGS_PATH" ]]; then
  die "refusing to use a settings symlink: $SETTINGS_PATH"
elif [[ -e "$SETTINGS_PATH" ]]; then
  [[ -f "$SETTINGS_PATH" ]] || die "settings path is not a regular file: $SETTINGS_PATH"
  settings_result="preserved unchanged"
else
  settings_result="created from config/default-settings.json"
fi

atomic_install "$rendered_service" "$SERVICE_PATH" 0644
atomic_install "$rendered_desktop" "$DESKTOP_PATH" 0644
if [[ ! -e "$SETTINGS_PATH" ]]; then
  atomic_install "$PROJECT_DIR/config/default-settings.json" "$SETTINGS_PATH" 0600
fi

systemctl --user daemon-reload
systemctl --user enable "$SERVICE_NAME" >/dev/null
if (( START_SERVICE )); then
  systemctl --user start "$SERVICE_NAME"
  service_result="enabled and start requested"
else
  service_result="enabled; not started"
fi

cat <<EOF
Installed Local Model Control Center:
  $DESKTOP_PATH
    Desktop launcher for gjs -m $PROJECT_DIR/app/main.js
  $SERVICE_PATH
    User service running $PROJECT_DIR/bin/local-model-server
  $SYSTEMD_DIR/default.target.wants/$SERVICE_NAME
    Enablement symlink maintained by systemctl
  $SETTINGS_PATH
    Runtime settings ($settings_result)

Service: $service_result
The OpenVINO nightly runtime and model directories were only validated; they were not copied or modified.
EOF
