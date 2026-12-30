#!/usr/bin/env bash
# Installs the Dory extension for GNOME and the user service it starts and stops (bline-dory2.service, which runs
# scripts/b390-dory2.sh serve from this checkout). Nothing goes outside your home folder, so it works on Silverblue; run
# it on the host, not in a toolbox. docs/ptl-b390.md, "From the GNOME top bar".
#
#   scripts/install-dory-gnome.sh               install, or update
#   scripts/install-dory-gnome.sh --uninstall   remove the extension and the service (image, model and settings stay)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
uuid=dory@sittkuma.github.io
unit=bline-dory2.service
extension=${XDG_DATA_HOME:-$HOME/.local/share}/gnome-shell/extensions/$uuid
units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
env_file=${XDG_CONFIG_HOME:-$HOME/.config}/bline-dory2.env

case ${1:-} in
  '') ;;
  --uninstall)
    gnome-extensions disable "$uuid" 2>/dev/null || true
    systemctl --user stop "$unit" 2>/dev/null || true
    rm -rf "$extension"
    rm -f "$units/$unit"
    systemctl --user daemon-reload
    echo "Removed the extension and the service."
    exit 0 ;;
  *) sed -n '2,8p' "$0" >&2; exit 2 ;;
esac

for tool in podman systemctl glib-compile-schemas gnome-extensions; do
  command -v "$tool" >/dev/null || { echo "install-dory-gnome: $tool not found (run this on the host, not in a toolbox)" >&2; exit 1; }
done
# systemd reads % and quotes in a unit; a path with them would mean something else there
[[ $here != *[%\"\\\$]* ]] || { echo "install-dory-gnome: the folder's name holds a character systemd treats specially: $here" >&2; exit 1; }

mkdir -p "$units" "$extension"
if [[ ! -e $env_file ]]; then
  cat > "$env_file" <<'ENV'
# Settings of the Dory server the GNOME extension starts (scripts/b390-dory2.sh). Restart the server after a change.
#PACK=W4_G32-Q8
#PACK=Q8_0-abliterated
#MODELS=/home/you/models/dory2-4b
# more server arguments, for example --vision-cpu 1
SERVE_ARGS=
ENV
fi
cat > "$units/$unit" <<UNIT
[Unit]
Description=B-Line server with Dory 2.0 (container bline-dory2)

[Service]
Type=exec
EnvironmentFile=-$env_file
ExecStart="$here/scripts/b390-dory2.sh" serve \$SERVE_ARGS
# podman passes systemd's SIGTERM on to the server, and ends with its exit code
TimeoutStopSec=30
SuccessExitStatus=143
UNIT
systemctl --user daemon-reload

rm -rf "$extension"
mkdir -p "$extension"
cp -r "$here/gnome-extension/$uuid/." "$extension/"
cp "$here/scripts/ui/dory.html" "$extension/chat.html"
glib-compile-schemas "$extension/schemas"
if gnome-extensions enable "$uuid" 2>/dev/null; then
  echo "Installed. After an update, log out and back in to load the new version."
else
  echo "Installed. GNOME finds a new extension only after you log out and back in;"
  echo "then turn it on in the Extensions app, or run: gnome-extensions enable $uuid"
fi
