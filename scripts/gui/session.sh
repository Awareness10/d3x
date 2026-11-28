#!/usr/bin/env bash
# Drive the real d3x viewer window in a headless sway (no effect on your desktop).
#
#   scripts/gui/session.sh start [example args]   # sway + virtual input + examples/solar_system.py
#   source scripts/gui/drive.sh                   # click X Y, drag, scroll, key NAME, shot NAME
#   scripts/gui/session.sh stop
#
# Needs: sway, grim, xkbcli, python-pywayland (system or `uv run --with pywayland`).
set -euo pipefail
DIR=${D3X_GUI_DIR:-${XDG_RUNTIME_DIR:-/tmp}/d3x-gui}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
mkdir -p "$DIR"

start() {
  cat > "$DIR/sway.cfg" <<CFG
output HEADLESS-1 resolution 1600x900 position 0 0
default_border none
gaps inner 0
focus_follows_mouse no
CFG
  local before; before=$(ls "$XDG_RUNTIME_DIR" | grep -E '^wayland-[0-9]+$' || true)
  env -u WAYLAND_DISPLAY -u DISPLAY -u SWAYSOCK WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 \
    setsid sway --unsupported-gpu -c "$DIR/sway.cfg" > "$DIR/sway.log" 2>&1 < /dev/null &
  for _ in $(seq 50); do
    # (|| true: under pipefail a grep with no match yet would end the script)
    display=$(comm -13 <(echo "$before" | sort) <(ls "$XDG_RUNTIME_DIR" | grep -E '^wayland-[0-9]+$' | sort) | head -1 || true)
    sock=$(ls -t "$XDG_RUNTIME_DIR"/sway-ipc.*.sock 2>/dev/null | head -1 || true)
    [[ -n "$display" && -n "$sock" ]] && break; sleep 0.1
  done
  [[ -n "${display:-}" ]] || { echo "sway did not start; see $DIR/sway.log" >&2; exit 1; }
  printf 'export WAYLAND_DISPLAY_GUI=%s\nexport SWAYSOCK=%s\nexport D3X_GUI_DIR=%s\n' "$display" "$sock" "$DIR" > "$DIR/env"
  rm -f "$DIR/input.fifo"; mkfifo "$DIR/input.fifo"
  WAYLAND_DISPLAY=$display setsid uv run --no-project --with pywayland python "$HERE/vinput.py" "$DIR/input.fifo" \
    > "$DIR/vinput.log" 2>&1 < /dev/null &
  cd "$ROOT"
  env -u DISPLAY WAYLAND_DISPLAY=$display PYGLFW_LIBRARY_VARIANT=wayland \
    setsid uv run python examples/solar_system.py "$@" > "$DIR/app.log" 2>&1 < /dev/null &
  sleep 4
  echo "running on $display; logs in $DIR. Next: source scripts/gui/drive.sh"
}

stop() {
  [[ -f "$DIR/env" ]] && source "$DIR/env"
  [[ -n "${SWAYSOCK:-}" ]] && swaymsg -s "$SWAYSOCK" exit >/dev/null 2>&1 || true
  pkill -f "$HERE/vinput.py $DIR/input.fifo" 2>/dev/null || true
  rm -f "$DIR/env" "$DIR/input.fifo"
  echo "stopped"
}

case "${1:-}" in
  start) shift; start "$@" ;;
  stop) stop ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
