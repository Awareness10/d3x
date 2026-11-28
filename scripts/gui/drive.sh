# Source after `scripts/gui/session.sh start`. Coordinates are window pixels (1600x900).
#   click X Y | drag X1 Y1 X2 Y2 [right] | scroll X Y CLICKS | key NAME | shot NAME
# Key names: a-z 0-9 space esc tab delete backspace f1 f5 leftbrace rightbrace minus equal
source "${D3X_GUI_DIR:-${XDG_RUNTIME_DIR:-/tmp}/d3x-gui}/env"
_vi()    { echo "$*" > "$D3X_GUI_DIR/input.fifo"; sleep 0.12; }
move()   { _vi move "$1" "$2"; }
click()  { move "$1" "$2"; _vi down; _vi up; sleep 0.25; }
drag()   { move "$1" "$2"; _vi down "${5:-left}"
           for i in 1 2 3 4 5 6 7 8; do _vi move $(( $1 + ($3-$1)*i/8 )) $(( $2 + ($4-$2)*i/8 )); done
           _vi up "${5:-left}"; sleep 0.25; }
scroll() { move "$1" "$2"; _vi scroll "$3"; sleep 0.3; }
key()    { _vi key "$1"; sleep 0.25; }
shot()   { WAYLAND_DISPLAY=$WAYLAND_DISPLAY_GUI grim "$D3X_GUI_DIR/$1.png"; echo "$D3X_GUI_DIR/$1.png"; }
alive()  { swaymsg -t get_tree | grep -q "\"D3X" && echo "app running" || echo "app NOT running"; }
