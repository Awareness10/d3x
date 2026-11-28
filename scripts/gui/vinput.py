"""Persistent virtual pointer + keyboard on a (headless) wlroots compositor, fed from a FIFO.

Needed because a headless sway has no input devices: apps never get a pointer or keyboard.
wtype is not enough for GLFW apps: it uses a private keymap whose keycodes GLFW (which maps
physical scancodes) misreads, e.g. as Esc. This sends real evdev codes with a US keymap.

    python vinput.py FIFO           (started by session.sh; bindings generated on first run)


Commands (window pixels): move X Y | down [right] | up [right] | scroll N (wheel clicks)
                          key NAME (press + release, e.g. key z, key space, key f5)
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "d3x-gui")
if not os.path.exists(os.path.join(CACHE, "_bindings", "__init__.py")):
    import subprocess

    os.makedirs(CACHE, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "pywayland.scanner", "-i", "/usr/share/wayland/wayland.xml",
         *(os.path.join(HERE, "protocols", f) for f in sorted(os.listdir(os.path.join(HERE, "protocols")))),
         "-o", os.path.join(CACHE, "_bindings")],
        check=True,
    )  # fmt: skip
    open(os.path.join(CACHE, "_bindings", "__init__.py"), "w").close()
    with open(os.path.join(CACHE, "us.xkb"), "wb") as f:
        f.write(subprocess.run(["xkbcli", "compile-keymap", "--layout", "us"],
                               check=True, capture_output=True).stdout)  # fmt: skip
sys.path.insert(0, CACHE)
from _bindings.virtual_keyboard_unstable_v1 import ZwpVirtualKeyboardManagerV1  # noqa: E402
from _bindings.wayland import WlSeat  # noqa: E402
from _bindings.wlr_virtual_pointer_unstable_v1 import ZwlrVirtualPointerManagerV1  # noqa: E402
from pywayland.client import Display  # noqa: E402

# Linux evdev key codes (what GLFW maps to its key constants)
KEYS = {
    "esc": 1,
    "tab": 15,
    "space": 57,
    "delete": 111,
    "backspace": 14,
    "f1": 59,
    "f5": 63,
    "leftbrace": 26,
    "rightbrace": 27,
    "minus": 12,
    "equal": 13,
    **{str(d): 2 + (d - 1) for d in range(1, 10)},
    "0": 11,
    **dict(zip("qwertyuiop", range(16, 26), strict=True)),
    **dict(zip("asdfghjkl", range(30, 39), strict=True)),
    **dict(zip("zxcvbnm", range(44, 51), strict=True)),
}

FIFO, W, H = sys.argv[1], 1600, 900
BTN = {"left": 0x110, "right": 0x111, "middle": 0x112}

display = Display(os.environ.get("WAYLAND_DISPLAY", "wayland-2"))
display.connect()
found = {}


def on_global(registry, name, interface, version):
    if interface == "zwlr_virtual_pointer_manager_v1":
        found["mgr"] = registry.bind(name, ZwlrVirtualPointerManagerV1, 1)
    elif interface == "zwp_virtual_keyboard_manager_v1":
        found["kbd"] = registry.bind(name, ZwpVirtualKeyboardManagerV1, 1)
    elif interface == "wl_seat" and "seat" not in found:
        found["seat"] = registry.bind(name, WlSeat, 1)


registry = display.get_registry()
registry.dispatcher["global"] = on_global
display.roundtrip()
pointer = found["mgr"].create_virtual_pointer(None)  # None: the default seat
keyboard = found["kbd"].create_virtual_keyboard(found["seat"])
keymap = open(os.path.join(CACHE, "us.xkb"), "rb").read() + b"\0"
fd = os.memfd_create("keymap")
os.write(fd, keymap)
keyboard.keymap(1, fd, len(keymap))  # 1 = XKB_V1
display.roundtrip()
print("virtual pointer ready", flush=True)


def ms():
    return int(time.monotonic() * 1000) & 0xFFFFFFFF


if not os.path.exists(FIFO):
    os.mkfifo(FIFO)
while True:
    with open(FIFO) as f:
        for line in f:
            cmd = line.split()
            if not cmd:
                continue
            if cmd[0] == "move":
                pointer.motion_absolute(ms(), int(cmd[1]), int(cmd[2]), W, H)
            elif cmd[0] in ("down", "up"):
                button = BTN[cmd[1] if len(cmd) > 1 else "left"]
                pointer.button(ms(), button, 1 if cmd[0] == "down" else 0)
            elif cmd[0] == "scroll":
                n = int(cmd[1])
                pointer.axis_source(0)  # wheel
                pointer.axis_discrete(ms(), 0, 15.0 * n, n)
            elif cmd[0] == "key":
                code = KEYS[cmd[1]]
                keyboard.key(ms(), code, 1)
                display.flush()
                time.sleep(0.05)
                keyboard.key(ms(), code, 0)
                display.flush()
                continue
            pointer.frame()
            display.flush()
