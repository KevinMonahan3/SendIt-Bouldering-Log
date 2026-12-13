"""
keys.py - read keyboard keys from OpenCV windows the same way on Windows and Ubuntu.

Used by video_test.py, pose_test.py and hold_detect.py.

Why this file exists:
    cv2.waitKey() only gives the last 8 bits of a key, which is fine for letters but not
    for arrow keys. cv2.waitKeyEx() gives the full code, but that code is different on
    each operating system / OpenCV window library:
        Windows (Win32)            Left = 2424832  (the Windows key code shifted 16 bits)
        Linux with GTK windows     Left = 65361    (+ modifier keys in the upper bits)
        Linux with Qt windows      Left = 65361 or 16777234, depending on the version
    So every special key below lists all the codes it can arrive as.

Ctrl:
    Windows doesn't put Ctrl into the key code, so it is read straight from the keyboard.
    GTK puts it in the upper bits of the code. Qt windows (the pip opencv-python on Ubuntu)
    use Ctrl+arrows to move around a zoomed image and may not pass them on at all.
    That's why every script also has a key that does the same as Ctrl+arrow (Up/Down).

To see what a key sends on your machine:
    python keys.py          then press keys in the window (q to quit)
"""
import sys

import cv2

# Special keys: every code they can arrive as (Windows, Linux GTK/Qt, Linux Qt)
SPECIAL_KEYS = {
    "left": {2424832, 65361, 16777234},
    "up": {2490368, 65362, 16777235},
    "right": {2555904, 65363, 16777236},
    "down": {2621440, 65364, 16777237},
    "home": {2359296, 65360, 16777232},
    "end": {2293760, 65367, 16777233},
}

# Kept for hold_detect.py, which checks the raw code against these sets
KEYS_LEFT = SPECIAL_KEYS["left"]
KEYS_UP = SPECIAL_KEYS["up"]
KEYS_RIGHT = SPECIAL_KEYS["right"]
KEYS_DOWN = SPECIAL_KEYS["down"]

_GTK_CONTROL = 4                        # GTK's "Control held" bit, stored as (state << 16)


def _windows_ctrl_held():
    """True if Ctrl is held right now (Windows only)."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetKeyState(0x11) & 0x8000)    # 0x11 = VK_CONTROL
    except (AttributeError, OSError):
        return False


def decode_key(raw):
    """Turn a cv2.waitKeyEx() code into (name, ctrl).

    name is "left", "right", "up", "down", "home", "end", "esc", a single character
    such as "q" or " ", or None if no key was pressed. ctrl is True if Ctrl was held.
    """
    if raw is None or raw < 0:
        return None, False

    code = raw
    ctrl = False
    # GTK: the low 16 bits are the key, the upper bits are the modifier keys
    if 0xFFFF < raw < 0x01000000 and 0xFF00 <= (raw & 0xFFFF) <= 0xFFFF:
        code = raw & 0xFFFF
        ctrl = bool((raw >> 16) & _GTK_CONTROL)
    ctrl = ctrl or _windows_ctrl_held()

    for name, codes in SPECIAL_KEYS.items():
        if code in codes:
            return name, ctrl
    low = raw & 0xFF
    if low == 27:
        return "esc", ctrl
    return chr(low), ctrl


def read_key(delay_ms):
    """Wait up to delay_ms for a key (0 = wait forever). Returns (name, ctrl, raw code)."""
    raw = cv2.waitKeyEx(delay_ms)
    name, ctrl = decode_key(raw)
    return name, ctrl, raw


def describe(name, ctrl, raw):
    """One line for the key-code test, e.g. "raw 65361 -> left (Ctrl)"."""
    shown = {" ": "space", "\r": "enter", "\t": "tab"}.get(name, name)
    return f"raw {raw} -> {shown}" + ("  (Ctrl)" if ctrl else "")


if __name__ == "__main__":
    # Key-code test: shows what each key sends on this machine
    import numpy as np
    window = "Key test - press keys, q to quit"
    cv2.namedWindow(window)
    cv2.imshow(window, np.full((120, 520, 3), 40, np.uint8))
    print("Press keys in the window (try Left, Ctrl+Left, Up, Home). q to quit.")
    while True:
        name, ctrl, raw = read_key(0)
        if name is None:
            continue
        print(describe(name, ctrl, raw))
        if name == "q" or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
