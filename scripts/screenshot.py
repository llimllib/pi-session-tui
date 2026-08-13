#!/usr/bin/env python3
"""Drive the real pss binary in a pty and print what the terminal displays.

Bubble Tea emits differential updates -- cursor moves, clears, partial redraws --
so raw output is not a screen. This replays it through a terminal emulator and
prints the resulting screen as a numbered grid, which is what you need in order
to see layout bugs like content scrolling out of view.

Automated coverage lives in internal/tui/screen_test.go (teatest + vt10x, pure
Go). Use this script when you want to see the shipped binary against the real
index.

Usage:
  python3 scripts/screenshot.py
  python3 scripts/screenshot.py --keys github --size 80x24 --wait 6
  python3 scripts/screenshot.py --keys github --then ctrl-d
  python3 scripts/screenshot.py --db /tmp/test.db --keys "deadlock" --raw

Requires: pip install -r requirements-dev.txt
"""

import argparse
import fcntl
import os
import pty
import re
import select
import struct
import sys
import termios
import time

try:
    import pyte
except ImportError:
    sys.exit("pyte is required: pip install -r requirements-dev.txt")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Keys that cannot be typed literally.
CONTROL_KEYS = {
    "enter": b"\r",
    "tab": b"\t",
    "esc": b"\x1b",
    "up": b"\x1b[A",
    "down": b"\x1b[B",
    "pgup": b"\x1b[5~",
    "pgdown": b"\x1b[6~",
    "ctrl-c": b"\x03",
    "ctrl-d": b"\x04",
    "ctrl-p": b"\x10",
    "ctrl-n": b"\x0e",
    "?": b"?",
    "/": b"/",
}


def parse_size(s):
    m = re.fullmatch(r"(\d+)x(\d+)", s)
    if not m:
        raise argparse.ArgumentTypeError("size must look like 100x24")
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=os.path.join(REPO, "pss"))
    ap.add_argument("--db", help="index path (defaults to the user cache)")
    ap.add_argument("--size", type=parse_size, default=(100, 24),
                    help="terminal size, e.g. 80x24 (default 100x24)")
    ap.add_argument("--keys", default="", help="text to type after startup")
    ap.add_argument("--then", default="", metavar="KEY",
                    help="control key to press after --keys: " + ", ".join(sorted(CONTROL_KEYS)))
    ap.add_argument("--wait", type=float, default=7.0,
                    help="seconds to wait for startup, before typing (default 7)")
    ap.add_argument("--settle", type=float, default=6.0,
                    help="seconds to wait after typing (default 6; semantic search needs model load)")
    ap.add_argument("--raw", action="store_true",
                    help="also dump the raw escape sequences")
    args = ap.parse_args()

    cols, rows = args.size
    if not os.path.exists(args.binary):
        sys.exit(f"{args.binary} not found; run 'make build' first")

    argv = [args.binary]
    if args.db:
        argv += ["--db", args.db]

    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-256color"
        os.execv(argv[0], argv)

    # Without an explicit size, Bubble Tea never receives a WindowSizeMsg and the
    # view stays at its "loading" state.
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    # Turn off local echo. Otherwise the pty echoes typed bytes back into the
    # stream and the emulator renders them as if the program had printed them,
    # which corrupts the screenshot (typed text appearing at row 1, column 1).
    attrs = termios.tcgetattr(fd)
    attrs[3] &= ~termios.ECHO  # lflag
    termios.tcsetattr(fd, termios.TCSANOW, attrs)

    screen = pyte.Screen(cols, rows)
    stream = pyte.ByteStream(screen)
    raw = bytearray()

    # pss runs on the alternate screen (DECSET 1049). pyte does not implement it,
    # so those sequences would leave the emulator drawing into a buffer we never
    # read -- producing a blank screenshot. Strip the enable/disable pair and let
    # everything render on the one screen pyte does track.
    alt_screen = re.compile(rb"\x1b\[\?(?:1049|1047|47)[hl]")

    def feed(chunk):
        raw.extend(chunk)

    def drain(seconds):
        end = time.time() + seconds
        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.2)
            if r:
                try:
                    chunk = os.read(fd, 400_000)
                except OSError:
                    return
                if not chunk:
                    return
                feed(chunk)

    try:
        drain(args.wait)
        if args.keys:
            os.write(fd, args.keys.encode())
            drain(args.settle)
        if args.then:
            key = CONTROL_KEYS.get(args.then.lower())
            if key is None:
                sys.exit(f"unknown key {args.then!r}; choose from {', '.join(sorted(CONTROL_KEYS))}")
            os.write(fd, key)
            drain(2.0)

        # Emulate once, over the whole stream. Feeding incrementally risks
        # splitting an escape sequence across reads.
        stream.feed(alt_screen.sub(b"", bytes(raw)))

        print(f"===== {cols}x{rows}"
              + (f" after typing {args.keys!r}" if args.keys else "")
              + (f" then {args.then}" if args.then else "")
              + " =====")
        for i, line in enumerate(screen.display):
            print(f"{i + 1:2d}|{line.rstrip()}")

        # A blank first row usually means the view overflowed and scrolled.
        if screen.display and not screen.display[0].strip():
            print("\nNOTE: row 1 is blank, which usually means the view emitted more\n"
                  "      lines than the terminal height and the terminal scrolled.")

        if args.raw:
            print("\n===== raw output =====")
            print(repr(bytes(raw)))
    finally:
        try:
            os.write(fd, b"\x03")
            time.sleep(0.3)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


if __name__ == "__main__":
    main()
