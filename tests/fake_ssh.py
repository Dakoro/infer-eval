"""Stand-ins for ssh and scp that run everything on this machine (tests of remote recording)."""

import os
import shutil
import sys

WITH_VALUE = {"-o", "-p", "-P", "-i", "-l", "-F", "-J", "-b", "-c", "-E", "-S"}


def split(args):
    """Drop the options before the first operand; keep everything from there on."""
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] in WITH_VALUE else 1
    return args[i:]


def main():
    prog = os.environ.get("FAKE_SSH_PROG") or os.path.basename(sys.argv[0])
    rest = split(sys.argv[1:])
    if prog == "scp":
        src, dst = rest[0], rest[1]
        shutil.copy(src.split(":", 1)[1], dst)
        return 0
    host, cmd = rest[0], " ".join(rest[1:])
    os.execvp("sh", ["sh", "-c", cmd])


if __name__ == "__main__":
    sys.exit(main())
