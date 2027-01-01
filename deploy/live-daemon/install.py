"""Install the live-daemon user unit file, and compare installed files with this tree.

`check` changes nothing. `install` copies files. Neither one enables, starts or
restarts a unit, and neither one reads or writes a bearer token.
"""

import argparse
import os
from pathlib import Path
import shutil
import stat
import sys
import time

TREE = Path(__file__).parent
UNIT_NAME = "model-brewery-live-daemon.service"


def files(config):
    yield TREE / UNIT_NAME, config / "systemd/user" / UNIT_NAME


def check(home, config):
    """Return the number of problems."""
    problems = 0
    for source, target in files(config):
        try:
            state = "same" if target.read_bytes() == source.read_bytes() else "DIFFERS"
        except OSError:
            state = "MISSING"
        problems += state != "same"
        print(f"{state:8} {target}")
        for drop_in in sorted(target.with_name(target.name + ".d").glob("*.conf")):
            print(f"         drop-in {drop_in.name}")
    binary = home / ".local/bin/brewery-live-daemon"
    if not os.access(binary, os.X_OK):
        problems += 1
        print(f"MISSING  {binary} (the brewery-live-daemon binary)")
    token = home / ".local/state/model-brewery/live-daemon.token"
    try:
        mode = stat.S_IMODE(token.stat().st_mode)
    except OSError:
        print(f"ABSENT   {token} (daemon creates it with mode 0600 on first start)")
    else:
        if mode & 0o077:
            problems += 1
            print(f"OPEN     {token}: set mode 0600")
    return problems


def install(config, force):
    pending = []
    for source, target in files(config):
        if target.is_file() and target.read_bytes() == source.read_bytes():
            continue
        pending.append((source, target))
    differs = [target for _, target in pending if target.exists()]
    if differs and not force:
        print(
            "These files differ from the tree. Nothing was changed. "
            "Read them, then use --force to replace them and keep a copy:",
            file=sys.stderr,
        )
        for target in differs:
            print(f"  {target}", file=sys.stderr)
        return 1
    stamp = time.strftime("%Y%m%d%H%M%S")
    for source, target in pending:
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if target.exists():
            backup = target.with_name(f"{target.name}.before-{stamp}")
            shutil.copy2(target, backup)
            print(f"saved    {backup}")
        temporary = target.with_name(f".{target.name}.new")
        shutil.copyfile(source, temporary)
        temporary.chmod(0o600)
        temporary.replace(target)
        print(f"wrote    {target}")
    print("Run `systemctl --user daemon-reload`. Enable and start the unit yourself.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "install"])
    parser.add_argument("--force", action="store_true", help="install: replace files that differ")
    args = parser.parse_args()
    home = Path.home()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    if args.command == "install":
        return install(config, args.force)
    return 1 if check(home, config) else 0


if __name__ == "__main__":
    sys.exit(main())
