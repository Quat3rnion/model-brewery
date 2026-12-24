"""Install the gateway, bridge and unit files, and compare installed files with this tree.

`check` changes nothing. `install` copies files. Neither one enables, starts or
restarts a unit, and neither one reads a key.
"""

import argparse
import os
from pathlib import Path
import shutil
import stat
import sys
import time

TREE = Path(__file__).parent


def files(home, config, units):
    lib = home / ".local/lib/model-brewery"
    yield TREE / "supervise.py", lib / "lan-supervise.py"
    yield TREE / "Caddyfile", home / ".local/state/model-brewery-lan/Caddyfile"
    for name in units:
        yield TREE / name, config / "systemd/user" / name


def required_units(args):
    names = ["model-brewery-lan-bridge.service", "model-brewery-lan.service",
             "model-brewery-failure@.service"]
    if args.standby:
        names.append("model-brewery-lan-standby.service")
    if args.tailnet:
        names.append("model-brewery-tailnet.service")
    return names


def check(home, config, args):
    """Return the number of problems."""
    problems = 0
    required = required_units(args)
    optional = ["model-brewery-lan-standby.service", "model-brewery-tailnet.service"]
    units = required + [name for name in optional
                        if name not in required and (config / "systemd/user" / name).exists()]
    for source, target in files(home, config, units):
        try:
            state = "same" if target.read_bytes() == source.read_bytes() else "DIFFERS"
        except OSError:
            state = "MISSING"
        problems += state != "same"
        print(f"{state:8} {target}")
        for drop_in in sorted(target.with_name(target.name + ".d").glob("*.conf")):
            print(f"         drop-in {drop_in.name}")
    caddy = home / ".local/lib/model-brewery/caddy"
    if not os.access(caddy, os.X_OK):
        problems += 1
        print(f"MISSING  {caddy} (the Caddy binary)")
    tls = home / ".local/state/model-brewery-lan/tls"
    names = ["server.crt", "server.key"] + (["tailnet.crt", "tailnet.key"] if args.tailnet else [])
    for name in names:
        try:
            mode = stat.S_IMODE((tls / name).stat().st_mode)
        except OSError:
            problems += 1
            print(f"MISSING  {tls / name}")
            continue
        if name.endswith(".key") and mode & 0o077:
            problems += 1
            print(f"OPEN     {tls / name}: set mode 0600")
    return problems


def install(home, config, args):
    pending = []
    for source, target in files(home, config, required_units(args)):
        if target.is_file() and target.read_bytes() == source.read_bytes():
            continue
        pending.append((source, target))
    differs = [target for _, target in pending if target.exists()]
    if differs and not args.force:
        print("These files differ from the tree. Nothing was changed. "
              "Read them, then use --force to replace them and keep a copy:", file=sys.stderr)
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
    print("Run `systemctl --user daemon-reload`. Enable and restart the units yourself.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "install"])
    parser.add_argument("--standby", action="store_true", help="Include the standby controller unit")
    parser.add_argument("--tailnet", action="store_true", help="Include the Tailscale gateway unit")
    parser.add_argument("--force", action="store_true", help="install: replace files that differ")
    args = parser.parse_args()
    home = Path.home()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    if args.command == "install":
        return install(home, config, args)
    return 1 if check(home, config, args) else 0


if __name__ == "__main__":
    sys.exit(main())
