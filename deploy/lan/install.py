"""Install the gateway, bridge and unit files, and compare installed files with this tree.

`check` changes nothing. `install` copies files. Neither one enables, starts or
restarts a unit, and neither one reads a key.
"""

import argparse
import os
from pathlib import Path
import shutil
import shlex
import stat
import subprocess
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
    names = [
        "model-brewery-lan-bridge.service",
        "model-brewery-lan.service",
        "model-brewery-failure@.service",
    ]
    if args.standby:
        names.append("model-brewery-lan-standby.service")
    if args.tailnet:
        names.append("model-brewery-tailnet.service")
    return names


def bridge_problems(bridge, controller):
    """Compare the settings of the two units. The bridge refuses a controller
    with another data directory or an executable that it does not trust."""

    def data(unit):
        return dict(entry.split("=", 1) for entry in shlex.split(unit["Environment"]) if "=" in entry).get(
            "BREWERY_DATA"
        )

    def argv(unit):
        return shlex.split(unit["ExecStart"].partition("argv[]=")[2].partition(" ; ")[0])

    command, executable = argv(bridge), argv(controller)[-1:]
    trusted = [command[i + 1] for i, part in enumerate(command[:-1]) if part == "--exe"]
    given = [command[i + 1] for i, part in enumerate(command[:-1]) if part == "--data-dir"]
    if (given or [data(bridge)])[-1] != data(controller):
        yield "the bridge and the controller use different data directories"
    if executable and executable[0] not in trusted:
        yield "the bridge does not trust the controller executable"


def show(config, name):
    """The loaded settings of a unit of this configuration, or None."""
    try:
        out = subprocess.run(
            [
                "systemctl",
                "--user",
                "show",
                name,
                "-p",
                "FragmentPath",
                "-p",
                "Environment",
                "-p",
                "ExecStart",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    unit = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    path = unit.get("FragmentPath") or ""
    return unit if path == str(config / "systemd/user" / name) and "ExecStart" in unit else None


def check(home, config, args):
    """Return the number of problems."""
    problems = 0
    required = required_units(args)
    optional = ["model-brewery-lan-standby.service", "model-brewery-tailnet.service"]
    units = required + [
        name for name in optional if name not in required and (config / "systemd/user" / name).exists()
    ]
    for source, target in files(home, config, units):
        try:
            state = "same" if target.read_bytes() == source.read_bytes() else "DIFFERS"
        except OSError:
            state = "MISSING"
        problems += state != "same"
        print(f"{state:8} {target}")
        for drop_in in sorted(target.with_name(target.name + ".d").glob("*.conf")):
            print(f"         drop-in {drop_in.name}")
    bridge = show(config, "model-brewery-lan-bridge.service")
    controller = show(config, args.controller)
    for problem in bridge_problems(bridge, controller) if bridge and controller else ():
        problems += 1
        print(f"BRIDGE   {problem}: activate the release with --bridge-unit")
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
    print(
        "If the bridge has no activation drop-in yet, activate a release with --bridge-unit "
        "before you restart it."
    )
    print("Run `systemctl --user daemon-reload`. Enable and restart the units yourself.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "install"])
    parser.add_argument("--standby", action="store_true", help="Include the standby controller unit")
    parser.add_argument("--tailnet", action="store_true", help="Include the Tailscale gateway unit")
    parser.add_argument(
        "--controller",
        default="model-brewery-lan-standby.service",
        help="check: the controller unit behind the bridge",
    )
    parser.add_argument("--force", action="store_true", help="install: replace files that differ")
    args = parser.parse_args()
    home = Path.home()
    config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
    if args.command == "install":
        return install(home, config, args)
    return 1 if check(home, config, args) else 0


if __name__ == "__main__":
    sys.exit(main())
