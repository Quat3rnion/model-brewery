#!/usr/bin/env python3
"""Version check and release notes.

    ci/release.py version [--tag vX.Y.Z]   check all copies and print the version
    ci/release.py notes X.Y.Z              print the CHANGELOG section of a version

[workspace.package] version in Cargo.toml is the one source of the version.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]

WARNING = """**Pre-release. Model Brewery is not release-qualified.** Do not use it
for release claims. See "Install from a release" in INSTALL.md.
"""


def version(root=ROOT, tag=None):
    want = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    wrong = []
    for crate in sorted(root.glob("crates/*/Cargo.toml")):
        if tomllib.loads(crate.read_text())["package"]["version"] != {"workspace": True}:
            wrong.append(f"{crate.relative_to(root)} does not use version.workspace")
    package = json.loads((root / "web/package.json").read_text())
    lock = json.loads((root / "web/package-lock.json").read_text())
    for name, found in (("web/package.json", package["version"]),
                        ("web/package-lock.json", lock["version"]),
                        ("web/package-lock.json", lock["packages"][""]["version"])):
        if found != want:
            wrong.append(f"{name} has {found}")
    install = re.findall(r"(?m)^version=(\S+)$", (root / "INSTALL.md").read_text())
    if not install or set(install) != {want}:
        wrong.append(f"INSTALL.md has version={', '.join(install) or 'nothing'}")
    if tag is not None and tag != f"v{want}":
        wrong.append(f"the tag {tag} is not v{want}")
    if wrong:
        sys.exit(f"Version is {want} in Cargo.toml, but: " + "; ".join(wrong))
    return want


def notes(root, wanted):
    text = (root / "CHANGELOG.md").read_text()
    match = re.search(rf"(?m)^## \[{re.escape(wanted)}\][^\n]*\n(.*?)(?=^## |^\[[^\]\n]+\]: |\Z)",
                      text, re.S)
    if not match or not match[1].strip():
        sys.exit(f"CHANGELOG.md has no section for {wanted}.")
    body = match[1].strip()
    # Keep the reference links, such as [#13], that the section uses.
    links = [line for line in re.findall(r"(?m)^\[#\d+\]: \S+$", text)
             if line.split(":")[0] in body]
    return "\n\n".join(filter(None, [WARNING.strip(), body, "\n".join(links)])) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("version").add_argument("--tag")
    commands.add_parser("notes").add_argument("version")
    args = parser.parse_args()
    if args.command == "version":
        print(version(tag=args.tag))
    else:
        print(notes(ROOT, args.version), end="")


if __name__ == "__main__":
    main()
