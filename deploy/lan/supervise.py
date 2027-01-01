#!/usr/bin/env python3
"""Find the local Brewery controller and serve it through a private Unix socket.

Run as the same UID as Brewery and Caddy, in the same network namespace.
The controller must explicitly set BREWERY_DATA and an IPv4 BREWERY_LISTEN.
"""

import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import re
import select
import signal
import socket
import stat
import sys
import tempfile
import time


PROC = Path("/proc")
UID = os.getuid()
LOOPBACK = "127.0.0.1"
IDLE_SECONDS = 900  # Longer than the slowest silent admin request.


def identify_with_reason(proc, exes, data):
    """Return (configured_port, None) on match, or (None, reason) on rejection.

    A process whose executable is not in `exes` returns (None, None) because
    it is not a candidate controller.
    """
    try:
        if proc.stat().st_uid != UID:
            return None, None
        link = proc / "exe"
        exe = Path(os.readlink(link))
        if exe not in exes:
            return None, None
        if exe.resolve(strict=True) != exe:
            return None, "exe_not_canonical"
        installed = exe.stat()
        if installed.st_uid != UID or not stat.S_ISREG(installed.st_mode) or installed.st_mode & 0o022:
            return None, "exe_permissions_invalid"
        if not link.samefile(exe):
            return None, "exe_inode_mismatch"
        if not (proc / "ns/net").samefile(PROC / "self/ns/net"):
            return None, "net_namespace_mismatch"
        fields = (proc / "environ").read_bytes().split(b"\0")
        data_fields = [f for f in fields if f.startswith(b"BREWERY_DATA=")]
        if not data_fields:
            return None, "brewery_data_missing"
        if data_fields != [b"BREWERY_DATA=" + os.fsencode(data)]:
            return None, "brewery_data_mismatch"
        listen = [f for f in fields if f.startswith(b"BREWERY_LISTEN=")]
        if not listen:
            return None, "brewery_listen_missing"
        if len(listen) == 1:
            match = re.fullmatch(rb"BREWERY_LISTEN=127\.0\.0\.1:([0-9]{1,5})", listen[0])
            if match and int(match[1]) <= 65535:
                return int(match[1]), None
        return None, "brewery_listen_invalid"
    except (OSError, RuntimeError):
        return None, None


def identify(proc, exes, data):
    """Return the configured port (zero means ephemeral), or None."""
    return identify_with_reason(proc, exes, data)[0]


def socket_inodes(proc):
    with os.scandir(proc / "fd") as fds:
        for fd in fds:
            try:
                link = os.readlink(fd.path)
            except FileNotFoundError:
                continue
            if link.startswith("socket:[") and link.endswith("]"):
                yield link[8:-1]


def tcp4():
    with (PROC / "self/net/tcp").open() as table:
        next(table)
        for row in table:
            fields = row.split()
            local, remote, state, inode = fields[1], fields[2], fields[3], fields[9]
            if inode != "0":
                yield local, remote, state, inode


def proc_address(addr):
    ip, port = addr
    return f"{int.from_bytes(socket.inet_aton(ip), sys.byteorder):08X}:{port:04X}"


def _log_candidate_rejected(pid, reason):
    # Only bounded categories and numbers; never log environment values or paths.
    print(
        json.dumps({"event": "brewery_candidate_rejected", "pid": pid, "reason": reason}),
        file=sys.stderr,
        flush=True,
    )


def discover(exes, data, seen_rejected=None):
    targets = []
    current_rejected = set()
    for proc in PROC.iterdir():
        if not proc.name.isdecimal():
            continue
        configured, reason = identify_with_reason(proc, exes, data)
        if configured is not None:
            try:
                owned = set(socket_inodes(proc))
            except OSError:
                continue
            targets.append((proc, configured, owned))
        elif reason is not None:
            current_rejected.add((int(proc.name), reason))
    if seen_rejected is None:
        for pid, reason in sorted(current_rejected):
            _log_candidate_rejected(pid, reason)
    else:
        for pid, reason in sorted(current_rejected - seen_rejected):
            _log_candidate_rejected(pid, reason)
        seen_rejected.clear()
        seen_rejected.update(current_rejected)
    if len(targets) != 1:
        return None
    proc, configured, owned = targets[0]
    address = proc_address((LOOPBACK, 0)).split(":")[0]
    ports = [
        int(local.split(":")[1], 16)
        for local, _, state, inode in tcp4()
        if state == "0A" and inode in owned and local.startswith(address + ":")
    ]
    if len(ports) == 1 and configured in (0, ports[0]):
        return proc, ports[0]
    return None


def _peer_check(local, remote, client_inode, proc, exes, data):
    """Check the accepted fd, not merely the process that owned the listener."""
    rows = {
        (src, dst, inode)
        for src, dst, state, inode in tcp4()
        if state == "01" and (src, dst) in ((local, remote), (remote, local))
    }
    if (local, remote, client_inode) not in rows:
        return "client_socket_not_visible"
    peers = {inode for src, dst, inode in rows if (src, dst) == (remote, local)}
    if len(peers) != 1:
        return "peer_socket_not_unique"
    if peers.isdisjoint(socket_inodes(proc)):
        return "peer_fd_not_owned"
    return "verified" if identify(proc, exes, data) is not None else "identity_changed"


def peer_check(sock, proc, exes, data):
    """Check the accepted fd, not merely the process that owned the listener."""
    local = proc_address(sock.getsockname())
    remote = proc_address(sock.getpeername())
    client_inode = str(os.fstat(sock.fileno()).st_ino)
    return _peer_check(local, remote, client_inode, proc, exes, data)


async def dial(target, exes, data, trace):
    proc, port = target
    trace["phase"] = "pin_process"
    pinned = os.pidfd_open(int(proc.name))
    try:
        configured = await asyncio.to_thread(identify, proc, exes, data)
        if configured not in (0, port):
            raise ConnectionError("Brewery process changed")
        with socket.socket() as sock:
            sock.setblocking(False)
            loop = asyncio.get_running_loop()
            dial_start = time.monotonic()
            async with asyncio.timeout(1):
                trace["phase"] = "tcp_connect"
                await loop.sock_connect(sock, (LOOPBACK, port))
                trace["connect_ms"] = round((time.monotonic() - dial_start) * 1000)
                trace["phase"] = "verify_peer"
                trace["peer_checks"] = 0
                local = proc_address(sock.getsockname())
                remote = proc_address(sock.getpeername())
                client_inode = str(os.fstat(sock.fileno()).st_ino)
                # Linux exposes the peer inode only after the server accepts.
                while not select.select([pinned], [], [], 0)[0]:
                    trace["peer_checks"] += 1
                    trace["peer_check"] = await asyncio.to_thread(
                        _peer_check, local, remote, client_inode, proc, exes, data
                    )
                    if trace["peer_check"] == "verified":
                        if not select.select([pinned], [], [], 0)[0]:
                            trace["phase"] = "open_stream"
                            # Transfer an already-verified TCP connection, with no data
                            # ever sent to the ephemeral address before verification.
                            return await asyncio.open_connection(sock=sock.dup())
                    await asyncio.sleep(0.01)
    finally:
        os.close(pinned)
    raise ConnectionError("Brewery process exited")


async def copy(reader, writer, trace, counter, touch):
    while data := await reader.read(65536):
        touch()
        writer.write(data)
        await writer.drain()
        trace[counter] += len(data)
    writer.write_eof()


def publish_port(path, port):
    # Caddy reads the entire file for each request. Rename prevents partial reads.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".port-", delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(str(port).encode("ascii"))
            file.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


async def serve(path, exes, data, idle=IDLE_SECONDS):
    target = None
    active = 0
    sequence = 0
    stopping = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stopping.set)

    async def bridge(reader, writer):
        nonlocal active, sequence
        sequence += 1
        started = time.monotonic()
        trace = dict(
            event="brewery_bridge_failure",
            connection=sequence,
            active=active,
            phase="admission",
            upstream_pid=int(target[0].name) if target else None,
            upstream_port=target[1] if target else None,
            to_upstream_bytes=0,
            from_upstream_bytes=0,
        )

        def failure(reason, errno=None):
            # Only bounded categories and numbers. Do not inspect HTTP or log exception text.
            print(
                json.dumps(
                    dict(
                        trace,
                        reason=reason,
                        errno=errno,
                        elapsed_ms=round((time.monotonic() - started) * 1000),
                    )
                ),
                file=sys.stderr,
                flush=True,
            )

        if target is None or active >= 64:
            failure("no_verified_listener" if target is None else "connection_limit")
            writer.close()
            return
        active += 1
        upstream = None
        tasks = []
        try:
            incoming, upstream = await dial(target, exes, data, trace)
            trace["phase"] = "relay"
            # A connection with no bytes in either direction gives its slot back.
            async with asyncio.timeout(idle) as quiet:

                def touch():
                    quiet.reschedule(asyncio.get_running_loop().time() + idle)

                tasks = [
                    asyncio.create_task(
                        copy(reader, upstream, trace, "to_upstream_bytes", touch), name="relay_to_upstream"
                    ),
                    asyncio.create_task(
                        copy(incoming, writer, trace, "from_upstream_bytes", touch),
                        name="relay_from_upstream",
                    ),
                ]
                await asyncio.gather(*tasks)
            if trace["to_upstream_bytes"] and not trace["from_upstream_bytes"]:
                failure("upstream_eof_without_response")
        except OSError as exc:
            for task in tasks:
                if task.done() and not task.cancelled() and task.exception() is exc:
                    trace["phase"] = task.get_name()
            failure("timeout" if isinstance(exc, TimeoutError) else type(exc).__name__, exc.errno)
        finally:
            for task in tasks:
                task.cancel()
            if upstream is not None:
                upstream.close()
            writer.close()
            active -= 1

    port_file = path.with_name(path.name + ".port")
    publish_port(port_file, 0)
    try:
        async with await asyncio.start_unix_server(bridge, path, backlog=64):
            port = 0
            seen_rejected = set()
            while not stopping.is_set():
                target = await asyncio.to_thread(discover, exes, data, seen_rejected)
                current = target[1] if target else 0
                if current != port:
                    await asyncio.to_thread(publish_port, port_file, current)
                    port = current
                try:
                    await asyncio.wait_for(stopping.wait(), timeout=0.5)
                except TimeoutError:
                    pass
    finally:
        path.unlink(missing_ok=True)
        publish_port(port_file, 0)


def serve_locked(path, exes, data, idle=IDLE_SECONDS):
    if path.resolve() != path or not private_dir(path.parent):
        raise ValueError("the socket must be in a canonical 0700 directory owned by the current UID")
    os.umask(0o077)
    # Only replace a leftover socket from our own instance, never a live listener.
    lock = path.with_name(path.name + ".lock")
    with os.fdopen(os.open(lock, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)) as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            meta = path.lstat()
            if meta.st_uid != UID or not stat.S_ISSOCK(meta.st_mode):
                raise ValueError("refusing to replace non-socket path")
            # Only a cooperating shim is expected in this private directory.
            path.unlink()
        asyncio.run(serve(path, exes, data, idle))


def private_dir(path):
    meta = path.stat()
    return (
        path.resolve(strict=True) == path
        and meta.st_uid == UID
        and stat.S_ISDIR(meta.st_mode)
        and stat.S_IMODE(meta.st_mode) == 0o700
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve", "status"])
    parser.add_argument(
        "--exe",
        type=Path,
        action="append",
        required=True,
        help="Trust this exact canonical controller executable (repeatable).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=os.environ.get("BREWERY_DATA") or Path.home() / ".local/share/model-brewery/state",
        help="Controller data directory. Default: BREWERY_DATA.",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=IDLE_SECONDS,
        help="Seconds without traffic before the relay closes a connection.",
    )
    parser.add_argument("--socket", type=Path, help="Private Unix socket path for the Caddy upstream.")
    args = parser.parse_args()
    if any(not exe.is_absolute() for exe in args.exe):
        parser.error("--exe must be an absolute canonical path")
    if (args.command == "serve") != (args.socket is not None):
        parser.error("--socket is required only with serve")
    exes = tuple(args.exe)
    try:
        if not private_dir(args.data_dir):
            parser.error("--data-dir must be a canonical 0700 directory owned by the current UID")
        if args.command == "serve":
            serve_locked(args.socket, exes, args.data_dir, args.idle_timeout)
            return 0
        target = discover(exes, args.data_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if target is None:
        print("No unique verified loopback Brewery listener.", file=sys.stderr)
        return 1
    print(f"{LOOPBACK}:{target[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
