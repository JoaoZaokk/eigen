"""Fail-closed Bubblewrap + prlimit + seccomp BPF sandbox runner."""

from __future__ import annotations

import errno
import os
import platform
import signal
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

DEFAULT_BWRAP = "/usr/bin/bwrap"
DEFAULT_PRLIMIT = "/usr/bin/prlimit"

MINIMAL_ETC_ALLOWLIST: tuple[str, ...] = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/passwd",
    "/etc/group",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/etc/localtime",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/etc/alternatives",
)
SECRET_HOME_DIRS: tuple[str, ...] = (".ssh", ".aws")
_WALK_SKIP_DIRS = frozenset({".git", ".hg", ".svn", "node_modules", ".venv", "__pycache__"})

# Classic BPF & seccomp constants (Linux x86_64)
_BPF_LD, _BPF_W, _BPF_ABS = 0x00, 0x00, 0x20
_BPF_JMP, _BPF_JEQ, _BPF_K = 0x05, 0x10, 0x00
_BPF_RET = 0x06
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_AUDIT_ARCH_X86_64 = 0xC000003E
_SYS_SOCKET = 41
_SYS_IO_URING_SETUP = 425
_SYS_IO_URING_ENTER = 426
_SYS_IO_URING_REGISTER = 427
_SYS_CLONE3 = 435
_AF_VSOCK = 40


class SandboxError(RuntimeError):
    """Base error for sandbox execution failures."""


class BwrapUnavailableError(SandboxError):
    """Raised when bwrap or prlimit is missing; never degrades to unsandboxed shell."""


@dataclass(frozen=True)
class SandboxLimits:
    as_bytes: int = 2 * 1024**3
    fsize_bytes: int = 100 * 1024**2
    nofile: int = 256
    nproc: int = 64
    core_bytes: int = 0


@dataclass(frozen=True)
class SandboxConfig:
    workspace: Path
    cwd: Path | None = None
    timeout_s: float = 60.0
    limits: SandboxLimits = field(default_factory=SandboxLimits)
    enable_seccomp: bool = True
    share_net: bool = False
    extra_ro_binds: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)
    bwrap_path: str = DEFAULT_BWRAP
    prlimit_path: str = DEFAULT_PRLIMIT
    home_dir: Path | None = None


@dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: int
    killed_pids: list[int] = field(default_factory=list)
    seccomp_active: bool = False
    masked_secrets: list[str] = field(default_factory=list)
    argv: list[str] = field(default_factory=list)


def require_bwrap(
    bwrap_path: str = DEFAULT_BWRAP,
    prlimit_path: str = DEFAULT_PRLIMIT,
) -> tuple[str, str]:
    """Fail closed if bwrap or prlimit is missing or non-executable."""
    for label, path in (("bwrap", bwrap_path), ("prlimit", prlimit_path)):
        if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise BwrapUnavailableError(
                f"Required sandbox binary '{label}' not executable at {path!r}; "
                "refusing to degrade to unsandboxed execution."
            )
    return bwrap_path, prlimit_path


def build_seccomp_bpf() -> bytes | None:
    """Build x86_64 seccomp BPF blocking compat arches, AF_VSOCK, io_uring, clone3."""
    if platform.machine() != "x86_64":
        return None

    def stmt(code: int, k: int) -> bytes:
        return struct.pack("HBBI", code, 0, 0, k)

    def jmp(code: int, k: int, jt: int, jf: int) -> bytes:
        return struct.pack("HBBI", code, jt, jf, k)

    return b"".join(
        [
            stmt(_BPF_LD | _BPF_W | _BPF_ABS, 4),  # load arch
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _AUDIT_ARCH_X86_64, 1, 0),
            stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_KILL_PROCESS),  # kill compat arches
            stmt(_BPF_LD | _BPF_W | _BPF_ABS, 0),  # load syscall nr
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_CLONE3, 0, 1),
            stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.ENOSYS),  # glibc fallback
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_IO_URING_SETUP, 2, 0),
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_IO_URING_ENTER, 1, 0),
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_IO_URING_REGISTER, 0, 1),
            stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EPERM),
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _SYS_SOCKET, 0, 3),
            stmt(_BPF_LD | _BPF_W | _BPF_ABS, 16),  # args[0] = domain
            jmp(_BPF_JMP | _BPF_JEQ | _BPF_K, _AF_VSOCK, 0, 1),
            stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ERRNO | errno.EPERM),
            stmt(_BPF_RET | _BPF_K, _SECCOMP_RET_ALLOW),
        ]
    )


def _is_env_secret_name(name: str) -> bool:
    return name == ".env" or name.startswith(".env.")


def find_secret_paths(workspace: Path, home_dir: Path | None = None) -> tuple[list[Path], list[Path]]:
    """Return (dir_masks, file_masks) covering ~/.ssh, ~/.aws, and workspace .env* secrets."""
    ws = workspace.resolve()
    home = (home_dir or Path.home()).resolve()
    dir_masks: set[Path] = {home / name for name in SECRET_HOME_DIRS}
    file_masks: set[Path] = set()

    for root, dirs, files in os.walk(ws, topdown=True, followlinks=False):
        root_p = Path(root)
        keep_dirs: list[str] = []
        for d in dirs:
            if d in _WALK_SKIP_DIRS:
                continue
            full = root_p / d
            if d in SECRET_HOME_DIRS or _is_env_secret_name(d):
                dir_masks.add(full)
            else:
                keep_dirs.append(d)
        dirs[:] = keep_dirs
        for f in files:
            if _is_env_secret_name(f):
                full = root_p / f
                if os.path.exists(full):
                    file_masks.add(full)

    sorted_dirs = sorted(dir_masks, key=lambda p: (len(p.parts), str(p)))
    pruned_dirs: list[Path] = []
    for d in sorted_dirs:
        if not any(d != parent and parent in d.parents for parent in pruned_dirs):
            pruned_dirs.append(d)
    pruned_files = sorted(
        f for f in file_masks if not any(parent in f.parents for parent in pruned_dirs)
    )
    return pruned_dirs, pruned_files


def _proc_children_map() -> dict[int, list[int]]:
    """Build parent->children map from /proc without external tools."""
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return children
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat.rfind(")")
            if rparen < 0:
                continue
            fields = stat[rparen + 2 :].split()
            if len(fields) >= 2 and fields[0] != "Z":
                ppid = int(fields[1])
                children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError):
            continue
    return children


def _find_descendants(root_pid: int) -> list[int]:
    """Return descendants of root_pid ordered bottom-up (leaves first)."""
    tree = _proc_children_map()
    seen: set[int] = set()
    postorder: list[int] = []

    def dfs(pid: int) -> None:
        for child in tree.get(pid, ()):
            if child not in seen and child != root_pid:
                seen.add(child)
                dfs(child)
                postorder.append(child)

    dfs(root_pid)
    return postorder


def _pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rparen = stat.rfind(")")
        if rparen < 0:
            return False
        state = stat[rparen + 2 :].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return False


def kill_tree(root_pid: int, *, grace_s: float = 0.03, max_rounds: int = 12) -> list[int]:
    """Kill root_pid and all /proc descendants with SIGKILL and verify cleanup."""
    killed: set[int] = set()
    for _ in range(max_rounds):
        targets = _find_descendants(root_pid)
        if _pid_alive(root_pid):
            targets.append(root_pid)
        if not targets:
            break
        try:
            os.killpg(root_pid, signal.SIGKILL)
        except OSError:
            pass
        for pid in targets:
            try:
                os.kill(pid, signal.SIGKILL)
                killed.add(pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                pass
        time.sleep(grace_s)
    return sorted(killed)


@dataclass
class PreparedSandbox:
    argv: list[str]
    pass_fds: tuple[int, ...]
    seccomp_active: bool
    masked_secrets: list[str]
    _seccomp_rfd: int | None = None
    _empty_file: str | None = None

    def close_parent_fds(self) -> None:
        if self._seccomp_rfd is not None:
            try:
                os.close(self._seccomp_rfd)
            except OSError:
                pass
            self._seccomp_rfd = None

    def cleanup(self) -> None:
        self.close_parent_fds()
        if self._empty_file is not None:
            try:
                os.unlink(self._empty_file)
            except OSError:
                pass
            self._empty_file = None


def prepare_sandbox_command(cmd: Sequence[str], config: SandboxConfig) -> PreparedSandbox:
    """Validate bwrap/prlimit (fail-closed) and assemble argv + seccomp/mask resources."""
    if not cmd:
        raise SandboxError("Command must be non-empty.")
    bwrap_path, prlimit_path = require_bwrap(config.bwrap_path, config.prlimit_path)
    ws = config.workspace.resolve()
    if not ws.is_dir():
        raise SandboxError(f"Workspace does not exist or is not a directory: {ws}")
    cwd = (config.cwd or ws).resolve()

    dir_masks, file_masks = find_secret_paths(ws, config.home_dir)
    empty_file: str | None = None
    seccomp_rfd: int | None = None
    pass_fds: list[int] = []

    try:
        if file_masks:
            fd, empty_file = tempfile.mkstemp(prefix="eigen_mask_")
            os.close(fd)
            os.chmod(empty_file, 0o444)

        bpf = build_seccomp_bpf() if config.enable_seccomp else None
        if bpf is not None:
            seccomp_rfd, wfd = os.pipe()
            try:
                os.write(wfd, bpf)
            finally:
                os.close(wfd)
            os.set_inheritable(seccomp_rfd, True)
            pass_fds.append(seccomp_rfd)

        argv: list[str] = [
            bwrap_path,
            "--ro-bind", "/usr", "/usr",
            "--ro-bind-try", "/bin", "/bin",
            "--ro-bind-try", "/sbin", "/sbin",
            "--ro-bind-try", "/lib", "/lib",
            "--ro-bind-try", "/lib64", "/lib64",
        ]
        for etc_path in MINIMAL_ETC_ALLOWLIST:
            argv.extend(["--ro-bind-try", etc_path, etc_path])
        argv.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

        for extra_ro in config.extra_ro_binds:
            p = str(Path(extra_ro).resolve())
            argv.extend(["--ro-bind", p, p])

        argv.extend(["--bind", str(ws), str(ws)])
        masked: list[str] = []
        for d in dir_masks:
            argv.extend(["--tmpfs", str(d)])
            masked.append(str(d))
        for f in file_masks:
            assert empty_file is not None
            argv.extend(["--ro-bind", empty_file, str(f)])
            masked.append(str(f))

        argv.extend(["--remount-ro", "/", "--unshare-all"])
        if config.share_net:
            argv.append("--share-net")
        argv.extend(["--die-with-parent", "--new-session", "--clearenv"])

        env_map = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        env_map.update(config.extra_env)
        for k, v in env_map.items():
            argv.extend(["--setenv", k, v])

        if seccomp_rfd is not None:
            argv.extend(["--seccomp", str(seccomp_rfd)])

        lim = config.limits
        argv.extend([
            "--chdir", str(cwd),
            "--",
            prlimit_path,
            f"--as={lim.as_bytes}",
            f"--fsize={lim.fsize_bytes}",
            f"--nofile={lim.nofile}",
            f"--nproc={lim.nproc}",
            f"--core={lim.core_bytes}",
            "--",
            *map(str, cmd),
        ])
        return PreparedSandbox(
            argv=argv,
            pass_fds=tuple(pass_fds),
            seccomp_active=bpf is not None,
            masked_secrets=masked,
            _seccomp_rfd=seccomp_rfd,
            _empty_file=empty_file,
        )
    except BaseException:
        if seccomp_rfd is not None:
            try:
                os.close(seccomp_rfd)
            except OSError:
                pass
        if empty_file is not None:
            try:
                os.unlink(empty_file)
            except OSError:
                pass
        raise


def run_sandboxed(cmd: Sequence[str], config: SandboxConfig) -> SandboxResult:
    """Execute cmd inside fail-closed bwrap + prlimit + seccomp sandbox."""
    prep = prepare_sandbox_command(cmd, config)
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            prep.argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            pass_fds=prep.pass_fds,
        )
        prep.close_parent_fds()

        timed_out = False
        killed_pids: list[int] = []
        try:
            stdout, stderr = proc.communicate(timeout=config.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            killed_pids = kill_tree(proc.pid)
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", ""
                proc.wait(timeout=2.0)
        finally:
            if _find_descendants(proc.pid):
                killed_pids = sorted(set(killed_pids) | set(kill_tree(proc.pid)))

        return SandboxResult(
            returncode=proc.returncode if proc.returncode is not None else -9,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            elapsed_ms=int((time.monotonic() - t0) * 1000),
            killed_pids=killed_pids,
            seccomp_active=prep.seccomp_active,
            masked_secrets=prep.masked_secrets,
            argv=prep.argv,
        )
    finally:
        prep.cleanup()
