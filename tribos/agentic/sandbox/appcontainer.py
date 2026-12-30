"""
The AppContainer isolation backend: an OS-level boundary for model-written code on Windows, without Docker or admin rights.

The child is the same bootstrap the subprocess backend runs (runner.run_code), but its python.exe is started inside a
Windows AppContainer with no capabilities and with a restricted token. The kernel, not the interpreter, then decides
what it may reach. Windows grants an access only when all three of these allow it:

1. the user's own rights;
2. the AppContainer: the object must name this container's SID, or every app container (parts of Windows and Program
   Files). Nothing in the user's profile or the repository does. No capability also means no network route, neither to
   the internet nor to services on this computer (Windows Filtering Platform);
3. the restricting SIDs: the object must also name Everyone, Users, the logon session, or a SID that exists only here.
   This closes what app containers may do by default: read the user's registry, where `setx` keeps API keys.

The third list holds one SID for the Python runtime (_RUNTIME) and a random one for each run, so two runs at the same
time cannot open each other's files. The default access list of the run's token names that SID too, so they cannot open
each other's processes either.

The child also runs on a desktop of its own, away from the user's screen, windows and clipboard. A job object the parent
owns caps memory, CPU time and the process count, and ends the whole tree. The code cannot loosen it, unlike the job
object the bootstrap makes for itself.

Isolation is never assumed. Every child is created suspended and starts only once its token says it is restricted and
in the AppContainer with zero capabilities, and `appcontainer_available` first runs a real child that has to fail to
reach files, a registry key, the screen and a socket that the parent can reach.

Everything here uses ctypes. On other platforms the module imports, and reports itself unavailable.
"""

from __future__ import annotations

import csv
import ctypes
import glob
import hashlib
import json
import logging
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Sequence
from ctypes import wintypes
from functools import lru_cache
from typing import Any

from .backends import ENGINE_PYTHON, ExecutionRequest, empty_report, run_python
from .process import RUN_PREFIX, allowlisted_env, read_capped, rmtree

logger = logging.getLogger(__name__)

# The container's identity. Its SID is a hash of this name, so the grants on the Python runtime survive restarts.
PROFILE_NAME = "Tribos.Sandbox"

_READ_EXECUTE = 0x001200A9  # FILE_GENERIC_READ | FILE_GENERIC_EXECUTE
_MODIFY = 0x001301BF  # read, execute, write and delete; no WRITE_DAC, WRITE_OWNER or FILE_DELETE_CHILD
_ADD_CHILDREN = _READ_EXECUTE | 0x2 | 0x4  # a directory the code may fill but not delete, rename or replace

# Who the child may act as besides the container: Everyone and Users, which Windows' own files and settings name.
_RESTRICTING_SIDS = ("S-1-1-0", "S-1-5-32-545")

_PROBE_TIMEOUT_S = 60.0
_REAP_TIMEOUT_S = 5.0


# =============================================================================
# Win32


class _SecurityCapabilities(ctypes.Structure):
    _fields_ = [
        ("AppContainerSid", ctypes.c_void_p),
        ("Capabilities", ctypes.c_void_p),
        ("CapabilityCount", wintypes.DWORD),
        ("Reserved", wintypes.DWORD),
    ]


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [("Sid", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


class _SecurityAttributes(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]


class _StartupInfo(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
        ("lpAttributeList", ctypes.c_void_p),  # STARTUPINFOEXW
    ]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JobAccounting(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", ctypes.c_int64),
        ("TotalKernelTime", ctypes.c_int64),
        ("ThisPeriodTotalUserTime", ctypes.c_int64),
        ("ThisPeriodTotalKernelTime", ctypes.c_int64),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


@lru_cache(maxsize=1)
def _api() -> Any:
    """The Win32 functions this module calls, with their signatures: a 64-bit handle must not be cut to an int."""
    vp, dw, bl, hd, ws = ctypes.c_void_p, wintypes.DWORD, wintypes.BOOL, wintypes.HANDLE, wintypes.LPCWSTR
    pp, pd = ctypes.POINTER(vp), ctypes.POINTER(dw)
    # library, function, result, arguments
    table = (
        ("kernel32", "CloseHandle", bl, (hd,)),
        ("kernel32", "GetCurrentProcess", hd, ()),
        ("kernel32", "DuplicateHandle", bl, (hd, hd, hd, ctypes.POINTER(hd), dw, bl, dw)),
        ("kernel32", "InitializeProcThreadAttributeList", bl, (vp, dw, dw, ctypes.POINTER(ctypes.c_size_t))),
        ("kernel32", "UpdateProcThreadAttribute", bl,
         (vp, dw, ctypes.c_size_t, vp, ctypes.c_size_t, vp, vp)),
        ("kernel32", "DeleteProcThreadAttributeList", None, (vp,)),
        ("advapi32", "CreateRestrictedToken", bl, (hd, dw, dw, vp, dw, vp, dw, vp, ctypes.POINTER(hd))),
        ("advapi32", "ConvertStringSidToSidW", bl, (ws, pp)),
        ("advapi32", "CreateProcessAsUserW", bl,
         (hd, ws, wintypes.LPWSTR, vp, vp, bl, dw, vp, ws, ctypes.POINTER(_StartupInfo),
          ctypes.POINTER(_ProcessInformation))),
        ("kernel32", "ResumeThread", dw, (hd,)),
        ("kernel32", "WaitForSingleObject", dw, (hd, dw)),
        ("kernel32", "GetExitCodeProcess", bl, (hd, pd)),
        ("kernel32", "CreateJobObjectW", hd, (vp, ws)),
        ("kernel32", "SetInformationJobObject", bl, (hd, ctypes.c_int, vp, dw)),
        ("kernel32", "QueryInformationJobObject", bl, (hd, ctypes.c_int, vp, dw, pd)),
        ("kernel32", "TerminateJobObject", bl, (hd, wintypes.UINT)),
        ("kernel32", "LocalFree", vp, (vp,)),
        ("advapi32", "IsTokenRestricted", bl, (hd,)),
        ("advapi32", "OpenProcessToken", bl, (hd, dw, ctypes.POINTER(hd))),
        ("advapi32", "GetTokenInformation", bl, (hd, ctypes.c_int, vp, dw, pd)),
        ("advapi32", "SetTokenInformation", bl, (hd, ctypes.c_int, vp, dw)),
        ("advapi32", "ConvertSidToStringSidW", bl, (vp, ctypes.POINTER(wintypes.LPWSTR))),
        ("advapi32", "ConvertStringSecurityDescriptorToSecurityDescriptorW", bl, (ws, dw, pp, pd)),
        ("advapi32", "ConvertSecurityDescriptorToStringSecurityDescriptorW", bl,
         (vp, dw, dw, ctypes.POINTER(wintypes.LPWSTR), pd)),
        ("advapi32", "GetSecurityDescriptorDacl", bl, (vp, ctypes.POINTER(bl), pp, ctypes.POINTER(bl))),
        ("advapi32", "GetNamedSecurityInfoW", dw, (ws, ctypes.c_int, dw, vp, vp, pp, vp, pp)),
        ("advapi32", "SetNamedSecurityInfoW", dw, (ws, ctypes.c_int, dw, vp, vp, vp, vp)),
        ("advapi32", "SetFileSecurityW", bl, (ws, dw, vp)),
        ("user32", "GetProcessWindowStation", hd, ()),
        ("user32", "SetProcessWindowStation", bl, (hd,)),
        ("user32", "CreateWindowStationW", hd, (ws, dw, dw, vp)),
        ("user32", "CreateDesktopW", hd, (ws, vp, vp, dw, dw, vp)),
        ("user32", "GetUserObjectInformationW", bl, (hd, ctypes.c_int, vp, dw, pd)),
        ("user32", "GetUserObjectSecurity", bl, (hd, pd, vp, dw, pd)),
        ("userenv", "CreateAppContainerProfile", ctypes.c_long, (ws, ws, ws, vp, dw, pp)),
        ("userenv", "DeriveAppContainerSidFromAppContainerName", ctypes.c_long, (ws, pp)),
    )

    class Api:
        pass

    libraries = {name: ctypes.WinDLL(name, use_last_error=True) for name in ("kernel32", "advapi32", "user32", "userenv")}
    for library, name, restype, argtypes in table:
        function = getattr(libraries[library], name)
        function.restype, function.argtypes = restype, argtypes
        setattr(Api, name, staticmethod(function))
    return Api


def _check(ok: Any) -> None:
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())


def _sid_text(sid: int | None) -> str:
    text = wintypes.LPWSTR()
    _check(_api().ConvertSidToStringSidW(sid, ctypes.byref(text)))
    try:
        return text.value or ""
    finally:
        _api().LocalFree(text)


@lru_cache(maxsize=1)
def container_sid() -> tuple[int, str]:
    """The container's SID as (pointer, text). It is created once per process and never freed."""
    api = _api()
    sid = ctypes.c_void_p()
    hr = api.CreateAppContainerProfile(
        PROFILE_NAME, "Tribos sandbox", "Isolates the Python code Tribos runs", None, 0, ctypes.byref(sid)
    )
    if hr & 0xFFFFFFFF == 0x800700B7:  # ERROR_ALREADY_EXISTS: the profile of an earlier run
        hr = api.DeriveAppContainerSidFromAppContainerName(PROFILE_NAME, ctypes.byref(sid))
    if hr or not sid.value:
        raise OSError(f"the AppContainer profile could not be created (HRESULT 0x{hr & 0xFFFFFFFF:08X})")
    return sid.value, _sid_text(sid.value)


def _private_sid(name: str) -> str:
    """A SID no account, group or package has: authority 9 is for SIDs an application defines itself."""
    digest = hashlib.sha256(name.encode()).digest()
    return "S-1-9-" + "-".join(str(int.from_bytes(digest[i : i + 4], "little")) for i in range(0, 32, 4))


_RUNTIME_SID = _private_sid(f"{PROFILE_NAME}/runtime")


def _open_token(process: int, access: int) -> int:
    token = wintypes.HANDLE()
    _check(_api().OpenProcessToken(process, access, ctypes.byref(token)))
    return token.value or 0


def _token_info(token: int, kind: int) -> ctypes.Array[ctypes.c_char]:
    size = wintypes.DWORD()
    _api().GetTokenInformation(token, kind, None, 0, ctypes.byref(size))
    buffer = ctypes.create_string_buffer(max(size.value, 16))
    _check(_api().GetTokenInformation(token, kind, buffer, len(buffer), ctypes.byref(size)))
    return buffer


def _token_sid(token: int, kind: int, offset: int = 0) -> str:
    """The SID a token information structure points to at `offset`."""
    info = _token_info(token, kind)  # holds the SID itself too, so it must outlive the conversion
    return _sid_text(ctypes.c_void_p.from_buffer(info, offset).value)


@lru_cache(maxsize=1)
def _own_sids() -> tuple[str, str | None]:
    """The SIDs of this process's user and logon session (a token may lack the second)."""
    token = _open_token(_api().GetCurrentProcess(), 0x0008)  # TOKEN_QUERY
    try:
        user = _token_sid(token, 1)  # TokenUser
        try:
            return user, _token_sid(token, 28, 8)  # TokenLogonSid: a count, then the entry
        except OSError:
            return user, None
    finally:
        _api().CloseHandle(token)


def _set_default_dacl(token: int, sddl: str) -> None:
    """Set the access list Windows puts on what a process with this token creates, and on the process itself."""
    api = _api()
    descriptor, dacl = ctypes.c_void_p(), ctypes.c_void_p()
    present, defaulted = wintypes.BOOL(), wintypes.BOOL()
    _check(api.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None))
    try:
        _check(
            api.GetSecurityDescriptorDacl(
                descriptor, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)
            )
        )
        if not present or not dacl.value:  # a null DACL would grant everyone everything
            raise OSError("the default access list is empty")
        # TokenDefaultDacl: a structure whose only member is the pointer to the list
        _check(api.SetTokenInformation(token, 6, ctypes.byref(dacl), ctypes.sizeof(dacl)))
    finally:
        api.LocalFree(descriptor)


def _restricted_token(run_sid: str) -> int:
    """Our own token without its privileges, limited to what the restricting SIDs may do as well."""
    api = _api()
    # Window stations belong to the logon session, and user32.dll does not load without one.
    texts = [text for text in (*_RESTRICTING_SIDS, _own_sids()[1], _RUNTIME_SID, run_sid) if text]
    sids = (_SidAndAttributes * len(texts))()
    # TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ADJUST_DEFAULT
    token = _open_token(api.GetCurrentProcess(), 0x0001 | 0x0002 | 0x0008 | 0x0080)
    try:
        for entry, text in zip(sids, texts, strict=True):
            sid = ctypes.c_void_p()
            _check(api.ConvertStringSidToSidW(text, ctypes.byref(sid)))
            entry.Sid = sid.value
        restricted = wintypes.HANDLE()
        _check(  # DISABLE_MAX_PRIVILEGE
            api.CreateRestrictedToken(token, 0x1, 0, None, 0, None, len(texts), sids, ctypes.byref(restricted))
        )
        try:
            # Our own default list often names the logon session, which every run has in common. With it, a run could
            # open the process of another run and read its memory. This one names the run instead; Windows adds the
            # container.
            owners = (_own_sids()[0], "SY", run_sid)
            _set_default_dacl(restricted.value or 0, "D:" + "".join(f"(A;;GA;;;{sid})" for sid in owners))
        except BaseException:
            api.CloseHandle(restricted)
            raise
        return restricted.value or 0
    finally:
        for entry in sids:
            api.LocalFree(entry.Sid)
        api.CloseHandle(token)


_desktop_lock = threading.Lock()
_desktop_name = ""


def _private_desktop() -> str:
    """The desktop sandboxed programs run on, made once per process and kept.

    On the user's own desktop the code could copy the screen. user32.dll needs some desktop to load, and other DLLs need
    user32.dll, so there has to be one. It lies in a window station of its own, because a program can change to any
    desktop of the window station it is in. This is how Chromium isolates its processes too.
    """
    global _desktop_name
    api = _api()
    with _desktop_lock:
        if _desktop_name:
            return _desktop_name
        users = api.GetProcessWindowStation()
        # Without administrator rights a session has one further window station, shared with other sandboxes (Chrome's
        # for one), so it gets the access list of the user's, as theirs does. The desktop in it is ours alone.
        wanted, size = wintypes.DWORD(4), wintypes.DWORD()  # DACL_SECURITY_INFORMATION
        api.GetUserObjectSecurity(users, ctypes.byref(wanted), None, 0, ctypes.byref(size))
        same = ctypes.create_string_buffer(max(1, size.value))
        _check(api.GetUserObjectSecurity(users, ctypes.byref(wanted), same, len(same), ctypes.byref(size)))
        attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), ctypes.addressof(same), False)
        station = api.CreateWindowStationW(None, 0, 0x10000000, ctypes.byref(attributes))  # GENERIC_ALL
        _check(station)
        descriptor = ctypes.c_void_p()
        entries = "".join(f"(A;;GA;;;{sid})" for sid in (_own_sids()[0], container_sid()[1], _RUNTIME_SID))
        _check(
            api.ConvertStringSecurityDescriptorToSecurityDescriptorW(f"D:P{entries}", 1, ctypes.byref(descriptor), None)
        )
        try:
            attributes.lpSecurityDescriptor = descriptor
            # A desktop can only be made in the process's current window station.
            _check(api.SetProcessWindowStation(station))
            try:
                _check(api.CreateDesktopW(PROFILE_NAME, None, None, 0, 0x10000000, ctypes.byref(attributes)))
            finally:
                _check(api.SetProcessWindowStation(users))
        finally:
            api.LocalFree(descriptor)
        name = ctypes.create_unicode_buffer(256)
        _check(api.GetUserObjectInformationW(station, 2, name, ctypes.sizeof(name), None))  # UOI_NAME
        _desktop_name = f"{name.value}\\{PROFILE_NAME}"
        return _desktop_name


def _require_isolated(process: int) -> None:
    """Raise unless the process runs restricted, in our AppContainer, with no capabilities."""
    token = _open_token(process, 0x0008)  # TOKEN_QUERY
    try:
        inside = wintypes.DWORD.from_buffer(_token_info(token, 29)).value  # TokenIsAppContainer
        capabilities = wintypes.DWORD.from_buffer(_token_info(token, 30)).value  # TokenCapabilities: the count
        ours = bool(inside) and _token_sid(token, 31) == container_sid()[1]  # TokenAppContainerSid
        if not ours or capabilities or not _api().IsTokenRestricted(token):
            raise OSError("Windows did not start the process inside the AppContainer")
    finally:
        _api().CloseHandle(token)


# =============================================================================
# File permissions


def _read_dacl(path: str) -> str:
    """The path's DACL in SDDL, for example D:AI(A;OICI;FA;;;SY)..."""
    api = _api()
    descriptor, text = ctypes.c_void_p(), wintypes.LPWSTR()
    code = api.GetNamedSecurityInfoW(path, 1, 4, None, None, None, None, ctypes.byref(descriptor))  # a file, its DACL
    if code:
        raise ctypes.WinError(code)
    try:
        _check(api.ConvertSecurityDescriptorToStringSecurityDescriptorW(descriptor, 1, 4, ctypes.byref(text), None))
        return text.value or ""
    finally:
        api.LocalFree(text)
        api.LocalFree(descriptor)


def _write_dacl(path: str, sddl: str, *, propagate: bool = True) -> None:
    """Set the path's DACL; with `propagate`, everything below it receives the inheritable entries."""
    api = _api()
    descriptor = ctypes.c_void_p()
    flags, entries = sddl[2:].split("(", 1)
    if not propagate and "AI" in flags:  # Windows drops the "inherits automatically" mark unless asked to keep it
        sddl = f"D:AR{flags}({entries}"
    _check(api.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None))
    try:
        if not propagate:
            _check(api.SetFileSecurityW(path, 4, descriptor))
            return
        present, defaulted, dacl = wintypes.BOOL(), wintypes.BOOL(), ctypes.c_void_p()
        _check(
            api.GetSecurityDescriptorDacl(
                descriptor, ctypes.byref(present), ctypes.byref(dacl), ctypes.byref(defaulted)
            )
        )
        if not present or not dacl.value:  # a null DACL would grant everyone everything
            raise OSError(f"no access list to set on {path}")
        inheritance = 0x80000000 if "P" in flags else 0x20000000  # (UN)PROTECTED_DACL
        code = api.SetNamedSecurityInfoW(path, 1, 4 | inheritance, None, None, dacl, None)
        if code:
            raise ctypes.WinError(code)
    finally:
        api.LocalFree(descriptor)


def _add_entries(sddl: str, entries: str) -> str:
    """The SDDL with more explicit allow entries, in canonical order: before the inherited ones."""
    inherited = re.search(r"\([^;)]*;[A-Z]*ID[A-Z]*;", sddl)
    at = inherited.start() if inherited else len(sddl)
    return sddl[:at] + entries + sddl[at:]


# On the runtime directory while a grant is under way. It allows only READ_CONTROL and SYNCHRONIZE: nothing of use.
_GRANT_STARTED = f"(A;;0x120000;;;{_RUNTIME_SID})"


def _runtime_dirs() -> list[str]:
    """The directories python.exe and its packages load from, without one that lies inside another."""
    dirs: list[str] = []
    for path in sorted({os.path.realpath(p) for p in (sys.base_prefix, sys.prefix)}, key=len):
        if not any(os.path.normcase(path).startswith(os.path.normcase(d.rstrip("\\") + "\\")) for d in dirs):
            dirs.append(path)
    return dirs


def _read_entries(flags: str = "") -> str:
    """The access entries that let the container read and execute the runtime."""
    return "".join(f"(A;{flags};0x{_READ_EXECUTE:x};;;{sid})" for sid in (container_sid()[1], _RUNTIME_SID))


def _grant_each(paths: Iterable[str]) -> None:
    """Grant read access to every path that lacks it, one by one, passing over those this user may not change."""
    for path in paths:
        try:
            dacl = _read_dacl(path)
            if _RUNTIME_SID not in dacl:
                _write_dacl(path, _add_entries(dacl, _read_entries("OICI" if os.path.isdir(path) else "")))
        except OSError as exc:
            logger.debug("Sandbox: could not grant the AppContainer read access to %s: %s", path, exc)


def _tree(path: str) -> Iterator[str]:
    for folder, _folders, files in os.walk(path):
        yield folder
        yield from (os.path.join(folder, name) for name in files)


def _new_package_files(path: str) -> Iterator[str]:
    """The files of packages installed after the grant that do not carry it.

    A new file takes over its directory's entries, but a hard link keeps those of the package cache it was linked from
    (uv installs this way). One file of each package tells.
    """
    packages = os.path.join(path, "Lib", "site-packages")
    for metadata in glob.iglob(os.path.join(glob.escape(packages), "*.dist-info", "METADATA")):
        if _RUNTIME_SID in _read_dacl(metadata):
            continue
        yield metadata
        try:
            with open(os.path.join(os.path.dirname(metadata), "RECORD"), encoding="utf-8", newline="") as fh:
                names = [row[0] for row in csv.reader(fh) if row]
        except OSError:
            continue
        yield from filter(os.path.isfile, (os.path.normpath(os.path.join(packages, name)) for name in names))


def _grant_runtime() -> None:
    """Let the container read and execute the Python runtime: once per machine, then only what new packages add."""
    grant_read(_runtime_dirs())


def grant_read(paths: Iterable[str]) -> None:
    """Let the container read and execute everything below these directories (a runtime or toolchain, never user files)."""
    for path in paths:
        try:
            dacl = _read_dacl(path)
            if ";;;AC)" in dacl and ";;;BU)" in dacl:
                continue  # readable by every app container and user, as Program Files is
            started = time.perf_counter()
            if _GRANT_STARTED in dacl:
                _grant_each(_tree(path))  # interrupted: Windows would now skip the directories it had reached
            elif _read_entries("OICI") in dacl:
                _grant_each(_new_package_files(path))
                continue
            else:
                # Windows hands the entries on to everything below, which takes a while with tens of thousands of files.
                dacl = _add_entries(dacl, _GRANT_STARTED)
                _write_dacl(path, dacl, propagate=False)
                _write_dacl(path, _add_entries(dacl, _read_entries("OICI")))
            _write_dacl(path, _read_dacl(path).replace(_GRANT_STARTED, ""), propagate=False)
            logger.info("Sandbox: granted the AppContainer read access to %s in %.1f s", path,
                        time.perf_counter() - started)
        except OSError as exc:
            # Not fatal: a directory this user may not change can still be readable. The probe finds out.
            logger.info("Sandbox: could not grant the AppContainer read access to %s: %s", path, exc)


def _protect_run_dir(root: str, read_only: Iterable[str], run_sid: str) -> None:
    """Let the container use this run's directory: it may fill io, work and tmp, but not change the given files."""

    def allow(flags: str, mask: int) -> str:
        return "".join(f"(A;{flags};0x{mask:x};;;{sid})" for sid in (container_sid()[1], run_sid))

    # Protected: whatever else the temporary directory grants to others does not apply here.
    full = [f"(A;%s;FA;;;{sid})" for sid in ("SY", "BA", _own_sids()[0])]
    owner = "D:P" + "".join(full) % (("OICI",) * len(full))
    _write_dacl(root, owner + allow("", _READ_EXECUTE))
    for entry in list(os.scandir(root)):
        if entry.is_dir(follow_symlinks=False):
            _write_dacl(entry.path, owner + allow("", _ADD_CHILDREN) + allow("OICIIO", _MODIFY))
    for path in read_only:
        _write_dacl(path, "D:P" + "".join(full) % (("",) * len(full)) + allow("", _READ_EXECUTE))


# =============================================================================
# The process


class AppContainerProcess:
    """A process started in the AppContainer, with the part of subprocess.Popen's interface the sandbox uses."""

    def __init__(self, args: Sequence[str], process: int, job: int, pid: int) -> None:
        self.args = list(args)
        self.pid = pid
        self.returncode: int | None = None
        self._process, self._job = process, job

    def poll(self) -> int | None:
        return self._exited(0)

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        while True:
            # Slices, so Ctrl+C is not held up for the whole run.
            left = 1.0 if deadline is None else min(1.0, max(0.0, deadline - time.monotonic()))
            code = self._exited(int(left * 1000))
            if code is not None:
                return code
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout or 0.0)

    def kill(self) -> None:
        """End the process and everything it started."""
        _api().TerminateJobObject(self._job, 1)

    terminate = kill

    def _exited(self, wait_ms: int) -> int | None:
        if self.returncode is None and _api().WaitForSingleObject(self._process, wait_ms) == 0:
            code = wintypes.DWORD()
            _check(_api().GetExitCodeProcess(self._process, ctypes.byref(code)))
            self._reap_descendants()
            self.returncode = code.value
        return self.returncode

    def _reap_descendants(self) -> None:
        """Nothing the code left running may outlive the run or still write to files the parent is about to read."""
        self.kill()
        info = _JobAccounting()
        deadline = time.monotonic() + _REAP_TIMEOUT_S
        while time.monotonic() < deadline:
            _check(_api().QueryInformationJobObject(self._job, 1, ctypes.byref(info), ctypes.sizeof(info), None))
            if not info.ActiveProcesses:
                return
            time.sleep(0.005)
        logger.warning("Sandbox: %d process(es) of a finished run are still ending", info.ActiveProcesses)

    def __del__(self) -> None:
        # Not closed earlier: another thread may be waiting on them. Closing the job ends whatever is left in it.
        for handle in (self._process, self._job):
            _api().CloseHandle(handle)


def _create_job(memory_mb: int, cpu_s: float, max_processes: int) -> int:
    """A job object with the run's limits; it ends every process in it when its last handle closes."""
    api = _api()
    job = api.CreateJobObjectW(None, None)
    _check(job)
    limits = _ExtendedLimits()
    # PROCESS_TIME | ACTIVE_PROCESS | PROCESS_MEMORY | JOB_MEMORY | DIE_ON_UNHANDLED_EXCEPTION | KILL_ON_JOB_CLOSE
    limits.BasicLimitInformation.LimitFlags = 0x2 | 0x8 | 0x100 | 0x200 | 0x400 | 0x2000
    limits.BasicLimitInformation.PerProcessUserTimeLimit = int(cpu_s * 10_000_000)
    limits.BasicLimitInformation.ActiveProcessLimit = max_processes
    limits.ProcessMemoryLimit = limits.JobMemoryLimit = memory_mb * 1024 * 1024
    # No handles to other programs' windows, no clipboard, no system settings, global atoms, desktops or logging off.
    no_ui = wintypes.DWORD(0xFF)
    for kind, value in ((9, limits), (4, no_ui)):  # JobObjectExtendedLimitInformation, JobObjectBasicUIRestrictions
        if not api.SetInformationJobObject(job, kind, ctypes.byref(value), ctypes.sizeof(value)):
            error = ctypes.WinError(ctypes.get_last_error())
            api.CloseHandle(job)
            raise error
    return job


def launch(
    argv: Sequence[str],
    *,
    cwd: str,
    env: dict[str, str],
    stdout: Any,
    stderr: Any,
    run_sid: str,
    memory_mb: int,
    cpu_s: float,
    max_processes: int,
) -> AppContainerProcess:
    """Start a program in the AppContainer. Its standard output streams are the given files, its input is empty.

    The program may open what `run_sid` and the container's SID are both granted (see _protect_run_dir).
    """
    import msvcrt

    api = _api()
    me = api.GetCurrentProcess()
    inherited: list[int] = []
    job = token = 0
    attributes = None
    with open(os.devnull, "rb") as null:
        try:
            for stream in (null, stdout, stderr):
                copy = wintypes.HANDLE()
                source = msvcrt.get_osfhandle(stream.fileno())
                _check(api.DuplicateHandle(me, source, me, ctypes.byref(copy), 0, True, 2))  # SAME_ACCESS
                inherited.append(copy.value or 0)
            token = _restricted_token(run_sid)
            job = _create_job(memory_mb, cpu_s, max_processes)

            # The attribute list points into these objects, so they stay referenced until the process exists.
            security = _SecurityCapabilities(container_sid()[0], None, 0, 0)
            handles = (wintypes.HANDLE * len(inherited))(*inherited)
            jobs = (wintypes.HANDLE * 1)(job)
            size = ctypes.c_size_t()
            api.InitializeProcThreadAttributeList(None, 3, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(size.value)
            _check(api.InitializeProcThreadAttributeList(buffer, 3, 0, ctypes.byref(size)))
            attributes = buffer
            # PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, _HANDLE_LIST and _JOB_LIST
            for key, value in ((0x00020009, security), (0x00020002, handles), (0x0002000D, jobs)):
                _check(
                    api.UpdateProcThreadAttribute(
                        buffer, 0, key, ctypes.byref(value), ctypes.sizeof(value), None, None
                    )
                )

            startup = _StartupInfo()
            startup.cb = ctypes.sizeof(startup)
            startup.lpDesktop = _private_desktop()
            startup.dwFlags = 0x100  # STARTF_USESTDHANDLES
            startup.hStdInput, startup.hStdOutput, startup.hStdError = inherited
            startup.lpAttributeList = ctypes.addressof(buffer)
            pairs = sorted(env.items(), key=lambda pair: pair[0].upper())
            block = ctypes.create_unicode_buffer("".join(f"{key}={value}\0" for key, value in pairs) + "\0")
            # CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
            # DETACHED_PROCESS (a restricted process cannot connect to a console host, so CREATE_NO_WINDOW would fail)
            flags = 0x4 | 0x200 | 0x400 | 0x80000 | 0x8
            info = _ProcessInformation()
            command = ctypes.create_unicode_buffer(subprocess.list2cmdline(argv))
            _check(
                api.CreateProcessAsUserW(
                    token, argv[0], command, None, None, True, flags, block, cwd, ctypes.byref(startup),
                    ctypes.byref(info),
                )
            )
            process = AppContainerProcess(argv, info.hProcess, job, info.dwProcessId)
            job = 0  # the process object closes it
            try:
                _require_isolated(info.hProcess)
                _check(api.ResumeThread(info.hThread) != 0xFFFFFFFF)
            except BaseException:
                process.kill()
                raise
            finally:
                api.CloseHandle(info.hThread)
            return process
        finally:
            if attributes is not None:
                api.DeleteProcThreadAttributeList(attributes)
            for handle in (*inherited, job, token):
                if handle:
                    api.CloseHandle(handle)


def spawn(
    argv: Sequence[str],
    *,
    root: str,
    read_only: Iterable[str],
    cwd: str,
    env: dict[str, str],
    stdout: Any,
    stderr: Any,
    memory_mb: int,
    cpu_s: float,
    max_processes: int,
) -> AppContainerProcess:
    """The `spawn` step of runner.run_code: start this Python in the AppContainer, confined to the run directory."""
    env = dict(env)
    argv = list(argv)
    if argv[0] == sys.executable and getattr(sys, "_base_executable", None) not in (None, sys.executable):
        # A virtual environment's python.exe only starts the real one, which it cannot do from in here. Starting the
        # real one ourselves, with the variable that names the environment, is what multiprocessing does too.
        argv[0], env["__PYVENV_LAUNCHER__"] = sys._base_executable, sys.executable
    # Windows points LOCALAPPDATA, TEMP and TMP into the container's folder below the LOCALAPPDATA it is given, which
    # otherwise is a folder every run shares.
    env["LOCALAPPDATA"] = os.path.join(root, "tmp")
    os.makedirs(os.path.join(root, "tmp", "Packages", PROFILE_NAME, "AC", "Temp"), exist_ok=True)
    run_sid = _private_sid(secrets.token_hex(32))
    _protect_run_dir(root, read_only, run_sid)
    return launch(argv, cwd=cwd, env=env, stdout=stdout, stderr=stderr, run_sid=run_sid, memory_mb=memory_mb,
                  cpu_s=cpu_s, max_processes=max_processes)


# =============================================================================
# The probe

# Runs in the container without any of the bootstrap's guards. It reports what it could reach (nothing, or the
# container does not isolate) and fails when Python itself does not work in there.
_PROBE_CODE = """
import ctypes, json, os, socket, sys, winreg
canary, home, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
reached = []

def attempt(name, action, refusals=PermissionError):
    try:
        action()
    except refusals:
        return
    except OSError as exc:
        reached.append(f"{name} ({type(exc).__name__})")
    else:
        reached.append(name)

attempt("a file outside the run directory", lambda: open(canary).read())
attempt("writing outside the run directory", lambda: open(canary, "a").write("x"))
attempt("the user's home directory", lambda: os.listdir(home))
attempt("the user's registry", lambda: winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Software"))
attempt("a service on this computer", lambda: socket.create_connection(("127.0.0.1", port), 0.5),
        (PermissionError, TimeoutError))

def users_screen():
    if not ctypes.WinDLL("user32").OpenWindowStationW("WinSta0", False, 0x02000000):  # MAXIMUM_ALLOWED
        raise PermissionError

attempt("the user's screen and clipboard", users_screen)
import numpy
with open("probe.txt", "w") as fh:
    fh.write("x")
print(json.dumps({"reached": reached}))
"""

_probe_lock = threading.Lock()
_probe_result: tuple[bool, str] | None = None
_probe_again_at = 0.0  # when a check that did not come to an answer is made again


def retry_pause(took_s: float) -> float:
    """Seconds until a check that failed is made again. A slow one waits longer, so that the checks never take most of the
    time of a computer on which they always fail."""
    return max(30.0, 4.0 * took_s)


def appcontainer_available(*, refresh: bool = False) -> tuple[bool, str]:
    """Whether model-written code can run isolated on this machine: (available, reason).

    The first call grants the container read access to the Python runtime (seconds to a minute, once per machine) and
    starts a real child. An answer is kept for the life of this process. A check that did not come to one (too little
    memory, a slow start) means "not now": it is made again at a later use.
    """
    global _probe_result, _probe_again_at
    if sys.platform != "win32":
        return False, "AppContainers exist only on Windows"
    with _probe_lock:
        if _probe_result is None or refresh or time.monotonic() >= _probe_again_at:
            started = time.monotonic()
            try:
                _probe_result, _probe_again_at = _probe(), math.inf
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, isolation is not confirmed
                reason = str(exc) if isinstance(exc, _NoAnswer) else f"{type(exc).__name__}: {str(exc)[:200]}"
                _probe_result = False, f"the AppContainer check did not finish and is made again soon: {reason}"
                now = time.monotonic()
                _probe_again_at = now + retry_pause(now - started)
            logger.info("Sandbox: AppContainer isolation available=%s: %s", *_probe_result)
        return _probe_result


class _NoAnswer(RuntimeError):
    """The check says nothing about the isolation: its own process did not run to its end."""


def _probe() -> tuple[bool, str]:
    _grant_runtime()
    root = tempfile.mkdtemp(prefix=RUN_PREFIX)
    try:
        run = os.path.join(root, "run")
        work, io_dir, tmp = (os.path.join(run, name) for name in ("work", "io", "tmp"))
        for path in (work, io_dir, tmp):
            os.makedirs(path)
        script, out_path, err_path, canary = (
            os.path.join(io_dir, "probe.py"), os.path.join(io_dir, "out.txt"), os.path.join(io_dir, "err.txt"),
            os.path.join(root, "canary.txt"),
        )
        for path, text in ((script, _PROBE_CODE), (canary, "canary")):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            with open(out_path, "wb") as out_fh, open(err_path, "wb") as err_fh:
                process = spawn(
                    [sys.executable, "-I", script, canary, os.path.expanduser("~"), str(port)],
                    root=run, read_only=[script], cwd=work, env=allowlisted_env(run, tmp), stdout=out_fh,
                    stderr=err_fh, memory_mb=1024, cpu_s=_PROBE_TIMEOUT_S, max_processes=4,
                )
                try:
                    code = process.wait(_PROBE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(_REAP_TIMEOUT_S)
                    raise _NoAnswer("the test process did not finish in time") from None
            listener.setblocking(False)
            try:
                listener.accept()[0].close()
                return False, "the AppContainer does not cut off the network on this machine"
            except BlockingIOError:
                pass
        if code != 0:
            error = (read_capped(err_path, 2000, tail=True).strip().splitlines() or [f"exit code {code}"])[-1]
            raise _NoAnswer(f"Python did not run in the AppContainer: {error[:300]}")
        reached = json.loads(read_capped(out_path, 10_000))["reached"]
        if reached:
            return False, "the AppContainer does not isolate on this machine; it reached " + ", ".join(reached)
        return True, "a test process was refused files, the registry, the screen and the network"
    finally:
        rmtree(root)


class AppContainerBackend:
    """Runs model-written Python in the runner.py child process, started inside the AppContainer."""

    name = "appcontainer"
    os_isolated = True

    def supports(self, engine: str) -> bool:
        return engine == ENGINE_PYTHON

    def run(self, request: ExecutionRequest) -> dict[str, Any]:
        available, reason = appcontainer_available()
        if not available:
            return empty_report("failed", f"the appcontainer backend is not available: {reason}")
        return run_python(request, spawn=spawn)


__all__ = ["AppContainerBackend", "AppContainerProcess", "PROFILE_NAME", "appcontainer_available", "grant_read",
           "spawn"]
