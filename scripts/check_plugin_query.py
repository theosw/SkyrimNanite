"""Check a built SkyrimNanite.dll's metadata and Query filter without starting the game.

    python -I scripts/check_plugin_query.py out/build/default/stage/Release/SKSE/Plugins/SkyrimNanite.dll

Add --vr for a DLL built with SNAN_VR, which also admits Skyrim VR 1.4.15.

1. Reads the exported SKSEPlugin_Version record from the file (no code runs): name, flags, compatible list.
2. Calls SKSEPlugin_Query with a stand-in SKSE interface for the supported runtimes and nearby
   rejected versions, including GOG's fourth field. AE loaders can go directly to SKSEPlugin_Load.
   This test never calls Load, installs game hooks or creates a graphics device.
"""
from __future__ import annotations

import ctypes as ct
import struct
import sys
from pathlib import Path

ADMITTED = {(1, 5, 97, 0), (1, 6, 640, 0), (1, 6, 659, 1), (1, 6, 1130, 0),
            (1, 6, 1170, 0), (1, 6, 1179, 1), (1, 7, 104, 0)}
VR = (1, 4, 15, 1)  # SKSEVR sets the fourth field too
REFUSED = [(1, 5, 80, 0), (1, 6, 317, 0), (1, 6, 353, 0), (1, 6, 629, 0), (1, 6, 640, 1), (1, 6, 659, 0),
           (1, 6, 1129, 0), (1, 6, 1130, 1), (1, 6, 1131, 0),
           (1, 6, 1170, 1), (1, 6, 1179, 0), (1, 7, 99, 0), (1, 4, 15, 0), VR, (1, 7, 104, 1),
           (1, 7, 103, 0), (1, 7, 105, 0), (1, 6, 659, 2), (1, 6, 1179, 2)]


def pack_skse(v):
    # skse64_common/skse_version.h MAKE_EXE_VERSION_EX: major<<24 | minor<<16 | (build & 0xFFF)<<4 | sub & 0xF
    major, minor, build, sub = v
    return (major << 24) | (minor << 16) | ((build & 0xFFF) << 4) | (sub & 0xF)


FORBIDDEN_VR_IMPORTS = ("openvr_api", "vrclient", "libovr", "openxr_loader")


def imported_dlls(path: Path) -> list[str]:
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    import_rva, import_size = struct.unpack_from("<II", data, opt + 120)
    if not import_rva or not import_size:
        return []
    sections = []
    for i in range(nsec):
        o = opt + opt_size + 40 * i
        vsize, rva, rsize, raw = struct.unpack_from("<IIII", data, o + 8)
        sections.append((rva, max(vsize, rsize), raw))

    def off(rva):
        for s_rva, size, raw in sections:
            if s_rva <= rva < s_rva + size:
                return raw + rva - s_rva
        raise ValueError(hex(rva))

    dlls = []
    pos = off(import_rva)
    while pos + 20 <= len(data):
        orig_thunk, stamp, fwd, name_rva, thunk = struct.unpack_from("<IIIII", data, pos)
        if not (orig_thunk or stamp or fwd or name_rva or thunk):
            break
        n = off(name_rva)
        dlls.append(data[n:data.index(b"\0", n)].decode("ascii", errors="replace"))
        pos += 20
    return sorted(set(dlls))


def exported_version_record(path: Path) -> dict:
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt_size = struct.unpack_from("<H", data, pe + 20)[0]
    opt = pe + 24
    export_rva = struct.unpack_from("<I", data, opt + 112)[0]
    sections = []
    for i in range(nsec):
        o = opt + opt_size + 40 * i
        vsize, rva, rsize, raw = struct.unpack_from("<IIII", data, o + 8)
        sections.append((rva, max(vsize, rsize), raw))

    def off(rva):
        for s_rva, size, raw in sections:
            if s_rva <= rva < s_rva + size:
                return raw + rva - s_rva
        raise ValueError(hex(rva))

    e = off(export_rva)
    nfunc, nnames, afuncs, anames, aords = struct.unpack_from("<IIIII", data, e + 20)
    exports = {}
    for i in range(nnames):
        name_rva = struct.unpack_from("<I", data, off(anames) + 4 * i)[0]
        name = data[off(name_rva):data.index(b"\0", off(name_rva))].decode()
        ordinal = struct.unpack_from("<H", data, off(aords) + 2 * i)[0]
        exports[name] = struct.unpack_from("<I", data, off(afuncs) + 4 * ordinal)[0]
    rec = off(exports["SKSEPlugin_Version"])
    data_version, plugin_version = struct.unpack_from("<II", data, rec)
    name = data[rec + 8:rec + 8 + 256].split(b"\0", 1)[0].decode()
    ex, flags = struct.unpack_from("<II", data, rec + 8 + 256 + 256 + 252)
    compat = [c for c in struct.unpack_from("<16I", data, rec + 8 + 256 + 256 + 252 + 8) if c]
    return {"exports": sorted(exports), "dataVersion": data_version, "pluginVersion": plugin_version, "name": name,
            "versionIndependenceEx": ex, "versionIndependence": flags, "compatibleVersions": compat}


class SKSEInterface(ct.Structure):
    _fields_ = [("skseVersion", ct.c_uint32), ("runtimeVersion", ct.c_uint32), ("editorVersion", ct.c_uint32),
                ("isEditor", ct.c_uint32), ("QueryInterface", ct.c_void_p), ("GetPluginHandle", ct.c_void_p),
                ("GetReleaseIndex", ct.c_void_p), ("GetPluginInfo", ct.c_void_p)]


class PluginInfo(ct.Structure):
    _fields_ = [("infoVersion", ct.c_uint32), ("name", ct.c_char_p), ("version", ct.c_uint32)]


def main(argv) -> int:
    path = Path(argv[1]).resolve()
    admitted = ADMITTED | {VR} if "--vr" in argv[2:] else ADMITTED
    refused = [v for v in REFUSED if v not in admitted]
    rec = exported_version_record(path)
    imports = imported_dlls(path)
    print(rec)
    print({"imports": imports})
    failures = []
    for dll_name in imports:
        low = dll_name.lower()
        if any(bad in low for bad in FORBIDDEN_VR_IMPORTS):
            failures.append(f"unexpected VR-only import {dll_name}")
    for need in ("SKSEPlugin_Load", "SKSEPlugin_Query", "SKSEPlugin_Version"):
        if need not in rec["exports"]:
            failures.append(f"missing export {need}")
    if rec["name"] != "SkyrimNanite" or rec["dataVersion"] != 1:
        failures.append("bad version record")
    # Post-AE Address Library, format 5 and post-1.6.629 structs. Load enforces the exact pairs.
    if rec["versionIndependence"] != 0b101 or not rec["versionIndependenceEx"] & 0b10 or rec["compatibleVersions"]:
        failures.append("unexpected version independence flags")

    dll = ct.WinDLL(str(path))
    query = dll.SKSEPlugin_Query
    query.argtypes = [ct.POINTER(SKSEInterface), ct.POINTER(PluginInfo)]
    query.restype = ct.c_bool
    for v in sorted(admitted) + refused:
        for editor in (0, 1):
            iface = SKSEInterface(0x02020060, pack_skse(v), 0, editor)
            info = PluginInfo()
            got = bool(query(ct.byref(iface), ct.byref(info)))
            want = v in admitted and not editor
            status = "ok" if got == want else "WRONG"
            if got != want:
                failures.append(f"{'.'.join(map(str, v))} editor={editor}: {got}")
            if got and (info.infoVersion != 1 or info.name != b"SkyrimNanite" or info.version != rec["pluginVersion"]):
                failures.append(f"Query metadata differs from SKSEPlugin_Version on {v}")
            if not editor:
                print(f"{status:5} {'.'.join(map(str, v)):12} query={got} name={info.name}")
    print("FAIL:\n  " + "\n  ".join(failures) if failures else f"PASS: {2 * (len(admitted) + len(refused))} Query cases")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
