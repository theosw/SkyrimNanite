"""Build a self-contained SkyrimNanite mod (one or more worldspaces) from an MO2 profile without launching MO2."""

import argparse
import configparser
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
WORLD = "0000003C"
PLUGIN = Path("SKSE/Plugins")
SHADERS = Path("SkyrimNanite/Shaders")
CACHE_ROOT = PLUGIN / "SkyrimNanite/Cache"
CACHE = CACHE_ROOT / WORLD
REUSE_INDICES = ("geometry.sidx", "diffuse.sidx", "normal.sidx")
# SHA-256 of the sorted, newline-terminated leaf names only. The complete
# object grid matters here. A smaller set with the same visible area failed.
STOCK_OBJECT_GRID = "42fa8f549a2d48bd5a423a25c053dd81a4910706c2439298a24fde0157b460e5"
# A valid name and a NIF header can survive truncation or an edited archive.
# Allow only sets verified against local stock files in the private test.
STOCK_OBJECT_HASHES = frozenset({"fc88058bb8c175f11af7fa6a66bceb096b79b5cea6005af16c5625e396ef4d9b"})
STOCK_OBJECTS = Path("meshes/terrain/tamriel/objects")
GROUND_NOISE = Path("textures/terrain/noise.dds")
# (Diffuse, normal) SHA-256 pairs from retail and Cleaned Skyrim SE Textures.
# An alternate texture, even on just one member, is not a registered input.
CITY_SHEETS = {
    "wrbuildingslod01": {
        ("e327669a8270df7337a63e74b882c9ae4ba303044bb72d18ca4c38a7a009d3f9",
         "ccbdf8a657b87b30d700da29fc880c8c95295011e2695e80ce8bc91b9096a2ad"),
        ("53a82facc940c95a11acfca28cd804ea58fea6d3323825d8d737b21141145ae9",
         "00e391b2b98ad3fb553d07fba68f084c90babb8ad7cc22238b53772d473c5114"),
    },
    "wrbuildingslod02": {
        ("0810326f47ffb0c86a64690c25cfb35f4b88ab9b88f58e59122e41fba070a3cc",
         "e9112d33dd218226bed97b3d682ee6cf1a39a7e95c1f61849ecf34719c4a59ad"),
        ("3f8c615806c89b2e1d017c5906c8e39995570ad6daa7e643e81d6d68cb2d3057",
         "c814237708e75c268827c836ddda9501ed4bcf99cd38cce889c2ab5420f3e1c8"),
    },
}
HIGH_DETAIL = {
    "DistantRenderScale": "1.0", "ErrorThresholdPx": "2.0",
    "SceneDepthHiZ": "true", "EnableGrassLOD": "true", "TerrainShadows": "true",
    "ENBLighting": "true", "ENBShading": "true", "GroundShadows": "true",
    "RepairWaterHorizon": "true", "MatchImageFog": "true",
    "PreserveNativeDepthTies": "true",
    "OpaqueDetail": "2", "GrassMaxDistance": "47000",
}
REQUIRED_SHADERS = (
    "HiZBuildCS.hlsl", "StereoCommon.hlsli", "NaniteCommon.hlsli", "NaniteComposite.hlsl",
    "NaniteCullCS.hlsl", "NaniteBvhCullCS.hlsl", "NaniteDiffuse.hlsli", "NaniteDraw.hlsl",
    "NaniteSwRasterCS.hlsl", "NvAtomic64.hlsli", "NaniteVisResolve.hlsl",
    "NaniteVisCommon.hlsli", "NaniteVisWrite.hlsl", "NaniteVisTileClassifyCS.hlsl", "NaniteVisBinResolve.hlsl",
    "NaniteFx.hlsl", "NaniteGrass.hlsl", "NaniteShadowCS.hlsl",
    "NaniteShadowDagCS.hlsl", "NaniteShadowDagDraw.hlsl", "NaniteShadowMultiViewCS.hlsl",
    "NaniteShadowSwRasterCS.hlsl", "NaniteShadowVsm.hlsl", "NaniteSunShadowDag.hlsl",
    "NanitePlacement.hlsli", "NaniteShadowDraw.hlsl", "StreamScatterCS.hlsl", "NaniteBitstreamDecodeCS.hlsl",
    "NaniteDecodedCacheCS.hlsl",
    "DistantSun.hlsl", "DistantSun.hlsli", "NativeSunMask.hlsl", "LandPass.hlsl", "CellTransition.hlsl",
    "NativeDepthCS.hlsl", "CommunityLighting.hlsl", "NativeSurface.hlsli",
    "VirtualTerrain.hlsl", "VirtualTerrainMaterial.hlsli",
)
VIRTUAL_TERRAIN_FILES = ("world.svt", "world.svm", "terrain-diffuse.satl", "terrain-normal.satl")


def cache_dir(world_hex):
    return CACHE_ROOT / world_hex


def normal_atlas_file(cache):
    for name in ("normal.satl", "tamriel_normal.satl"):
        if (cache / name).is_file():
            return name
    return None


def parse_world_hex(spec):
    """Parse an explicit 0x... or 8-hex FormID into canonical 8-char uppercase hex, or None for an EditorID."""
    text = spec.strip()
    if not text:
        raise ValueError("Empty --worldspace value.")
    raw = text
    if raw.startswith(("0x", "0X")):
        digits = raw[2:]
        if not digits or len(digits) > 8 or not re.fullmatch(r"[0-9a-fA-F]+", digits):
            raise ValueError(f"Invalid hex worldspace FormID: {spec!r}")
        value = int(digits, 16)
        if not value:
            raise ValueError(f"Invalid zero worldspace FormID: {spec!r}")
        return f"{value:08X}"
    if len(raw) == 8 and re.fullmatch(r"[0-9a-fA-F]{8}", raw):
        value = int(raw, 16)
        if not value:
            raise ValueError(f"Invalid zero worldspace FormID: {spec!r}")
        return f"{value:08X}"
    return None


def enumerate_worldspaces(scan, common):
    result = subprocess.run([scan, *common, "--list-worlds", "--json"], capture_output=True, text=True)
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        raise ValueError(f"Worldspace discovery failed with exit code {result.returncode}: {detail}")
    try:
        worlds = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON from snan_scan_world --list-worlds: {error}") from error
    if not isinstance(worlds, list):
        raise ValueError("Expected a JSON list from snan_scan_world --list-worlds")
    return worlds


def format_worldspaces(worlds):
    lines = ["FormID    LOD  Refs     Cells  Land  EditorID (Owner)"]
    for w in worlds:
        mark = "yes" if w.get("lod_candidate") else "no"
        note = " [out-of-window]" if w.get("out_of_window") else ""
        lines.append(
            f"{w['form_id']}  {mark:<3}  {w.get('refs', 0):7d}  {w.get('cells', 0):5d}  "
            f"{w.get('land_cells', 0):4d}  {w.get('editor_id', '')} ({w.get('owner_plugin', '')}){note}"
        )
    return "\n".join(lines)


def resolve_world_targets(args, scan, common):
    """Resolve CLI worldspace options into [(world_hex, editor_id, allow_empty_skip), ...]."""
    if args.list_worldspaces:
        worlds = enumerate_worldspaces(scan, common)
        print(format_worldspaces(worlds))
        return None
    if args.all_worldspaces:
        worlds = enumerate_worldspaces(scan, common)
        exclude_ids = set()
        exclude_edids = set()
        for spec in args.exclude_worldspace:
            parsed = parse_world_hex(spec)
            if parsed is not None:
                exclude_ids.add(parsed)
            else:
                exclude_edids.add(spec.strip().casefold())
        min_refs = args.min_refs if args.min_refs is not None else 1
        targets = []
        for w in worlds:
            fid = str(w["form_id"]).upper()
            edid = str(w.get("editor_id", ""))
            if not w.get("lod_candidate"):
                continue
            if int(w.get("refs", 0)) < min_refs:
                continue
            if fid in exclude_ids or (edid and edid.casefold() in exclude_edids):
                continue
            targets.append((fid, edid, fid != WORLD))
        if not targets:
            raise ValueError("No eligible exterior worldspaces found for --all-worldspaces.")
        return targets
    if not args.worldspace:
        return [(WORLD, "Tamriel", False)]
    parsed_specs = [(spec, parse_world_hex(spec)) for spec in args.worldspace]
    worlds = None
    if any(fid is None for _, fid in parsed_specs):
        worlds = enumerate_worldspaces(scan, common)
    by_id = {str(w["form_id"]).upper(): str(w.get("editor_id", "")) for w in (worlds or ())}
    by_edid = {}
    for w in (worlds or ()):
        edid = str(w.get("editor_id", ""))
        if edid:
            by_edid.setdefault(edid.casefold(), []).append((str(w["form_id"]).upper(), edid))
    targets = []
    seen = set()
    for spec, fid in parsed_specs:
        if fid is not None:
            edid = by_id.get(fid, "Tamriel" if fid == WORLD else "")
        else:
            matches = by_edid.get(spec.strip().casefold(), [])
            if not matches:
                raise ValueError(f"Unknown worldspace {spec!r}. Use --list-worldspaces to inspect available worlds.")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous worldspace EditorID {spec!r}; pass its 8-hex FormID instead.")
            fid, edid = matches[0]
        if fid not in seen:
            seen.add(fid)
            targets.append((fid, edid, False))
    return targets


def component(value):
    # MO2 folder names must not turn into absolute paths, device names or ADS.
    reserved = os.path.isreserved(value) if hasattr(os.path, "isreserved") else PureWindowsPath(value).is_reserved()
    if (not value.strip() or value.endswith((" ", ".")) or reserved
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)):
        raise ValueError(f"Expected one Windows folder name, got {value!r}")
    return value


def require_file(path, hint):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty file: {path}. {hint}")


def payload(build_dir, *, require_scanner=True):
    # Resolve both halves together. Never mix a kit with the source checkout's DLL.
    if build_dir is None and ((ROOT / "template").exists() or (ROOT / "tools").exists()
                              or not (ROOT / "src/viewer").is_dir()):
        tools = ROOT / "tools"
        stage = ROOT / "template" / PLUGIN
        hint = "Extract the entire release archive, keeping tools, scripts and template together."
    else:
        build = (build_dir or ROOT / "out/build/default").resolve()
        tools = build / "Release"
        stage = build / "stage/Release" / PLUGIN
        hint = "Run cmake --build --preset release or specify the CMake output folder with --build-dir."
    # The kit also offers the standalone scanner for world discovery.
    scan = tools / "snan_scan_world.exe"
    if require_scanner:
        require_file(scan, hint)
    cook = tools / "snan_cook_world.exe"
    for file in (cook, stage / "SkyrimNanite.dll", stage / "SkyrimNanite.ini"):
        require_file(file, hint)
    for name in REQUIRED_SHADERS:
        require_file(stage / SHADERS / name, hint)
    return scan, cook, stage


def grass_lod_tool(cook):
    tool = cook.with_name("snan_grass_lod.exe")
    require_file(tool, "Extract the complete kit or rebuild the Release tools for --grass-lod.")
    return tool


def season_tool(cook):
    tool = cook.with_name("snan_add_season.exe")
    require_file(tool, "Extract the complete kit or rebuild the Release tools for --seasons.")
    return tool


def plugin_ini(raw, settings):
    """Render staged [SkyrimNanite] settings without changing the input template."""
    keys = {key.casefold(): key for key in settings}
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    lines = raw.decode(encoding).splitlines(keepends=True)
    assignment = re.compile(r"([ \t]*([^ \t;#=]+)[ \t]*=[ \t]*)[^ \t;#\r\n]*")
    section = None
    active = False
    changed = set()
    for i, line in enumerate(lines):
        header = re.match(r"\s*\[([^]]+)\]", line)
        if header:
            active = header[1].strip().casefold() == "skyrimnanite"
            if active:
                if section is not None:
                    raise ValueError("Duplicate [SkyrimNanite] sections in template INI")
                section = i
        elif active and (match := assignment.match(line)):
            key = keys.get(match[2].casefold())
            if key is None:
                continue
            if key in changed:
                raise ValueError(f"Duplicate {key} in template INI")
            tail = line[match.end():]
            if tail.strip() and not tail.lstrip().startswith((";", "#")):
                raise ValueError(f"Invalid {key} assignment in template INI")
            lines[i] = match[1] + settings[key] + tail
            changed.add(key)
    if section is None:
        raise ValueError("Missing [SkyrimNanite] section in template INI")
    if len(changed) < len(settings):
        newline = "\r\n" if b"\r\n" in raw else "\n"
        if not lines[section].endswith(("\r", "\n")):
            lines[section] += newline
        lines[section + 1:section + 1] = [f"{k}={v}{newline}" for k, v in settings.items() if k not in changed]
    return "".join(lines).encode(encoding)


def set_plugin_bool(path, key, enabled):
    path.write_bytes(plugin_ini(path.read_bytes(), {key: "true" if enabled else "false"}))


def instance_base(instance):
    for candidate in (instance, instance / "MODS"):
        if (candidate / "profiles").is_dir() and (candidate / "mods").is_dir():
            return candidate
    raise ValueError(
        f"Cannot find mods and profiles under {instance}. Point --instance at the folder containing "
        "both directories, or at the Nolvus instance root containing MODS. "
        "Do not select the MO2 executable, a profile folder or the game Data folder."
    )


def profile_names(base):
    return sorted((p.name for p in (base / "profiles").iterdir() if p.is_dir()), key=str.casefold)


def profile_hashes(profile):
    result = {}
    for name in ("modlist.txt", "plugins.txt", "loadorder.txt"):
        file = profile / name
        if name == "loadorder.txt" and not file.exists():
            continue
        if not file.is_file():
            raise ValueError(f"Missing profile file: {file}. Check --profile and save the mod list in MO2 first.")
        result[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return result


def projected_snow_prefs(profile):
    """Use the simple snow projector only with an explicit local Display setting."""
    path = profile / "SkyrimPrefs.ini"
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
        cfg.read_string("\n".join(line.lstrip() for line in raw.decode("utf-8-sig").splitlines()))
        display = [s for s in cfg.sections() if s.strip().casefold() == "display"]
        if (len(display) == 1 and "benableimprovedsnow" not in cfg.defaults()
                and cfg.get(display[0], "bEnableImprovedSnow", fallback="") == "0"):
            return hashlib.sha256(raw).hexdigest()
    except (OSError, UnicodeError, configparser.Error):
        pass
    return None


def check_name(destination, base, installing):
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Refusing to replace {destination}. Choose a different New mod name (--name).")
    if installing:
        # A previously deleted mod could still be enabled in a profile.
        for listing in (base / "profiles").glob("*/modlist.txt"):
            for line in listing.read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("+") and line[1:].casefold() == destination.name.casefold():
                    raise ValueError(f"Name already enabled in {listing}. Choose a different New mod name (--name).")


def read_fields(stream, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(stream.read(layout.size))


def read_string(stream):
    size, = read_fields(stream, "I")
    if size > 65535:
        raise ValueError("Invalid SMAN/SATL string size")
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("Truncated SMAN/SATL string")
    return data


def check_snow_materials(data, layers=False):
    """Check SnowLodMaterial (scale, bias, noise tiling) or SnowLayerMaterial records (and bump scale)."""
    size = 16 if layers else 12
    if not data or len(data) % size:
        raise ValueError("Incorrect world cache length: truncated snow material")
    for scale, bias, noise, *bumps in struct.iter_unpack("<4f" if layers else "<3f", data):
        if not (0 <= scale <= 4095 / 1024 and -1 <= bias <= 4095 / 1024 - 1.25 and 1 <= noise <= 4095
                and all(0 <= x <= 16 for x in bumps)):
            raise ValueError("Invalid SWLD snow material")


def inspect_city_houses(stream, offset, placements, order, paths, kinds):
    """Read a bounded house table and require the original static use to survive."""
    head = stream.read(12)
    if len(head) != 12:
        raise ValueError("Truncated SWLD house header")
    count, digest = struct.unpack("<IQ", head)
    if not 1 <= count <= 32:
        raise ValueError("Invalid standalone house count")
    records = stream.read(96 * count)
    if len(records) != 96 * count or stream.read(1) or xxh64(records, order) != digest:
        raise ValueError("Incorrect standalone house length or checksum")
    ids, positions, sites, sources, witnesses = set(), [], {}, {}, set()
    folder = "meshes\\architecture\\whiterun\\wrbuildings\\"
    previous = 0

    def near(a, b):
        return all(abs(x - y) <= 128 for x, y in zip(a, b))

    for row in struct.iter_unpack("<4I7f2i5I3fIQ", records):
        ref, base, mesh, world, x, y, z, pitch, roll, yaw, size, cx, cy = row[:13]
        flags, parent, parent_flags, kind, lod, lx, ly, lz, exemplar, source = row[13:]
        # This packager accepts only standard Tamriel (Skyrim.esm in slot zero).
        if (not previous < ref < (1 << 24) or not 0 < base < (1 << 24) or ref == base or
                world != 0x1a26f or not exemplar or not source or mesh >= len(paths) or kinds[mesh] or
                flags & ~0x40000 or any((parent, parent_flags, kind, lod, lx, ly, lz, pitch, roll)) or
                size != 1 or not all(map(math.isfinite, (x, y, z, yaw))) or
                (math.floor(x / 4096), math.floor(y / 4096)) != (cx, cy)):
            raise ValueError("Invalid standalone house ownership or transform")
        path = paths[mesh]
        stem = path[len(folder):-4]
        if (not path.startswith(folder) or not path.endswith(".nif") or "lod" in stem or "house" not in stem or
                not re.fullmatch(r"wr[a-z0-9]*[0-9]", stem) or
                path[:-4] + "lod.nif" in paths or path[:-4] + "_lod.nif" in paths):
            raise ValueError("Invalid standalone house path or existing LOD")
        pos = (x, y, z)
        if any(near(pos, other) for other in positions) or sources.setdefault(mesh, source) != source:
            raise ValueError("Conflicting standalone house proposals")
        ids.add(ref)
        positions.append(pos)
        sites.setdefault(mesh, []).append(pos)
        witnesses.add((exemplar, base, mesh))
        previous = ref

    # Second bounded pass only for v4. Do not build an in-memory primary ID index.
    stream.seek(offset)
    for start in range(0, placements, 4096):
        length = 84 * min(4096, placements - start)
        block = stream.read(length)
        if len(block) != length:
            raise ValueError("Truncated primary placements")
        for row in struct.iter_unpack("<4I3f24x4I16x", block):
            ref, base, mesh, world, x, y, z, flags, parent, parent_flags, kind = row
            if ref in ids or (mesh in sites and any(near((x, y, z), pos) for pos in sites[mesh])):
                raise ValueError("Standalone house conflicts with a native placement")
            if world == 60 and not (kind or parent or parent_flags or flags & 0x820):
                witnesses.discard((ref, base, mesh))
    if witnesses:
        raise ValueError("Missing retained Tamriel static for standalone house")
    return count, sources


def inspect_landscape(cache, args):
    """Verify SMTL structure and names before cross-checking placements and cooked geometry."""
    path = cache / "world.smtl"
    row = struct.Struct("<IIQII272s272s")
    if path.is_symlink() or not 32 <= path.stat().st_size <= 36 + row.size * 65536:
        raise ValueError("Invalid landscape table length or link")
    with (cache / "world.swld").open("rb") as stream:
        _, _, order, world, count = read_fields(stream, "4sIQ2I")
    with path.open("rb") as stream:
        magic, version, identity, target, slots, digest = read_fields(stream, "4sIQIIQ")
        color = stream.read(4) if version == 2 else b""
        body = stream.read()
    seed = xxh64(color, order) if color else order
    if ((magic, identity, target) != (b"SMTL", order, world) or version not in (1, 2)
            or slots > 65536 or slots * row.size != len(body) or digest != xxh64(body, seed)):
        raise ValueError("Invalid landscape table identity, length or checksum")
    colors = set(atlas_layout(cache / "diffuse.satl", 0, args)[0][1:])
    norm_name = normal_atlas_file(cache)
    if not norm_name:
        raise ValueError("The cook wrote no normal atlas, which the landscape textures need.")
    normals = set(atlas_layout(cache / norm_name, 1, args)[0][1:])
    bases, sources = {}, {}
    previous = (0, 0)
    materials = 0
    for base, mesh, source, slot, width, diffuse, normal in row.iter_unpack(body):
        if (not base or (base, slot) <= previous or mesh >= count or not source or not slot < width <= 256
                or sources.setdefault(mesh, (source, width)) != (source, width)):
            raise ValueError("Invalid landscape material slot or mesh")
        previous = (base, slot)
        if base not in bases:
            materials += width
        if materials > 262144 or bases.setdefault(base, mesh) != mesh:
            raise ValueError("Invalid landscape material range")
        for field, names in ((diffuse, colors), (normal, normals)):
            name, sep, padding = field.partition(b"\0")
            if (not sep or any(padding) or name not in names or name != name.lower()
                    or not name.startswith(b"textures\\") or not name.endswith(b".dds") or name.endswith(b"_msn.dds")
                    or any(part in name for part in (b"\\.", b"..", b"\\\\"))
                    or any(c < 32 or c > 126 or c in b'/:*?|"<>' for c in name)):
                raise ValueError("Invalid or missing landscape texture")
    report = dict(slots=slots, bases=len(bases), materials=materials, meshes=len(sources), placements=0)
    if version == 2:
        if len(color) != 4 or color[3] != 255 or b"textures\\effects\\projectednoise.dds" not in colors:
            raise ValueError("Invalid projected snow material or missing noise")
        report["projected_snow_rgb"] = list(color[:3])
    return bases, sources, report


def parent_mesh_visible(path):
    """Mirror SceneBuilder's ordinary placement path filter before checking XESP."""
    path = path.lower().replace("/", "\\")
    name = path.rsplit("\\", 1)[-1]
    return not ("marker" in name or "windowglow" in name or "\\markers\\" in path
                or "\\effects\\" in path or path.startswith("effects\\")
                or path == r"meshes\nat\mist.nif" or (path.startswith("meshes\\sky\\") and "cloud" in name))


def inspect_meshes(cache, *, expected_world=int(WORLD, 16), allow_city_houses=True, landscape=None,
                   parent_links=None, diffuse_warnings=None):
    """Check SWLD v1–v5 and SMAN v1 counts and sizes of all referenced SNAN files."""
    with (cache / "world.swld").open("rb") as stream:
        magic, version, order, world, count, placements = read_fields(stream, "4sIQ3I")
        if magic != b"SWLD" or version not in (1, 2, 3, 4, 5) or world != expected_world or not placements:
            raise ValueError(f"Invalid or empty world scan (expected {expected_world:08X})")
        paths, kinds = [], []
        for _ in range(count):
            kinds.append(read_fields(stream, "I")[0])
            paths.append(read_string(stream).decode("utf-8", errors="replace"))
        # Primary placement records have the same layout in all versions.
        offset = stream.tell()
        refs = [0] * count
        examples = [None] * count
        pending_links = {}
        bases, sources, report = landscape or ({}, {}, None)
        seen = set()
        changed = 0
        for start in range(0, placements, 4096):
            length = 84 * min(4096, placements - start)
            block = stream.read(length)
            if len(block) != length:
                raise ValueError("Incorrect world cache length")
            for ref, base, index, x, y, parent, flags, kind in struct.iter_unpack("<III32xii4xIII16x", block):
                if index >= count:
                    raise ValueError("Invalid world placement mesh index")
                if parent_links is not None and (parent or flags):
                    pending_links.setdefault(index, []).append((ref, base, x, y, parent, flags, paths[index]))
                if base in bases:
                    if kind or bases[base] != index:
                        raise ValueError("Landscape material disagrees with placement")
                    seen.add(base)
                    changed += 1
                if not refs[index]:
                    examples[index] = (ref, base, x, y)
                refs[index] += 1
        if len(seen) != len(bases):
            raise ValueError("Unreferenced landscape material base")
        if report is not None:
            report["placements"] = changed
        snow = read_fields(stream, "I")[0] if version >= 2 else 0
        if report and "projected_snow_rgb" in report and not snow:
            raise ValueError("Projected snow material without snow records")
        house_sources = {}
        if version >= 2:
            stream.seek(12 * snow, 1)
        if version >= 3:
            check_snow_materials(stream.read(12))
        if version == 5:
            check_snow_materials(stream.read(16 * snow), layers=True)
        size = (cache / "world.swld").stat().st_size
        if version == 4 or (version == 5 and stream.tell() < size):
            if not allow_city_houses:
                raise ValueError("Standalone houses require --city-buildings")
            houses, house_sources = inspect_city_houses(stream, offset, placements, order, paths, kinds)
            placements += houses
        elif stream.tell() != size:
            raise ValueError("Incorrect world cache length")
    meshes = {}
    failed = []
    with (cache / "world.sman").open("rb") as stream:
        if read_fields(stream, "4s2I") != (b"SMAN", 1, count):
            raise ValueError("Manifest does not match the world scan")
        for index in range(count):
            status, source_hash, _, _, size, width, clusters = read_fields(stream, "I4Q2I")
            if index in sources and (status not in (0, 1) or not size or not clusters
                                     or sources[index] != (source_hash, width)
                                     or not paths[index].startswith("meshes\\landscape\\")
                                     or not paths[index].endswith(".nif")):
                raise ValueError("Landscape material disagrees with mesh source")
            relative = read_string(stream).decode("ascii")
            reason = read_string(stream).decode("utf-8", errors="replace")
            suspicious = []
            for role in range(2):  # diffuse and normal path lists
                length, = read_fields(stream, "I")
                for _ in range(length):
                    path = read_string(stream)
                    # A useful diagnostic for unrecognised distortion cards.
                    # Mod authors can name diffuse textures freely, so a suffix
                    # alone must never decide which surfaces are rendered.
                    if (diffuse_warnings is not None and role == 0
                            and path.lower().endswith((b"_n.dds", b"_msn.dds"))):
                        suspicious.append(path.decode("utf-8", errors="replace"))
            if index in house_sources and (status not in (0, 1) or source_hash != house_sources[index]):
                raise ValueError("Missing or changed standalone house mesh in manifest")
            if status == 3:
                entry = {"mesh": paths[index], "placements": refs[index],
                         "reason": reason or "Unspecified cooker failure"}
                if examples[index] is not None:
                    ref, base, x, y = examples[index]
                    entry["example"] = {"cooked_ref": f"{ref:08X}", "cooked_base": f"{base:08X}", "cell": [x, y]}
                failed.append(entry)
            elif status != 2:  # skipped non-renderable
                stem = f"meshes/{source_hash:016x}"
                if status not in (0, 1) or relative not in (stem + ".snan", stem + "-rest.snan"):
                    raise ValueError(f"Invalid cooked mesh entry: {relative!r}")
                if not size or (cache / relative).stat().st_size != size:
                    raise ValueError(f"Invalid mesh size: {relative}")
                meshes[relative] = size
                if suspicious and refs[index] and parent_mesh_visible(paths[index]):
                    diffuse_warnings.append(dict(mesh=paths[index], placements=refs[index], textures=suspicious))
                # Fresh cooks strip pure alpha-blend FX and mark empty meshes skipped.
                if index in pending_links and parent_mesh_visible(paths[index]):
                    parent_links.extend(pending_links[index])
        if stream.read(1) or not meshes:
            raise ValueError("Invalid manifest or no renderable geometry")
    return meshes, placements, failed, snow


def atlas_layout(path, kind, args):
    """Validate the BC3 headers and complete mip-chain length before publication."""
    with path.open("rb") as stream:
        magic, version, size, actual_kind, fmt, count = read_fields(stream, "4s5I")
        if ((magic, size, actual_kind, fmt) != (b"SATL", args.atlas_size, kind, 1)
                or version != (3 if count > 2048 else 2) or not 1 <= count <= args.max_atlas_slices):
            raise ValueError(f"Invalid BC3 texture atlas: {path}")
        names = [read_string(stream) for _ in range(count)]
        stride = 0
        while size:
            stride += 16 * ((size + 3) // 4) ** 2
            size //= 2
        if stream.tell() + stride * count != path.stat().st_size:
            raise ValueError(f"Incomplete atlas: {path}")
        return names, stream.tell(), stride


def atlas_count(path, kind, args):
    return len(atlas_layout(path, kind, args)[0])


def xxh64(data, seed=0):
    """Verify the cooker's XXH64 without requiring a Python extension in the kit."""
    p1, p2, p3 = 11400714785074694791, 14029467366897019727, 1609587929392839161
    p4, p5 = 9650029242287828579, 2870177450012600261
    mask = (1 << 64) - 1

    def rotate(value, bits):
        value &= mask
        return ((value << bits) | (value >> (64 - bits))) & mask

    def update(acc, word):
        return (rotate(acc + word * p2, 31) * p1) & mask

    pos = len(data) // 32 * 32
    if pos:
        a, b, c, d = seed + p1 + p2, seed + p2, seed, seed - p1
        for w, x, y, z in struct.iter_unpack("<4Q", memoryview(data)[:pos]):
            a, b, c, d = update(a, w), update(b, x), update(c, y), update(d, z)
        result = (rotate(a, 1) + rotate(b, 7) + rotate(c, 12) + rotate(d, 18)) & mask
        for lane in (a, b, c, d):
            result = ((result ^ update(0, lane)) * p1 + p4) & mask
    else:
        result = seed + p5
    result = (result + len(data)) & mask
    while pos + 8 <= len(data):
        result ^= update(0, struct.unpack_from("<Q", data, pos)[0])
        result = (rotate(result, 27) * p1 + p4) & mask
        pos += 8
    if pos + 4 <= len(data):
        result ^= struct.unpack_from("<I", data, pos)[0] * p1
        result = (rotate(result, 23) * p2 + p3) & mask
        pos += 4
    for byte in data[pos:]:
        result = (rotate(result ^ byte * p5, 11) * p1) & mask
    result = ((result ^ (result >> 33)) * p2) & mask
    result = ((result ^ (result >> 29)) * p3) & mask
    return result ^ (result >> 32)


def profile_bindings(cache):
    """Bind SSRC to this exact set of manifests. Optional entries hash to zero when absent."""
    result = []
    for name in ("world.swld", "world.sman", "world.spar", "world.smtl"):
        path = cache / name
        if name in ("world.spar", "world.smtl") and not path.exists():
            result.append(0)
        elif not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= 512 << 20:
            raise ValueError(f"Invalid cache manifest for source check: {name}")
        else:
            result.append(xxh64(path.read_bytes()))
    return struct.pack("<4Q", *result)


def inspect_profile_sources(cache, *, entries=None):
    """Reject missing, mixed or truncated source tables before staging a new profile."""
    collected = {} if entries is not None else None
    path = cache / "world.ssrc"
    if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Missing or oversized world.ssrc. Use the matching profile cooker.")
    with (cache / "world.swld").open("rb") as f:
        _, _, order, world = read_fields(f, "4sIQI")
    with path.open("rb") as f:
        if read_fields(f, "4sIQI") != (b"SSRC", 2, order, world):
            raise ValueError("Source table does not match this world")
        checksum = xxh64(struct.pack("<I", world), order)
        counts = {}
        plugins = set()
        for label, limit in (("plugins", 4350), ("archives", 8192), ("assets", 262144)):
            n, = read_fields(f, "I")
            if n > limit or (not n and label == "plugins"):
                raise ValueError(f"Invalid source count for {label}")
            counts[label] = n
            if collected is not None:
                collected[label] = []
            checksum = xxh64(struct.pack("<I", n), checksum)
            for _ in range(n):
                name = read_string(f)
                stamp = f.read(40)
                if not 0 < len(name) <= 2048 or len(stamp) != 40:
                    raise ValueError("Invalid source entry")
                if label == "plugins":
                    plugins.add(name)
                checksum = xxh64(stamp, xxh64(name, checksum))
                if collected is not None:
                    collected[label].append((name, stamp))
        for label, limit in (("full", 254), ("light", 4096)):
            n, = read_fields(f, "I")
            if n > limit:
                raise ValueError(f"Invalid {label} slot count")
            counts[label] = n
            if collected is not None:
                collected[label] = []
            checksum = xxh64(struct.pack("<I", n), checksum)
            for _ in range(n):
                name = read_string(f)
                if name not in plugins:
                    raise ValueError("Unknown or duplicate plugin slot")
                plugins.remove(name)
                checksum = xxh64(name, checksum)
                if collected is not None:
                    collected[label].append((name, None))
        bindings = f.read(32)
        if len(bindings) != 32 or bindings != profile_bindings(cache):
            raise ValueError("Cache manifests do not match world.ssrc")
        checksum = xxh64(bindings, checksum)
        if (plugins or counts["full"] + counts["light"] != counts["plugins"]
                or read_fields(f, "Q")[0] != checksum or f.read(1)):
            raise ValueError("Invalid profile source digest or slot list")
    if entries is not None:
        entries.update(collected)
    return dict(counts, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def quest_geometry(path, source, size, submeshes, clusters, manifest, atlases):
    """Cross-check the SNAN v1 header and its material slots, without reading streamed geometry."""
    if path.is_symlink() or path.stat().st_size != size or not 96 < size <= 64 << 20:
        raise ValueError("Invalid quest tree file length or link")
    with path.open("rb") as f:
        tag, version, flags, parts, mats, groups, nodes, bvh, verts, tris, n, reserved, actual = read_fields(f, "4s11I40xQ")
        expected = (96 + parts * 56 + mats * 68 + groups * 32 + nodes * 80 + bvh * 32 + verts * 32 + tris * 4 + n)
        if ((tag, version, parts, nodes, actual) != (b"SNAN", 1, submeshes, clusters, source)
                or expected != size or reserved or not flags & 1 or not 0 < n <= 16 << 20
                or not 0 < mats <= 65536 or not all((parts, groups, nodes, verts, tris))):
            raise ValueError("Invalid quest tree SNAN identity or counts")
        f.seek(96 + parts * 56)
        records = f.read(mats * 68)
        f.seek(size - n)
        strings = f.read(n)
        if len(records) != mats * 68 or len(strings) != n:
            raise ValueError("Truncated quest tree material table")
    actual = (set(), set())
    opaque = cutout = False
    for flags, offset, length, normal, width in struct.iter_unpack("<I32x4I16x", records):
        if flags & 64:
            raise ValueError("Unsupported quest tree blending")
        opaque |= not flags & 1
        cutout |= flags & 33 == 33
        for k, (start, count) in enumerate(((offset, length), (normal, width))):
            if not 0 < count <= 65535 or start + count > n:
                raise ValueError("Invalid quest tree material string")
            name = strings[start:start + count].lower().replace(b"/", b"\\").removeprefix(b"data\\")
            if not name.startswith(b"textures\\"):
                name = b"textures\\" + name
            actual[k].add(name)
    if not opaque or not cutout or actual != manifest or any(not v <= atlas for v, atlas in zip(actual, atlases)):
        raise ValueError("Quest tree diffuse or normal textures do not match SMAN and SATL")


def quest_meshes(cache, args, order, world, mesh_count, trees):
    """SPAR owns conditional instances, including meshes with no primary SWLD placement."""
    ids = {t[1] for t in trees}
    markers = {t[3] for t in trees}
    slots = {t[4]: (t[-2], t[-1]) for t in trees}
    x, y, z = trees[2][10:13]
    with (cache / "world.swld").open("rb") as stream:
        magic, version, salt, parent, count, placements = read_fields(stream, "4sIQ3I")
        if ((magic, salt, parent, count) != (b"SWLD", order, world, mesh_count)
                or version not in (1, 2, 3, 4, 5) or not placements):
            raise ValueError("Quest tree SWLD identity mismatch")
        for i in range(count):
            kind, = read_fields(stream, "I")
            path = read_string(stream)
            if i in slots:
                source, digest = slots[i]
                if (kind != 1 or not path.startswith(b"meshes\\") or not path.endswith(b".nif")
                        or path != path.lower() or b"/" in path or b".." in path or xxh64(path, source) != digest):
                    raise ValueError("Invalid quest tree slot or path")
        for start in range(0, placements, 4096):
            n = 84 * min(4096, placements - start)
            block = stream.read(n)
            if len(block) != n:
                raise ValueError("Truncated primary placements")
            for ref, a, b, c, marker, kind in struct.iter_unpack("<I12x3f28xI4xI16x", block):
                if (ref in ids or marker in markers or (kind in (0, 1) and abs(x - a) <= 128
                                                        and abs(y - b) <= 128 and abs(z - c) <= 128)):
                    raise ValueError("Quest tree conflicts with an existing primary")
        snow = read_fields(stream, "I")[0] if version >= 2 else 0
        stream.seek(12 * snow + (12 if version >= 3 else 0) + (16 * snow if version == 5 else 0), 1)
        if version == 4 or (version == 5 and stream.tell() < (cache / "world.swld").stat().st_size):
            houses, digest = read_fields(stream, "IQ")
            if not 1 <= houses <= 32:
                raise ValueError("Invalid standalone count for quest tree")
            rows = stream.read(houses * 96)
            if len(rows) != houses * 96 or xxh64(rows, order) != digest:
                raise ValueError("Invalid standalone evidence for quest tree")
            if any(i in ids or m in slots for i, m in struct.iter_unpack("<I4xI84x", rows)):
                raise ValueError("Quest tree aliases a standalone house")
        if stream.tell() != (cache / "world.swld").stat().st_size:
            raise ValueError("Quest tree SWLD length mismatch")
    normal = cache / "tamriel_normal.satl"
    if not normal.exists():
        normal = cache / "normal.satl"
    atlases = tuple(set(atlas_layout(file, kind, args)[0][1:]) for kind, file in
                    enumerate((cache / "diffuse.satl", normal)))
    files = []
    with (cache / "world.sman").open("rb") as stream:
        if read_fields(stream, "4s2I") != (b"SMAN", 1, mesh_count):
            raise ValueError("Quest tree SMAN identity mismatch")
        for i in range(mesh_count):
            status, source, recipe, _, size, submeshes, clusters = read_fields(stream, "I4Q2I")
            relative = read_string(stream).decode("ascii")
            reason = read_string(stream)
            paths = []
            for _ in range(2):
                n, = read_fields(stream, "I")
                if n > 65536:
                    raise ValueError("Unbounded SMAN path table")
                paths.append({read_string(stream) for _ in range(n)})
            if i in slots:
                if (status not in (0, 1) or reason or not recipe or source != slots[i][0]
                        or relative != f"meshes/{source:016x}-rest.snan"):
                    raise ValueError("Quest tree missing or stale in SMAN")
                quest_geometry(cache / relative, source, size, submeshes, clusters, tuple(paths), atlases)
                files.append(relative)
        if stream.read(1):
            raise ValueError("Unexpected SMAN trailer")
    return sorted(files)


def inspect_quest(cache, args, order, world, directory, records, extra, slot, used):
    if args is None:
        raise ValueError("SPAR v2 requires atlas validation")
    if len(extra) != 16 + 6 * 80:
        raise ValueError("Invalid SPAR v2 extension")
    count, mesh_count, digest = struct.unpack_from("<IIQ", extra)
    expected = xxh64(struct.pack("<I", mesh_count), order)
    for prefix, name in directory.items():
        expected = xxh64(name, xxh64(struct.pack("<I", prefix), expected))
    if (count != 6 or not mesh_count or world != 60 or directory.get(0) != b"skyrim.esm"
            or xxh64(extra[16:], xxh64(records, expected)) != digest):
        raise ValueError("Invalid SPAR v2 checksum or identity")
    parents = {i: (base, disabled) for i, base, disabled in struct.iter_unpack("<3I", records)}
    rows = list(struct.iter_unpack("<8I2i5fI2Q", extra[16:]))
    growth = slot(rows[3][3])
    if directory.get(growth) != b"the gildergreen grows.esp":
        raise ValueError("Missing growth plugin")
    ids = set()
    for i, row in enumerate(rows):
        role, ref, base, marker, mesh, city, writer, winner, cx, cy, x, y, z, yaw, scale, reserved, source, path = row
        owner = 0 if i < 3 else growth
        if (role != i or mesh >= mesh_count or reserved or not source or not path or city != 0x1a26f
                or parents.get(marker) != (0x3b, int(i != 0)) or slot(marker) != owner or slot(ref) != owner
                or slot(ref) == ref or slot(base) == base or any(k not in directory for k in (slot(base), writer, winner))
                or not all(map(math.isfinite, (x, y, z, yaw))) or not .4 <= scale <= 2
                or (math.floor(x / 4096), math.floor(y / 4096)) != (cx, cy)
                or any(abs(a - b) > 128 for a, b in zip(row[10:13], rows[2][10:13]))):
            raise ValueError("Invalid quest tree owner, identity or transform")
        used.update((owner, slot(base), writer, winner))
        ids.update((ref, marker))
        for previous in rows[:i]:
            if ((mesh == previous[4]) != (base == previous[2])
                    or mesh != previous[4] and source == previous[-2]
                    or mesh == previous[4] and (source, path) != previous[-2:]):
                raise ValueError("Inconsistent quest tree model")
    bases = [row[2] for row in rows]
    scales = [row[14] for row in rows]
    if (len(ids) != 12 or ids.intersection(bases) or len(set(bases[:3])) != 3 or
            bases[3:] != [bases[2], bases[1], bases[1]] or scales[:3] != [1, 1, 1] or scales[3] <= 1
            or not scales[4] < scales[5] < 1):
        raise ValueError("Inconsistent quest tree stages")
    files = quest_meshes(cache, args, order, world, mesh_count, rows)
    return dict(version=2, quest_stages=count, quest_meshes=files, mesh_count=mesh_count,
                quest_checksum=f"{digest:016x}")


def inspect_parent_coverage(links, controls):
    """Check surviving ordinary placements against the same two SPAR bits as ParentCondition."""
    used = set()
    examples = {}
    unresolved = inverted = pop_in = hidden = 0
    for ref, base, x, y, parent, flags, mesh in links:
        if not parent or flags & ~3 or parent not in controls:
            unresolved += 1
            reason = "malformed or unsupported XESP" if not parent or flags & ~3 else "missing control"
            if len(examples) < 5:
                examples.setdefault((parent, reason),
                                    f"  REFR {ref:08X} base {base:08X} cell ({x}, {y}) {mesh!r}, "
                                    f"parent {parent:08X} flags {flags:02X} ({reason})")
            continue
        used.add(parent)
        inverted += flags & 1
        pop_in += bool(flags & 2)
        hidden += controls[parent] ^ (flags & 1)
    coverage = dict(placements=len(links) - unresolved, controls=len(used), inverted=inverted,
                    pop_in=pop_in, initially_hidden=hidden)
    if unresolved:
        message = (f"Incomplete world.spar coverage for {unresolved} of {len(links)} linked placements. "
                   "Check the winning XESP and its chain of persistent controls.\n" + "\n".join(examples.values()))
        if not controls:  # A valid SPAR always contains at least one control.
            raise ValueError("Missing world.spar. " + message)
        coverage["omitted"] = unresolved
        print("Warning: affected placements will be omitted from distant LOD. " + message)
    return coverage


def inspect_parents(cache, *, args=None, parent_links=()):
    """Verify SPAR v1 or v2 against the world being published."""
    path = cache / "world.spar"
    if path.is_symlink() or not 28 <= path.stat().st_size <= 4 * 1024 * 1024:
        raise ValueError("Invalid world.spar length or link")
    with (cache / "world.swld").open("rb") as stream:
        _, _, expected_hash, expected_world = read_fields(stream, "4sIQI")

    def slot(form_id):
        return form_id & (0xfffff000 if form_id >> 24 == 0xfe else 0xff000000)

    with path.open("rb") as stream:
        magic, version, order, world, owners, parents = read_fields(stream, "4sIQ3I")
        if (magic != b"SPAR" or version not in (1, 2) or order != expected_hash or world != expected_world
                or not 1 <= owners <= 4350 or not 1 <= parents <= 65535):
            raise ValueError("Invalid world.spar header or world identity")
        slots, names = {}, set()
        previous = -1
        for _ in range(owners):
            prefix, size = read_fields(stream, "2I")
            if not 5 <= size <= 259 or not previous < prefix < 0xff000000 or slot(prefix) != prefix:
                raise ValueError("Invalid world.spar plugin slot or name length")
            name = stream.read(size)
            if (len(name) != size or name in names or b".." in name or name != name.lower()
                    or not name.endswith((b".esm", b".esp", b".esl"))
                    or (name.endswith(b".esl") and prefix < 0xfe000000)
                    or re.search(rb'[^\x20-\x7e]|[\\/:*?"<>|]', name)):
                raise ValueError("Invalid world.spar plugin name")
            slots[prefix] = name
            names.add(name)
            previous = prefix
        records = stream.read(12 * parents)
        extra = stream.read()
    if len(records) != 12 * parents or (version == 1 and extra):
        raise ValueError("Incorrect world.spar record length")
    used = set()
    controls = {}
    previous = initially_disabled = 0
    for ref, base, disabled in struct.iter_unpack("<3I", records):
        if ref <= previous or ref == base or disabled > 1 or slot(ref) == ref or slot(base) == base:
            raise ValueError("Invalid world.spar parent entry")
        used.update((slot(ref), slot(base)))
        controls[ref] = disabled
        initially_disabled += disabled
        previous = ref
    details = inspect_quest(cache, args, order, world, slots, records, extra, slot, used) if version == 2 else {}
    if used != slots.keys():
        raise ValueError("Inconsistent world.spar owning plugins")
    if parent_links:
        details["coverage"] = inspect_parent_coverage(parent_links, controls)
    return dict(**details, parents=parents, initially_disabled=initially_disabled, owners=owners,
                world=f"{world:08X}", load_order_hash=f"{order:016x}",
                bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def inspect_virtual_terrain(cache, args):
    """Check identity, complete page framing and atlas sizes. The cooker and loader verify decoded content."""
    for name in VIRTUAL_TERRAIN_FILES:
        path = cache / name
        require_file(path, "Missing virtual terrain sidecar " + name)
        if path.is_symlink() or path.stat().st_size > 800 * 1024 * 1024:
            raise ValueError("Invalid virtual terrain sidecar " + name)
    with (cache / "world.swld").open("rb") as stream:
        _, _, order, world = read_fields(stream, "4sIQI")
    with (cache / "world.svt").open("rb") as stream:
        magic, version, target, cells, stamp, nodes, reserved = read_fields(stream, "4sIIIQII")
        if ((magic, version, target, stamp, reserved) != (b"SVT1", 2, world, order, 0)
                or not 1 <= cells <= 65536 or not 4 * cells <= nodes <= 6 * cells):
            raise ValueError("Virtual terrain does not match this world")
        stream.seek(nodes * 12, 1)
        for _ in range(0, cells, 32):
            length, = read_fields(stream, "I")
            if not 0 < length <= 32 * 8720 + 32 * 8720 // 255 + 16:
                raise ValueError("Invalid virtual terrain batch")
            stream.seek(length, 1)
        if len(stream.read(9)) != 8:
            raise ValueError("Incomplete virtual terrain geometry")
    with (cache / "world.svm").open("rb") as stream:
        header = read_fields(stream, "4sIII4QIf")
        if (header[0] != b"SVM1" or header[1] not in (1, 2) or header[2:5] != (world, cells, order)
                or not 0 <= header[-1] <= 1):
            raise ValueError("Virtual terrain material identity mismatch")
        for _ in range(cells):
            stream.seek(4 + 289 * 4, 1)
            length, = read_fields(stream, "I")
            if not 0 < length <= 9376 + 9376 // 255 + 16:
                raise ValueError("Invalid virtual terrain paint page")
            stream.seek(length, 1)
        if header[1] == 2:
            edges, = read_fields(stream, "I")
            if edges > cells * 128:
                raise ValueError("Invalid native terrain edge count")
            stream.seek(edges * 8, 1)
        if len(stream.read(9)) != 8:
            raise ValueError("Incomplete virtual terrain materials")
    options = argparse.Namespace(atlas_size=min(128, args.atlas_size), max_atlas_slices=2048)
    slices = [atlas_count(cache / name, kind, options) for kind, name in enumerate(VIRTUAL_TERRAIN_FILES[2:])]
    if header[-2] >= slices[0]:
        raise ValueError("Invalid virtual terrain noise slice")
    return dict(cells=cells, nodes=nodes, diffuse=slices[0], normal=slices[1],
                bytes=sum((cache / name).stat().st_size for name in VIRTUAL_TERRAIN_FILES))


def inspect_terrain(cache, *, land=None):
    """Validate the STHF v1 identity, rectangle and digest before staging it."""
    path = cache / ("mountains.sthf" if land else "terrain.sthf")
    require_file(path, "The requested terrain shadow cache was not produced.")
    if path.is_symlink():
        raise ValueError("Unexpected link in terrain cache")
    with (cache / "world.swld").open("rb") as stream:
        _, _, expected_hash, expected_world = read_fields(stream, "4sIQI")
    if land:
        expected_hash = int(land["checksum"], 16)
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(40)
        if len(header) != 40:
            raise ValueError(f"Truncated {path.name} header")
        magic, version, order, world, spacing, x, y, width, height = struct.unpack("<4sIQIIiiII", header)
        if ((magic, version, spacing) != (b"STHF", 1, 256) or world != expected_world or order != expected_hash
                or not (2 <= width <= 4097 and 2 <= height <= 4097) or size != 48 + 2 * width * height
                or x % spacing or y % spacing or x + (width - 1) * spacing > 0x7fffffff
                or y + (height - 1) * spacing > 0x7fffffff):
            raise ValueError(f"Invalid {path.name} bounds, size or world identity")
        checksum, = read_fields(stream, "Q")
        samples = stream.read(size - 48)
        if (len(samples) != size - 48 or stream.read(1) or not any(samples)
                or xxh64(samples, xxh64(header)) != checksum):
            raise ValueError(f"Empty, truncated or corrupt {path.name}")
    info = dict(version=version, world=f"{world:08X}", spacing=spacing, origin=[x, y],
                width=width, height=height, bytes=size, checksum=f"{checksum:016x}")
    if land:
        if any(info[k] != land[k] for k in ("origin", "width", "height", "world")):
            raise ValueError("Mountain caster grid does not match LAND")
        with (cache / "terrain.sthf").open("rb") as stream:
            stream.seek(48)
            ground = stream.read()
        raised = 0
        for g, h in zip(memoryview(ground).cast("H"), memoryview(samples).cast("H"), strict=True):
            if h < g or (not g and h):
                raise ValueError("Mountain caster lowers or fills missing terrain")
            raised += h > g
        info.update(land_checksum=f"{order:016x}", raised_samples=raised)
    else:
        info.update(load_order_hash=f"{order:016x}")
    return info


def inspect_grass_lod(path, models, diffuse, layers=4):
    """Validate SLOD v1 layout. The renderer verifies all three XXH64 digests on load."""
    require_file(path, "The grass LOD baker did not produce a companion.")
    size = path.stat().st_size
    with path.open("rb") as stream:
        magic, version, recipe, count, sgrs, satl, payload_id = read_fields(stream, "4s3I3Q")
        # One RGBA8 slice per entry, with four mips from 256 down to 32.
        slice_bytes = 4 * sum(width * width for width in (256, 128, 64, 32))
        if ((magic, version) != (b"SLOD", 1) or layers not in (2, 4)
                or recipe != (2 if layers == 2 else 1) or count > min(models, 16)
                or size != 40 + count * (20 + slice_bytes)):
            raise ValueError("Invalid grass.slod header or length")
        seen = set()
        for _ in range(count):
            mesh, texture, radius, center, height = read_fields(stream, "2I3f")
            if (mesh >= min(models, 255) or mesh in seen or not 0 < texture < diffuse
                    or not 1 <= radius <= 4096 or not abs(center) <= 4096 or not 0 < height <= radius):
                raise ValueError("Invalid grass.slod mesh or atlas entry")
            seen.add(mesh)
    return dict(version=version, recipe=recipe, layers=layers, meshes=count, bytes=size,
                sgrs_id=f"{sgrs:016x}", satl_id=f"{satl:016x}", payload_id=f"{payload_id:016x}",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check_stock_overwrite(base, staged=None):
    """MO2 overwrite wins even if the new mod has maximum priority."""
    location = base / "overwrite" / STOCK_OBJECTS
    try:
        tiles = {p.name.casefold(): p for p in location.iterdir() if p.suffix.casefold() == ".bto"}
    except FileNotFoundError:
        return
    if not tiles:
        return
    if staged is None:
        print(f"Warning: {len(tiles)} Tamriel object tiles in {location}. "
              "A conflict with the verified stock grid will prevent publication.")
        return
    conflicts = sorted(tiles.keys() & {p.name.casefold() for p in staged.iterdir()})
    if conflicts:
        raise ValueError(f"MO2 overwrite would replace {len(conflicts)} stock object tiles, "
                         f"including {tiles[conflicts[0]]}. Resolve the conflict in the private instance first.")


def verify_stock_profile(instance, profile, stock):
    from audit_lod_profile import audit
    archive = stock / "Skyrim - Meshes1.bsa"
    require_file(archive, "Use --stock-data to select the game's own Data directory.")
    result = audit(instance, profile, stock_data=stock)
    for warning in result.get("runtime_warnings", ()):
        print(f"WARNING - {warning}")
    if not result["clean"]:
        raise ValueError("--stock-object-lod is only for a new profile without generated LOD. "
                         "Run audit_lod_profile.py --require-clean on the test profile first.")
    print("Experimental stock object fallback. Replaces native Tamriel object tiles including city "
          "overrides while the mod is enabled. Keep this local build private.")


def redirected(path):
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) &
                                     stat.FILE_ATTRIBUTE_REPARSE_POINT)


def compress_new_folder(folder):
    """Set the NTFS inheritance flag only on the empty, private cook directory."""
    if os.name != "nt" or redirected(folder) or any(folder.iterdir()):
        raise ValueError("Compact cache needs an empty local NTFS staging folder. Turn off Compact cache and retry.")
    import ctypes as ct
    from ctypes import wintypes as w
    api = ct.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    api.CreateFileW.restype = w.HANDLE
    api.DeviceIoControl.argtypes = [w.HANDLE, w.DWORD, w.LPVOID, w.DWORD, w.LPVOID, w.DWORD,
                                    ct.POINTER(w.DWORD), w.LPVOID]
    api.CloseHandle.argtypes = [w.HANDLE]
    # GENERIC_READ | GENERIC_WRITE, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS.
    handle = api.CreateFileW(str(folder), 0xC0000000, 7, None, 3, 0x02000000, None)
    try:
        if handle == w.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            mode, written = w.WORD(1), w.DWORD()  # COMPRESSION_FORMAT_DEFAULT
            if not api.DeviceIoControl(handle, 0x9C040, ct.byref(mode), ct.sizeof(mode), None, 0,
                                       ct.byref(written), None):  # FSCTL_SET_COMPRESSION
                raise ct.WinError(ct.get_last_error())
        finally:
            api.CloseHandle(handle)
    except OSError as error:
        raise ValueError(f"Cannot compress the new cache on this drive ({error}). "
                         "Turn off Compact cache or choose an NTFS drive that supports compression.") from error


def stage_meshes(work, cache, meshes):
    """Move a clean tree in one rename. Never publish stray files or links."""
    folder = work / "meshes"
    if redirected(folder):
        raise ValueError("Unexpected link in the new mesh directory.")
    found = set()
    extra = False
    with os.scandir(folder) as entries:
        for entry in entries:
            name = "meshes/" + entry.name
            if name not in meshes:
                extra = True
                continue
            info = entry.stat(follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) &
                    stat.FILE_ATTRIBUTE_REPARSE_POINT or info.st_size != meshes[name]):
                raise ValueError(f"Invalid staged mesh: {name}")
            found.add(name)
    if found != meshes.keys():
        raise ValueError("Missing cooked mesh before packaging.")
    if not extra:
        folder.rename(cache / "meshes")
    else:
        (cache / "meshes").mkdir()
        for mesh in meshes:
            (work / mesh).rename(cache / mesh)


def verify_stock_objects(folder):
    # Never publish a mixed, incomplete or redirected directory, even for a partial mesh cook.
    if not folder.is_dir() or redirected(folder):
        raise ValueError("Missing or redirected stock object tile folder. Update the cooker and rebuild.")
    names = sorted(f.name for f in folder.iterdir())
    if not names or any(not re.fullmatch(r"tamriel\.(4|8|16)\.-?[0-9]+\.-?[0-9]+\.bto", n) for n in names):
        raise ValueError("Unexpected entry in the stock object tile folder.")
    grid = hashlib.sha256(("\n".join(names) + "\n").encode("ascii")).hexdigest()
    if grid != STOCK_OBJECT_GRID:
        raise ValueError("Unrecognized stock object tile set. Expected the complete 717-tile Tamriel grid.")
    digest = hashlib.sha256()
    size = 0
    for name in names:
        path = folder / name
        if redirected(path) or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Invalid stock object file {name}.")
        data = path.read_bytes()
        if (len(data) < 60 or not data.startswith(b"Gamebryo File Format, Version 20.2.0.7\n") or
                b"dyndolod" in data.lower()):
            raise ValueError(f"Invalid stock object payload {name}. Check the source archive.")
        size += len(data)
        digest.update(f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode("ascii"))
    content = digest.hexdigest()
    if content not in STOCK_OBJECT_HASHES:
        raise ValueError(f"Unverified stock object contents ({content}). Check the original archive. "
                         "The experimental fallback accepts only tested sets.")
    return dict(tiles=len(names), bytes=size, grid_sha256=grid, content_sha256=content)


def stage_ground_noise(source, mod):
    """The game multiplies distant ground by this texture. Ours leaves the brightness alone."""
    size = 128 + sum((1024 >> level) ** 2 * 4 for level in range(11))
    if not source.is_file() or redirected(source):
        print("No distant ground noise in this profile. Distant ground keeps its own brightness.", file=sys.stderr)
        return None
    data = source.read_bytes()
    if len(data) != size or data[:4] != b"DDS " or struct.unpack_from("<2I", data, 12) != (1024, 1024):
        raise ValueError("Invalid distant ground noise from the cooker")
    dest = mod / GROUND_NOISE
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def stage_native_city(folder, atlas, mod, args):
    """Only emit verified DDS pairs in the new private mod. Never copy the stage wholesale."""
    side = args.atlas_size
    if side not in (256, 512) or not folder.is_dir() or redirected(folder):
        raise ValueError("Invalid or missing native city stage. Update the cooker and rebuild.")
    if not atlas.is_file() or redirected(atlas):
        raise ValueError("Missing or redirected native city diffuse atlas")
    names, offset, stride = atlas_layout(atlas, 0, args)
    if names[0] or len(set(names)) != len(names):
        raise ValueError("Invalid native city diffuse atlas")
    permitted = {stem + suffix for stem in CITY_SHEETS for suffix in (".dds", "_n.dds", ".registered")}
    inputs = {}
    for file in folder.iterdir():
        if file.name not in permitted:
            raise ValueError(f"Unexpected native city file {file.name}")
        if (redirected(file) or not file.is_file() or file.stat().st_nlink != 1 or
                not 128 <= file.stat().st_size <= 128 * 1024):
            raise ValueError(f"Invalid native city file {file.name}")
        inputs[file.name] = file.read_bytes()
    report, textures = {}, {}
    for stem, allowed in CITY_SHEETS.items():
        diffuse, normal, registered = stem + ".dds", stem + "_n.dds", stem + ".registered"
        rgb = registered if registered in inputs else diffuse
        if rgb not in inputs and normal not in inputs:
            continue  # Unknown materials, including loose overrides, stay under profile control.
        if rgb not in inputs or normal not in inputs:
            raise ValueError(f"Incomplete native city pair for {stem}")
        source, normal_data = inputs.pop(rgb), inputs.pop(normal)
        hashes = (hashlib.sha256(source).hexdigest(), hashlib.sha256(normal_data).hexdigest())
        if hashes not in allowed:
            raise ValueError(f"Unverified native city pair for {stem}")
        path = ("textures\\lod\\" + diffuse).encode("ascii")
        if path not in names:
            raise ValueError(f"Missing native city atlas entry for {stem}")
        data = source
        if rgb == registered:
            # SATL BC3 is already slice-major, largest mip through 1x1. Wrap
            # the exact GPU blocks in a legacy DXT5 header without recompression.
            with atlas.open("rb") as stream:
                stream.seek(offset + names.index(path) * stride)
                chain = stream.read(stride)
            if len(chain) != stride or not any(chain):
                raise ValueError(f"Missing native city mip chain for {stem}")
            data = struct.pack("<4s7I44x2I4s20xI16x", b"DDS ", 124, 0xA1007, side, side,
                               side * side, 0, side.bit_length(), 32, 4, b"DXT5", 0x401008) + chain
        textures[diffuse], textures[normal] = data, normal_data
        report[stem] = dict(registered=rgb == registered, source_sha256=hashes[0],
                            normal_sha256=hashes[1], diffuse_sha256=hashlib.sha256(data).hexdigest(),
                            bytes=len(data) + len(normal_data))
    if inputs:
        raise ValueError("Unexpected files in the native city stage")
    if textures:
        (mod / "textures").mkdir()
        dest = mod / "textures/lod"
        dest.mkdir()
        for name, data in textures.items():
            with (dest / name).open("xb") as stream:
                stream.write(data)
    print(f"Verified {len(report)} native Whiterun material pairs. Left {len(CITY_SHEETS) - len(report)} untouched.")
    return report


def build(args):
    start = time.monotonic()
    instance = args.instance.resolve()
    base = instance_base(instance)
    if args.list_profiles:
        names = profile_names(base)
        if not names:
            raise ValueError(f"No profile folders found in {base / 'profiles'}. Create a profile in MO2 first.")
        print(f"Profiles under {base / 'profiles'}:")
        for name in names:
            print(f'  --profile "{name}"')
        return
    stock = (args.stock_data or instance / "Stock Game/Data").resolve()
    profile = base / "profiles" / component(args.profile)
    if not profile.is_dir():
        raise ValueError(f"Unknown profile {args.profile!r} in {base / 'profiles'}. "
                         "Replace --profile NAME with --list-profiles to see the folder names.")
    inputs = profile_hashes(profile)
    require_file(stock / "Skyrim.esm", "Choose the Data folder containing Skyrim.esm in Skyrim Data (--stock-data).")
    common = ["--mo2-dir", str(base), "--mo2-profile", args.profile, "--stock-data", str(stock)]
    if args.list_worldspaces:
        scan, _, _ = payload(args.build_dir, require_scanner=True)
        resolve_world_targets(args, scan, common)
        return
    if args.check_lod:
        from builder_setup import audit
        print("Building: Checking enabled mods and saved file lists", flush=True)
        for message in audit(base, profile, stock, deep=args.dry_run):
            print(f"Setup: {message}", flush=True)
    if args.quest_tree and not args.city_buildings:
        raise ValueError("--quest-tree requires --city-buildings")
    if args.walk_test:
        args.grid_continuity = True
        args.static_lights = True
    if args.wide_detail:
        args.grid_continuity = True
    if args.grid_continuity:
        args.land_surface = True
    if args.land_surface or args.virtual_terrain:
        args.terrain_shadows = True
    if args.mountain_shadows and not args.terrain_shadows:
        raise ValueError("--mountain-shadows requires --terrain-shadows")
    if args.quest_tree:
        active = (profile / "plugins.txt").read_text(encoding="utf-8-sig").splitlines()
        if any(line.strip().casefold() in ("*dyndolod.esm", "*dyndolod.esp") for line in active):
            raise ValueError("--quest-tree conflicts with active DynDOLOD plugins. Omit --quest-tree on this profile.")
    if args.native_city_lod and not (args.stock_object_lod and args.city_buildings and args.atlas_size in (256, 512)):
        raise ValueError("--native-city-lod requires --stock-object-lod, --city-buildings and --atlas-size 256 or 512")
    need_scanner = bool(args.all_worldspaces or any(parse_world_hex(spec) is None for spec in args.worldspace))
    if not need_scanner:
        # Validate pure-hex worldspace specifiers eagerly before running profile audits.
        targets = resolve_world_targets(args, None, common)
    else:
        targets = None
    if targets is not None:
        has_tamriel = any(fid == WORLD for fid, _, _ in targets)
        if not has_tamriel and (args.stock_object_lod or args.native_city_lod or args.quest_tree):
            raise ValueError("--stock-object-lod, --native-city-lod and --quest-tree only apply to Tamriel (0000003C)")
        if args.stock_object_lod:
            verify_stock_profile(instance, args.profile, stock)
            check_stock_overwrite(base)
    scan, cook, stage = payload(args.build_dir, require_scanner=need_scanner)
    if targets is None:
        targets = resolve_world_targets(args, scan, common)
        has_tamriel = any(fid == WORLD for fid, _, _ in targets)
        if not has_tamriel and (args.stock_object_lod or args.native_city_lod or args.quest_tree):
            raise ValueError("--stock-object-lod, --native-city-lod and --quest-tree only apply to Tamriel (0000003C)")
        if args.stock_object_lod:
            verify_stock_profile(instance, args.profile, stock)
            check_stock_overwrite(base)
    if args.grass_lod_layers is not None and not args.grass_lod:
        raise ValueError("--grass-lod-layers requires --grass-lod")
    lod_tool = grass_lod_tool(cook) if args.grass_lod else None
    season_adder = season_tool(cook) if args.seasons else None
    if args.seasons and not any(fid == WORLD for fid, _, _ in targets):
        raise ValueError("--seasons only applies to Tamriel (0000003C)")
    settings = dict(HIGH_DETAIL) if args.preset else {}
    if args.virtual_terrain:
        if not has_tamriel:
            raise ValueError("--virtual-terrain requires Tamriel (0000003C)")
        settings.update(VirtualTerrain="true")
    if args.static_lights:
        settings.update(StaticLights="true")
    if args.walk_test:
        settings.update(ShadowOverlap="true", SurfaceMasks="true", CompactWorkBuffers="true", WalkTrace="true")
    if args.grid_continuity:
        print("Testing detail, shadows, LAND, per-object handoff and cell blending. Keep uGridsToLoad unchanged.")
        settings.update(NativeDetail="true", DistantSunShadows="true", SmoothCellHandoff="true", ObjectHandoff="true",
                        SceneDepthHiZ="true", SyncMainCopies="true", RepairWaterHorizon="true",
                        DistantRenderScale="1.0")
    if args.wide_detail:
        print("Testing 1 px object detail through 11 cells and predictive geometry streaming.")
        settings.update(WideDetail="true", PredictiveStreaming="true")
    if args.preset:
        print("High detail for ENB. Requires an NGIO grass cache and additional VRAM.")
        if args.allow_source_grass:
            print("Original grass meshes allowed if the verified bake has zero eligible proxies.")
    if args.native_grass_limit is not None:
        settings["NativeGrassLimit"] = str(args.native_grass_limit)
    if settings:
        ini = plugin_ini((stage / "SkyrimNanite.ini").read_bytes(), settings)
        if args.native_grass_limit:
            cfg = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=(";", "#"))
            try:
                # Skyrim treats indented assignments as separate settings.
                cfg.read_string("\n".join(line.lstrip() for line in ini.decode("utf-8-sig").splitlines()))
                section = next(s for s in cfg.sections() if s.strip().casefold() == "skyrimnanite")
                # The plugin draws to 47000 where the INI leaves the distance to it.
                written = cfg.get(section, "GrassMaxDistance", fallback="36000").strip()
                distance = 47000. if written.casefold() == "auto" else float(written)
                enabled = cfg.getboolean(section, "EnableDistantGrass", fallback=True)
            except (ValueError, configparser.Error, StopIteration) as error:
                raise ValueError("Cannot verify distant grass settings in the staged INI") from error
            if not enabled or not (1024 <= args.native_grass_limit < distance <= 200000):
                raise ValueError("--native-grass-limit needs enabled grass and a measured cutoff "
                                 "of 1024 or more below GrassMaxDistance. Use zero for strict cell exclusion.")
            args.require_grass = True
            print("Experimental loaded-cell grass enabled. Check the cutoff for this profile and display.")
        print("Staged settings:", " ".join(f"{k}={v}" for k, v in settings.items()))
    layers = args.grass_lod_layers or 4
    lod_options = ["--layers", "2"] if layers == 2 else []
    name = component(args.name or f"SkyrimNanite - {args.profile}")
    parent = base / "mods" if args.install else ROOT / "out/mo2"
    destination = parent / name
    check_name(destination, base, args.install)
    snow_prefs = projected_snow_prefs(profile) if args.landscape_textures else None
    if args.fast_reuse and not args.reuse_mod:
        raise ValueError("--fast-reuse requires --reuse-mod.")
    reuse_base = None
    if args.reuse_mod:
        if len(targets) == 1 and targets[0][0] == WORLD:
            previous = args.reuse_mod.resolve() / CACHE
            if not previous.is_dir():
                raise ValueError(f"Cannot find a previous cache in {previous}. Select the generated mod folder containing SKSE.")
            reuse_base = args.reuse_mod.resolve() / CACHE_ROOT
        else:
            reuse_base = args.reuse_mod.resolve() / CACHE_ROOT
            if not reuse_base.is_dir():
                raise ValueError(f"Cannot find a previous cache in {reuse_base}. Select the generated mod folder containing SKSE.")
    if args.grass_dir and not args.grass_dir.is_dir():
        raise ValueError(f"Missing grass directory: {args.grass_dir}")

    def world_label(world_hex, editor_id):
        return f"{editor_id} ({world_hex})" if editor_id else world_hex

    def options_for(world_hex, season=None):
        is_tamriel = world_hex == WORLD
        opts = ["--package", "--track-parents", "--atlas-size", str(args.atlas_size), "--max-atlas-slices", str(args.max_atlas_slices),
                "--format", "bc3", "--grass-stride", str(args.grass_stride)]
        if not is_tamriel:
            opts += ["--world", world_hex]
        if is_tamriel:
            if args.city_buildings:
                opts.append("--city-buildings")
            if args.quest_tree:
                opts.append("--quest-tree")
        if args.landscape_textures:
            opts.append("--landscape-textures")
            if snow_prefs:
                opts.append("--projected-snow")
        if args.ground_noise and not season and world_hex == targets[0][0]:
            opts.append("--ground-noise")
        if args.terrain_shadows:
            opts.append("--terrain-shadows")
        if args.static_lights:
            opts.append("--static-lights")
        if args.land_surface:
            opts.append("--land-surface")
        if is_tamriel and args.virtual_terrain:
            opts.append("--virtual-terrain")
        if args.mountain_shadows:
            opts.append("--mountain-shadows")
        if is_tamriel:
            if args.stock_object_lod:
                opts.append("--stock-object-lod")
            if args.native_city_lod:
                opts.append("--native-city-lod")
        if season or args.season:
            opts += ["--season", season or args.season]
        if not season and args.grass_season:
            opts += ["--grass-season", args.grass_season]
        if args.grass_dir:
            opts += ["--grass-dir", str(args.grass_dir.resolve())]
        return opts

    def reuse_for(world_hex):
        if reuse_base is None:
            return []
        candidates = [reuse_base / world_hex]
        if world_hex != WORLD:
            candidates.append(reuse_base / WORLD)
        for previous in candidates:
            if previous.is_dir() and any((previous / idx).is_file() for idx in REUSE_INDICES):
                inc = ["--reuse-cache", str(previous)]
                if args.fast_reuse:
                    inc.append("--fast-reuse")
                    print("Fast texture reuse enabled for unchanged local NTFS files.")
                print(f"Checking old meshes and textures against current sources during the cook: {previous}")
                return inc
        print("No reuse indices in the selected mod. Performing a full build with fresh indices.")
        return []

    world_summary = ", ".join(world_label(fid, edid) for fid, edid, _ in targets)
    print(f"Worldspaces ({len(targets)}): {world_summary} from {profile}\nStock data: {stock}\nPlugin: {stage}\nNew mod: {destination}", flush=True)
    if args.dry_run:
        for fid, edid, _ in targets:
            w_opts = options_for(fid)
            w_inc = reuse_for(fid)
            print(subprocess.list2cmdline([str(cook), *common, *w_opts, *w_inc, "--out", "<temp>"]))
            if lod_tool:
                print(subprocess.list2cmdline([str(lod_tool), "<temp>", *lod_options]))
        print("Preflight passed. Choose Build cache or remove --dry-run to create the mod.")
        return

    def add_season(season, cache, work, with_lod):
        """Bake the same world in one season and keep only what differs, in a folder inside it."""
        print(f"Building: Reading Tamriel in season {season}", flush=True)
        work.mkdir()
        if args.compact:
            compress_new_folder(work)
        result = subprocess.run([cook, *common, *options_for(WORLD, season), "--reuse-cache", str(cache), "--out", work])
        if result.returncode not in (0, 1):
            raise ValueError(f"Cook failed with exit code {result.returncode} for season {season}. Review the cooker output above.")
        land = inspect_landscape(work, args) if args.landscape_textures else None
        meshes, placements, failed, _ = inspect_meshes(work, allow_city_houses=args.city_buildings, landscape=land)
        affected = sum(item["placements"] for item in failed)
        if failed:
            print(f"Season {season}: {len(failed)} failed manifest entries affect {affected} of {placements} placements.",
                  file=sys.stderr)
            if not args.allow_partial:
                raise ValueError("Partial cook rejected. Use --allow-partial only if you accept the gaps.")
        inspect_profile_sources(work)
        if args.virtual_terrain:
            inspect_virtual_terrain(work, args)
        (work / "grass.slod").unlink(missing_ok=True)
        if with_lod and (work / "grass.sgrs").exists():
            baked = subprocess.run([lod_tool, work, *lod_options])
            if baked.returncode:
                raise ValueError(f"Grass LOD bake failed with exit code {baked.returncode}.")
        if subprocess.run([season_adder, cache, work, season]).returncode:
            raise ValueError(f"Could not add season {season}. Review the output above.")
        shutil.rmtree(work)
        folder = cache / season
        return dict(placements=placements, meshes=len(meshes), failed_meshes=len(failed), failed_placements=affected,
                    megabytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) // 1000000)

    explicit_require_grass = getattr(args, "_explicit_require_grass", args.require_grass)
    # Stage outside the live mods tree. A same-volume rename publishes only a complete mod.
    scratch = parent.resolve().parent if args.install else parent
    if not args.install:
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="snan-", dir=scratch) as tmp:
        mod = Path(tmp) / "mod"
        plugin = mod / PLUGIN
        (plugin / SHADERS).mkdir(parents=True)
        shutil.copy2(stage / "SkyrimNanite.dll", plugin / "SkyrimNanite.dll")
        if settings:
            (plugin / "SkyrimNanite.ini").write_bytes(ini)
        else:
            shutil.copy2(stage / "SkyrimNanite.ini", plugin / "SkyrimNanite.ini")
        for file in REQUIRED_SHADERS:
            shutil.copy2(stage / SHADERS / file, plugin / SHADERS / file)

        built = []
        any_partial = False
        total_failures = 0
        any_terrain = False
        any_grass_lod = False
        total_meshes = 0
        total_diffuse = 0
        total_normals = 0
        for idx, (world_hex, editor_id, allow_empty_skip) in enumerate(targets, 1):
            is_tamriel = world_hex == WORLD
            label = world_label(world_hex, editor_id)
            prefix = f"[{idx}/{len(targets)} {label}] " if len(targets) > 1 else ""
            work = Path(tmp) / ("cook" if len(targets) == 1 else f"cook-{world_hex}")
            work.mkdir()
            if args.compact:
                compress_new_folder(work)
            w_options = options_for(world_hex)
            w_incremental = reuse_for(world_hex)
            print(f"Building: {prefix}Reading {label}. Large profiles can take several minutes", flush=True)
            result = subprocess.run([cook, *common, *w_options, *w_incremental, "--out", work])
            if result.returncode not in (0, 1):
                raise ValueError(f"Cook failed with exit code {result.returncode} for {label}. Review the cooker output above.")
            print(f"Building: {prefix}Verifying and packaging {label}", flush=True)
            landscape = inspect_landscape(work, args) if args.landscape_textures and (work / "world.smtl").exists() else None
            if args.landscape_textures and is_tamriel and landscape is None:
                landscape = inspect_landscape(work, args)
            parent_links = []
            diffuse_warnings = []
            try:
                meshes, placements, failed, snow = inspect_meshes(
                    work, expected_world=int(world_hex, 16),
                    allow_city_houses=(is_tamriel and args.city_buildings),
                    landscape=landscape, parent_links=parent_links,
                    diffuse_warnings=diffuse_warnings,
                )
            except ValueError as exc:
                if allow_empty_skip and not is_tamriel and (
                    "Invalid or empty world scan" in str(exc) or "no renderable geometry" in str(exc)
                ):
                    print(f"{prefix}Skipping {label}: no renderable distant geometry.", flush=True)
                    continue
                raise
            if diffuse_warnings:
                print(f"Check the diffuse textures on {len(diffuse_warnings)} meshes. "
                      "Their names suggest normal maps. See diffuse_warnings in build.json.", file=sys.stderr)
            failures = len(failed)
            affected = sum(item["placements"] for item in failed)
            partial = bool(result.returncode or failures)
            if partial:
                print(f"Partial cook, {failures} failed manifest entries affect {affected} of {placements} scanned placements.",
                      file=sys.stderr)
                for entry in sorted(failed, key=lambda item: -item["placements"])[:10]:
                    print(f"  {entry['placements']} placements for {entry['mesh']} ({entry['reason']!r})", file=sys.stderr)
                if not args.allow_partial:
                    raise ValueError("Partial cook rejected. Check your Data folder and missing files above. "
                                     "Choose More options → Allow missing meshes (--allow-partial) only if you accept the gaps.")
            any_partial |= partial
            total_failures += failures
            files = {"world.swld": "world.swld", "world.sman": "world.sman", "diffuse.satl": "diffuse.satl"}
            sources = inspect_profile_sources(work)
            files["world.ssrc"] = "world.ssrc"
            if landscape:
                files["world.smtl"] = "world.smtl"
            if (work / "world.semi").is_file():
                files["world.semi"] = "world.semi"
            if (work / "world.sani").is_file():
                files["world.sani"] = "world.sani"
            if args.static_lights:
                if not (work / "world.slit").is_file():
                    raise ValueError("Missing requested static light cache")
                files["world.slit"] = "world.slit"
            if (work / "world.sfx").is_file():
                files["world.sfx"] = "world.sfx"
            parents = None
            if (work / "world.spar").exists():
                parents = inspect_parents(work, args=args, parent_links=parent_links)
                files["world.spar"] = "world.spar"
                if parent_links:
                    coverage = parents["coverage"]
                    print(f"Parent coverage verified for {coverage['placements']} linked placements using "
                          f"{coverage['controls']} controls, {coverage['initially_hidden']} initially hidden.")
            elif parent_links:
                # An integrated scan with no representable controls emits no catalog.
                inspect_parent_coverage(parent_links, {})
            if is_tamriel:
                if bool(parents and parents.get("quest_stages")) != args.quest_tree:
                    raise ValueError("Quest tree request and SPAR version disagree")
                if args.quest_tree:
                    norm_src = normal_atlas_file(work)
                    if not norm_src or not set(parents["quest_meshes"]) <= meshes.keys():
                        raise ValueError("Quest tree geometry or materials missing from package")
                if args.city_buildings:
                    if args.preset:
                        require_file(work / "city-buildings.txt", "Missing city building scan report.")
                    files["city-buildings.txt"] = "city-buildings.txt"
            if args.land_surface:
                # Never publish a partial pair or silently omit the primary world.
                if is_tamriel or any((work / k).exists() for k in ("world.land", "land.satl")):
                    for k in ("world.land", "land.satl"):
                        require_file(work / k, "Missing LAND sidecar " + k)
                        if not (work / k).stat().st_size or (work / k).is_symlink():
                            raise ValueError("Invalid LAND sidecar " + k)
                        files[k] = k
            virtual = None
            if args.virtual_terrain and is_tamriel:
                virtual = inspect_virtual_terrain(work, args)
                files.update({name: name for name in VIRTUAL_TERRAIN_FILES})
            terrain = None
            if args.terrain_shadows:
                if is_tamriel or (work / "terrain.sthf").exists():
                    terrain = inspect_terrain(work)
                    files["terrain.sthf"] = "terrain.sthf"
                    any_terrain = True
                    if args.mountain_shadows and (work / "mountains.sthf").exists():
                        terrain["mountains"] = inspect_terrain(work, land=terrain)
                        files["mountains.sthf"] = "mountains.sthf"
                else:
                    print(f"{prefix}No terrain.sthf produced for {label}; publishing without terrain shadows for this world.")
            diffuse = atlas_count(work / "diffuse.satl", 0, args)
            normals = 0
            norm_src = normal_atlas_file(work)
            if norm_src:
                normals = atlas_count(work / norm_src, 1, args)
                files[norm_src] = "normal.satl"
            if args.preset:
                if is_tamriel and (diffuse < 2 or normals < 2):
                    raise ValueError("High detail needs both diffuse and normal atlas textures beyond the fallback slice.")
                if not is_tamriel and diffuse < 2:
                    raise ValueError(f"High detail needs diffuse atlas textures beyond the fallback slice for {label}.")
                if not is_tamriel and normals < 2:
                    print(f"{prefix}Warning: {label} has no normal atlas textures beyond fallback slice.")
            grass = work / "grass.sgrs"
            if grass.exists():
                with grass.open("rb") as stream:
                    magic, version, models, verts, indices, cells, instances, strings = read_fields(stream, "4s7I")
                    vertex, model = (28, 44) if version == 2 else (16, 40)
                    expected = 32 + model * models + vertex * verts + 4 * indices + 40 * cells + 16 * instances + strings
                    if (magic != b"SGRS" or version not in (1, 2) or not cells or not instances
                            or expected != grass.stat().st_size):
                        raise ValueError("Invalid grass cache")
                files["grass.sgrs"] = "grass.sgrs"
            elif (is_tamriel and (args.require_grass or args.grass_dir or lod_tool)) or (
                not is_tamriel and (explicit_require_grass or args.grass_dir)
            ):
                raise ValueError(f"No grass.sgrs produced for {label}. Check the NGIO grass cache or build without grass options.")
            else:
                print(f"{prefix}No grass.sgrs produced for {label}. Publishing without distant grass.")
            for idx_name in REUSE_INDICES:
                if (work / idx_name).is_file():
                    files[idx_name] = idx_name
            grass_lod = None
            if lod_tool and "grass.sgrs" in files:
                print(f"{prefix}Baking grass LOD from the verified grass and diffuse atlas...", flush=True)
                companion = work / "grass.slod"
                companion.unlink(missing_ok=True)
                baked = subprocess.run([lod_tool, work, *lod_options])
                if baked.returncode:
                    raise ValueError(f"Grass LOD bake failed with exit code {baked.returncode}.")
                metadata = inspect_grass_lod(companion, models, diffuse, layers)
                if metadata["meshes"]:
                    grass_lod = metadata
                    files["grass.slod"] = "grass.slod"
                    any_grass_lod = True
                elif is_tamriel and args.preset and not args.allow_source_grass:
                    raise ValueError("No eligible grass LOD meshes. Check NGIO or use --allow-source-grass "
                                     "to keep the original grass meshes at distance.")
                else:
                    print(f"{prefix}No eligible grass LOD meshes. Using source grass without grass.slod. "
                          "EnableGrassLOD=false. This can increase GPU time.")
            cache = mod / cache_dir(world_hex)
            cache.mkdir(parents=True)
            for source, target in files.items():
                (work / source).rename(cache / target)
            stage_meshes(work, cache, meshes)
            report = dict(profile=args.profile, profile_sha256=inputs,
                          world_form_id=world_hex,
                          **({"world_editor_id": editor_id} if editor_id else {}),
                          placements=placements, meshes=len(meshes),
                          profile_sources=sources,
                          partial=partial, failed_meshes=failures, snow_projections=snow,
                          failed_placements=affected, missing_geometry=failed,
                          diffuse_warnings=diffuse_warnings,
                          diffuse_slices=diffuse, normal_slices=normals,
                          grass="grass.sgrs" in files, grass_lod_requested=args.grass_lod, grass_lod=grass_lod,
                          land_surface="world.land" in files, terrain_shadows=terrain, enable_parents=parents, landscape_textures=landscape[2] if landscape else None,
                          cook_options=w_options,
                          compact_requested=args.compact,
                          reuse_requested=bool(w_incremental), fast_reuse="--fast-reuse" in w_incremental,
                          reuse_indices=[idx_name for idx_name in REUSE_INDICES if idx_name in files])
            if virtual:
                report["virtual_terrain"] = virtual
            if is_tamriel and args.seasons:
                report["seasons"] = {season: add_season(season, cache, Path(tmp) / f"season-{season}", bool(grass_lod))
                                     for season in args.seasons}
            if is_tamriel and args.stock_object_lod:
                native = work / "stock-objects"
                report["stock_object_lod"] = verify_stock_objects(native)
                target = mod / STOCK_OBJECTS
                target.parent.mkdir(parents=True, exist_ok=True)
                native.rename(target)
            if is_tamriel and args.native_city_lod:
                report["native_city_lod"] = stage_native_city(work / "native-city", cache / "diffuse.satl", mod, args)
            if "--ground-noise" in w_options:
                report["ground_noise_sha256"] = stage_ground_noise(work / "noise.dds", mod)
            if snow_prefs:
                report["snow_prefs_sha256"] = snow_prefs
            if args.preset:
                report["preset"] = args.preset
                if args.allow_source_grass:
                    report["source_grass_fallback"] = grass_lod is None
            total_meshes += len(meshes)
            total_diffuse += diffuse
            total_normals += normals
            built.append((world_hex, editor_id, cache, report))

        if not built:
            raise ValueError("No selected worldspaces produced renderable geometry.")
        if not args.preset:
            if args.terrain_shadows and any_terrain:
                set_plugin_bool(plugin / "SkyrimNanite.ini", "TerrainShadows", True)
            if lod_tool:
                set_plugin_bool(plugin / "SkyrimNanite.ini", "EnableGrassLOD", any_grass_lod)
        elif not any_grass_lod:
            settings["EnableGrassLOD"] = "false"
            set_plugin_bool(plugin / "SkyrimNanite.ini", "EnableGrassLOD", False)
        if args.land_surface and any(rep["land_surface"] for _, _, _, rep in built):
            set_plugin_bool(plugin / "SkyrimNanite.ini", "LandSurface", True)
            settings["LandSurface"] = "true"
        for _, _, cache, report in built:
            if settings:
                report["staged_settings"] = dict(settings)
            (cache / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if len(built) > 1:
            index_doc = {
                "profile": args.profile,
                "worldspaces": [
                    {
                        "form_id": fid,
                        "editor_id": edid,
                        "placements": rep["placements"],
                        "meshes": rep["meshes"],
                        "diffuse_slices": rep["diffuse_slices"],
                        "normal_slices": rep["normal_slices"],
                        "grass": rep["grass"],
                        "grass_lod": rep["grass_lod"] is not None,
                        "terrain_shadows": rep["terrain_shadows"] is not None,
                        "partial": rep["partial"],
                    }
                    for fid, edid, _, rep in built
                ],
            }
            (mod / CACHE_ROOT / "index.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")
        if (profile_hashes(profile) != inputs or
                (args.landscape_textures and projected_snow_prefs(profile) != snow_prefs)):
            raise ValueError("Input profile changed during the cook. Rerun with a stable profile.")
        if args.stock_object_lod:
            check_stock_overwrite(base, mod / STOCK_OBJECTS)
        check_name(destination, base, args.install)
        mod.rename(destination)  # Windows refuses to replace a destination created during the cook.
    if len(built) == 1:
        print(f"Published {total_meshes} meshes, {total_diffuse} diffuse and {total_normals} normal slices in {destination}")
    else:
        print(f"Published {len(built)} worldspaces ({total_meshes} meshes total) in {destination}")
    print(f"Total scan, cook and packaging time: {time.monotonic() - start:.1f} s")
    if any_partial:
        print(f"Partial build accepted. {total_failures} failed mesh entries may cause gaps in the distance.")
    if args.install:
        print(f"Refresh MO2 and enable only this SkyrimNanite mod in profile {args.profile!r}.")
    else:
        print("Staged only. Copy the entire new mod folder into your MO2 mods directory to install it.")
    if args.stock_object_lod:
        print("If using CRDW LOAD, rebuild its profile-specific directory cache after enabling this mod. "
              "Use Mode=s:CACHE once, then restore Mode=s:LOAD.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True, type=Path, help="Instance root containing profiles or MODS/profiles")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--profile", help="Exact MO2 profile folder name")
    selection.add_argument("--list-profiles", action="store_true", help="Print profile folder names and exit")
    parser.add_argument("--list-worldspaces", action="store_true",
                        help="List exterior worldspaces in the selected profile and exit")
    parser.add_argument("--worldspace", action="append", default=[], metavar="FORMID_OR_EDID",
                        help="Target worldspace FormID (0x... / 8 hex) or EditorID; repeat for multiple worlds (default: 0000003C)")
    parser.add_argument("--all-worldspaces", action="store_true",
                        help="Build all eligible exterior worldspaces in the profile into one mod")
    parser.add_argument("--exclude-worldspace", action="append", default=[], metavar="FORMID_OR_EDID",
                        help="With --all-worldspaces, skip a worldspace by FormID or EditorID (repeatable)")
    parser.add_argument("--min-refs", type=int, default=None,
                        help="With --all-worldspaces, require at least N placed references (default: 1)")
    parser.add_argument("--stock-data", type=Path, help="Override <instance>/Stock Game/Data")
    parser.add_argument("--build-dir", type=Path, help="Use an explicit CMake build instead of the bundled kit")
    parser.add_argument("--name", help="New mod folder name (default: SkyrimNanite - PROFILE)")
    parser.add_argument("--reuse-mod", type=Path, help="Read a prior mod folder to reuse verified meshes and texture slices")
    parser.add_argument("--fast-reuse", action="store_true",
                        help="With --reuse-mod, skip DDS reads for matching local NTFS identities (default checks content)")
    parser.add_argument("--preset", choices=("high-detail",),
                        help="Opt in to ENB lighting, 512px atlases, city buildings, terrain shadows and "
                             "two-layer grass LOD. Requires NGIO grass and more VRAM.")
    parser.add_argument("--allow-source-grass", action="store_true",
                        help="With high detail, keep the original grass meshes if a valid bake has no eligible "
                             "proxies. This may increase GPU time. Missing grass or failed bakes still stop.")
    parser.add_argument("--atlas-size", type=int, choices=(64, 128, 256, 512), help="Default 128, high detail 512")
    parser.add_argument("--max-atlas-slices", type=int, default=4096)
    parser.add_argument("--grass-dir", type=Path, help="Override loose grass files from MO2")
    parser.add_argument("--grass-season", choices=("win", "spr", "sum", "aut"),
                        help="Grass set to bake when the cache has one per season (default: unseasoned, then summer)")
    parser.add_argument("--seasons", metavar="win,aut",
                        help="Experimental. Also bake Tamriel in these seasons of Seasons of Skyrim. "
                             "The plugin switches to them during loading screens")
    parser.add_argument("--season", choices=("win", "spr", "sum", "aut"),
                        help="Experimental. Bake the world as Seasons of Skyrim shows it in this season")
    parser.add_argument("--grass-stride", type=int, choices=range(1, 17), help="Default 3")
    parser.add_argument("--require-grass", action="store_true", help="Reject a missing grass cache")
    parser.add_argument("--native-grass-limit", type=int, metavar="UNITS",
                        help="Experimental. Measured upper bound of visible native grass. "
                             "Use 0 to exclude every loaded cell. Positive values require a grass cache.")
    parser.add_argument("--grass-lod", action="store_true",
                        help="Bake and enable experimental distant grass proxies. Requires grass.sgrs.")
    parser.add_argument("--grass-lod-layers", type=int, choices=(2, 4),
                        help="With --grass-lod, use two paired depth layers or the original four (default).")
    parser.add_argument("--city-buildings", action="store_true",
                        help="Try verified Whiterun and Solitude buildings and refresh known Whiterun LOD panels (experimental)")
    parser.add_argument("--quest-tree", action="store_true",
                        help="Private experiment for all six verified Gildergreen stages. Requires --city-buildings, "
                             "The Gildergreen Grows, live enable parent tracking and a profile without active DynDOLOD plugins.")
    parser.add_argument("--landscape-textures", action="store_true",
                        help="Use verified landscape STAT material overrides where both texture atlases fit")
    parser.add_argument("--wide-detail", action="store_true",
                        help="Include --grid-continuity, target 1 px object detail through 11 cells and "
                             "enable predictive geometry streaming without expanding Skyrim's loaded grid")
    parser.add_argument("--grid-continuity", action="store_true",
                        help="Enable the experimental visual ring, materials, sun shadows, handoff and --land-surface")
    parser.add_argument("--walk-test", action="store_true",
                        help="Enable grid continuity and the five optional 2e features. Wide detail is independent.")
    parser.add_argument("--ground-noise", action="store_true",
                        help="Experimental. Add a copy of the profile's distant ground noise that no longer darkens the "
                             "ground, so it keeps its colour as you come close. Give the new mod priority over landscape mods.")
    parser.add_argument("--static-lights", action="store_true",
                        help="Collect eligible point lights for the optional StaticLights experiment")
    parser.add_argument("--land-surface", action="store_true",
                        help="Compile and enable experimental textured LAND detail outside loaded cells. Includes terrain shadows.")
    parser.add_argument("--virtual-terrain", action="store_true",
                        help="Cook and enable experimental Tamriel LAND clusters and materials. Includes terrain shadows.")
    parser.add_argument("--terrain-shadows", action="store_true",
                        help="Bake and enable experimental distant terrain shadows from LAND records")
    parser.add_argument("--mountain-shadows", action="store_true",
                        help="Include verified opaque mountain peaks in the terrain shadow pass. Requires --terrain-shadows.")
    parser.add_argument("--stock-object-lod", action="store_true",
                        help="Experimental. Stage the game's Tamriel object tiles as loose files on a clean "
                             "profile. Overrides other object LOD. Keep the generated mod private.")
    parser.add_argument("--native-city-lod", action="store_true",
                        help="Experimental. Restore verified archived Whiterun city materials as loose pairs. "
                             "Requires --stock-object-lod, --city-buildings and 256 or 512 textures.")
    parser.add_argument("--allow-partial", action="store_true", help="Accept cooker exit 1 for failed meshes")
    parser.add_argument("--install", action="store_true", help="Publish to the instance's mods folder instead of out/mo2")
    parser.add_argument("--compact", action="store_true",
                        help="Use Windows NTFS compression for this new cache. Keeps the same files and detail.")
    parser.add_argument("--check-lod", action="store_true",
                        help="Check CRDW and generated LOD. With --dry-run also compare saved CRDW files.")
    parser.add_argument("--dry-run", action="store_true", help="Preflight and print commands without writing or launching tools")
    args = parser.parse_args(argv)
    if args.list_worldspaces and not args.profile:
        parser.error("--list-worldspaces requires --profile")
    if args.all_worldspaces and args.worldspace:
        parser.error("--all-worldspaces cannot be combined with --worldspace")
    if args.exclude_worldspace and not args.all_worldspaces:
        parser.error("--exclude-worldspace requires --all-worldspaces")
    if args.min_refs is not None and not args.all_worldspaces:
        parser.error("--min-refs requires --all-worldspaces")
    if args.min_refs is not None and args.min_refs < 1:
        parser.error("--min-refs must be >= 1")
    if not 1 <= args.max_atlas_slices <= 4096:
        parser.error("--max-atlas-slices must be 1..4096")
    if args.allow_source_grass and not args.preset:
        parser.error("--allow-source-grass requires --preset high-detail")
    if args.seasons is not None:
        args.seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
        if not args.seasons or len(set(args.seasons)) != len(args.seasons) or not set(args.seasons) <= {"win", "spr", "sum", "aut"}:
            parser.error("--seasons takes a list such as win,aut")
        if args.season or args.quest_tree or args.stock_object_lod or args.native_city_lod:
            parser.error("--seasons cannot be combined with --season, --quest-tree, --stock-object-lod or --native-city-lod")
        # Without this, a profile whose grass comes per season has no grass of its own for the usual world.
        args.grass_season = args.grass_season or "sum"
    args._explicit_require_grass = args.require_grass
    if args.preset == "high-detail":
        for key, value in (("atlas_size", 512), ("grass_stride", 3), ("grass_lod_layers", 2)):
            if key == "grass_stride" and args.allow_source_grass and args.grass_stride:
                continue  # The proxies were calibrated for 3. Source grass can be any density.
            if getattr(args, key) not in (None, value):
                parser.error(f"--preset high-detail requires --{key.replace('_', '-')} {value}")
            setattr(args, key, value)
        if args.max_atlas_slices < 2:
            parser.error("--preset high-detail requires more than the fallback slice")
        # Without the landscape textures, rocks and banks show the ground of their own mesh, whatever the
        # plugin asks for. That is about 20,000 placements in LoreRim and in Nolvus.
        args.city_buildings = args.landscape_textures = args.terrain_shadows = args.grass_lod = args.require_grass = True
    args.atlas_size = args.atlas_size or 128
    args.grass_stride = args.grass_stride or 3
    try:
        build(args)
    except (OSError, ValueError, struct.error) as error:
        print(f"SkyrimNanite: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
