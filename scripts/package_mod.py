"""Produce the mod that players install: one zip for Mod Organizer 2, Vortex or a manual install."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import build_mo2_cache as cache


NAME = "SkyrimNanite-0.5.1"
ROOT = cache.ROOT
TOOLS = ("SkyrimNaniteBuilder.exe", "snan_cook_world.exe")


def is_vr_build(build):
    config = build / "CMakeCache.txt"
    if not config.is_file():
        return False
    for line in config.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.partition(":")[0] == "SNAN_VR":
            value = value.strip().upper()
            if value in {"ON", "TRUE", "YES", "Y"}:
                return True
            if re.fullmatch(r"[+-]?0X[0-9A-F]+", value):
                return int(value, 16) != 0
            if re.fullmatch(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:E[+-]?[0-9]+)?", value):
                return float(value) != 0
            return False
    return False


def git(*arguments):
    return subprocess.run(["git", "-C", str(ROOT), *arguments], check=True, capture_output=True, text=True).stdout.strip()


def source_note(commit, changed, name=NAME, all_runtimes=False):
    """What the GPL asks for next to the binaries: which source they were built from and how to get it."""
    runtime_line = (
        "All-runtime SE/AE + Skyrim VR 1.4.15 build (SNAN_VR=ON): one SkyrimNanite.dll and one shared\n"
        "desktop-default INI; VR stereo safety is enforced at runtime after config load and hot reload.\n"
        "Skyrim VR 1.4.15 support is experimental and has not yet been validated on a VR headset.\n\n"
        if all_runtimes else ""
    )
    return (f"{name} is free software under the GNU General Public License, version 3. See LICENSE.\n\n"
            f"Built from commit {commit}{' with further changes' if changed else ''}.\n"
            f"{runtime_line}"
            "Matching GPLv3 source and build scripts are available at no charge on GitHub:\n"
            "https://github.com/theosw/SkyrimNanite\n\n"
            "Licenses\\THIRD_PARTY.md lists the libraries and their exact versions.\n")


def files(build):
    """Archive paths, relative to the game's Data folder, and the files behind them."""
    stage = build / "stage/Release"
    plugins = stage / cache.PLUGIN
    own = cache.PLUGIN / "SkyrimNanite"
    result = {cache.PLUGIN / name: plugins / name for name in ("SkyrimNanite.dll", "SkyrimNanite.ini")}
    if (plugins / "SkyrimNanite.ini").read_bytes() != (ROOT / "package" / cache.PLUGIN / "SkyrimNanite.ini").read_bytes():
        raise ValueError("Stale INI. Rebuild Release first.")
    for name in cache.REQUIRED_SHADERS:
        file = plugins / cache.SHADERS / name
        if file.read_bytes() != (ROOT / "src/viewer/Shaders" / name).read_bytes():
            raise ValueError(f"Stale shader {name}. Rebuild Release first.")
        result[cache.PLUGIN / cache.SHADERS / name] = file
    for name in TOOLS:
        staged, built = stage / own / "Tools" / name, build / "Release" / name
        if staged.read_bytes() != built.read_bytes():
            raise ValueError(f"Stale tool {name}. Rebuild Release first.")
        result[own / "Tools" / name] = staged
    notices = ROOT / "docs/third_party"
    if not notices.is_dir() or not any(notices.iterdir()):
        raise ValueError("Missing dependency notices")
    for file in notices.rglob("*"):
        if file.is_file() and file.suffix.lower() in {".md", ".txt"}:
            result[own / "Licenses" / file.relative_to(notices)] = file
    result[own / "Licenses" / "THIRD_PARTY.md"] = ROOT / "docs/THIRD_PARTY.md"
    result[own / "LICENSE"] = ROOT / "LICENSE"
    result[own / "RUNTIME_SUPPORT.md"] = ROOT / "docs/RUNTIME_SUPPORT.md"
    for file in result.values():
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty release file {file}")
        if file.suffix in {".dll", ".exe"} and re.search(rb"[A-Za-z]:[\\/]Users[\\/]", file.read_bytes()):
            raise ValueError(f"{file.name} names a user's folder. Configure and rebuild Release first.")
    return result


def package(build, destination, name=None, include_source=True):
    entries = files(build)
    vr = is_vr_build(build)
    archive_name = name or NAME
    if vr:
        # Single all-runtime mod archive: same DLL, tools, shaders, shared desktop-default INI
        # (VR enforces Config::RestrictToStereoSurfaces() at runtime after load and hot reload),
        # plus VR documentation. No optional overlay, second DLL, or FOMOD.
        entries[cache.PLUGIN / "SkyrimNanite/SKYRIM_VR.md"] = ROOT / "docs/SKYRIM_VR.md"
    commit, changed = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / (archive_name + ".zip")
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        tmp = Path(temp) / output.name
        with ZipFile(tmp, "w") as archive:
            for path, source in sorted(entries.items()):
                info = ZipInfo(path.as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
                archive.writestr(info, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
            info = ZipInfo((cache.PLUGIN / "SkyrimNanite/SOURCE.txt").as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, source_note(commit, changed, archive_name, all_runtimes=vr), compress_type=ZIP_DEFLATED)
        with ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Archive verification failed")
        tmp.replace(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output} ({len(entries) + 1} files, {output.stat().st_size / 1e6:.1f} MB)\nSHA256 {digest}")
    if include_source:
        source = destination / (archive_name + "-source.zip")
        if changed:
            source.unlink(missing_ok=True)
            print("Uncommitted changes, so no source archive. Commit first for a zip that you hand out.")
        else:
            git("archive", "--format=zip", f"--prefix={archive_name}/", f"--output={source.resolve()}", "HEAD")
            print(f"{source} ({commit})")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "out/build/default")
    parser.add_argument("--out", type=Path, default=ROOT / "out/mod")
    parser.add_argument("--name", default=None, help="Optional archive base name without .zip")
    parser.add_argument("--no-source", action="store_true", help="Skip creating the matching -source.zip archive")
    args = parser.parse_args()
    package(args.build_dir, args.out, name=args.name, include_source=not args.no_source)
