# SkyrimNanite 0.5.0 - GPU-Driven Clustered Geometry & Runtime Distant World for Skyrim SE/AE & VR (Experimental)

UE5 Nanite-inspired virtualized meshlet DAGs, continuous screen-space error LOD, 2-phase Hi-Z occlusion culling, and GPU-compacted `DrawInstancedIndirect` rendering built natively on **Direct3D 11 / Shader Model 5.0** for Skyrim SE/AE (and experimental Skyrim VR 1.4.15 in the same DLL).

**Tested in game** on Steam 1.5.97 and 1.6.1170. This build also offers **experimental support**
for Steam 1.6.640 and 1.7.104, GOG 1.6.659 and 1.6.1179, and **Skyrim VR 1.4.15** (included in the
same `SkyrimNanite.dll`; stereo safety is enforced at runtime and **VR headset validation is still
pending**). Some players report success on 1.7.x; only 1.7.104 is enabled in that series. Use
SKSE64/SKSEVR for your store and game version and the matching Address Library (desktop SE/AE
needs no VR libraries). See [game versions and verification](docs/RUNTIME_SUPPORT.md) and
[Skyrim VR notes](docs/SKYRIM_VR.md).

## Installation

Install `SkyrimNanite-0.5.0.zip` in MO2 or Vortex. Replace the previous version as a unit so the plugin, Builder and cooker match. Disable any older VR overlay. Launch through [SKSE](https://skse.silverlock.org/).

- **SE and AE** use SKSE64 and the [Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/32444) for your game version. No VR libraries are needed.
- **Skyrim VR 1.4.15** uses SKSEVR 2.0.12 and the [VR Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/58101). The same DLL handles both eyes and uses a separate cache. This build has not been tested in a headset. The desktop settings panel, world map rendering, shadows and several effects stay off in VR.

## Upgrading from 0.4.x

Keep your existing cache. With the default `AutoBuild=true`, the first launch refreshes older profiles once, even if the mod list is unchanged. The builder reuses compatible meshes and textures. Allow extra time and disk space for this first launch.

If you disabled automatic builds, temporarily enable `AutoBuild` under `[Cache]` in `SkyrimNanite_Custom.ini` for one launch. You can turn it off again after the refresh. A generated cache installed as a separate mod takes priority. Disable that cache mod to switch to automatic builds, or rebuild it separately with the matching kit.

If the update fails, keep the old files and check `build.log` for a missing world or season. Fix the input before retrying. Skyrim can show its own distant scenery while the old cache is out of date.

## Changes in game

- Restored foliage on trees that could appear as bare trunks or disappear, including green aspens in Beyond Skyrim: Bruma.
- Preserved more of the Imperial City skyline where generated scenery meets the original distant landscape.
- Improved distant grass color and blade detail.
- Reduced gaps as Skyrim takes over nearby objects and when returning from seasonal variants.
- Added optional geometry compression, GPU memory controls and a distance cutoff for tree sway. These options start disabled.

Some rocks and small trees near the Bruma shoreline can still change as the view loads. Some modded standing stones can briefly flash on approach. In a river scene tested with ENB, the water seam remained visible with Skyrim Nanite disabled. Its cause is still unknown.

See the [changelog](CHANGELOG.md) for previous releases.

On desktop, press `Shift+Home` or `Ctrl+Shift+N` for the in-game panel. Press `Ctrl+Shift+F9` to compare the view with Skyrim Nanite on and off.

### What it replaces, next to xLODGen and DynDOLOD

```text
Part of the distance                   Skyrim Nanite                         xLODGen          DynDOLOD / TexGen
--------------------------------------------------------------------------------------------------------------------
Distant buildings, rocks, ruins        Yes, real 3D models of your mods      No               Object LOD
Distant trees                          Yes, 3D models of your trees          No               Tree LOD (billboard/3D)
Distant grass                          Yes, from an NGIO grass cache         No               Grass LOD (DynDOLOD 3)
Terrain LOD meshes and textures        No, keeps yours                       Yes              No
Distant water                          No, the game's own                    With terrain     No
Moving and switching objects           Windmill sails, enable parents        No               DynDOLOD.esp/.dll
3D world map                           No, keeps yours                       Terrain          Objects and trees
Worlds                                 Tamriel, DLC, auto-found and visited  Any you pick     Any you pick
```

So keep xLODGen (or your terrain LOD) installed. Skyrim Nanite hides the game's object and tree LOD only while it is on, so DynDOLOD can stay too, and `Ctrl+Shift+F9` switches back to it.

**Built once, streamed while you play.** Skyrim Nanite does not make LOD every frame. The first launch builds a cache on disk from your mods: every model split into small clusters at several levels of detail, plus texture atlases. A mod update, a change to build settings or a new cache recipe can trigger a refresh. While you play, the plugin streams parts of that cache to the graphics card, and each frame the GPU only chooses which of the already built levels to draw for each cluster, by its size on screen.

### Logs for a bug report

- `Documents\My Games\Skyrim Special Edition\SKSE\SkyrimNanite.log`: the game, every launch.
- `%LOCALAPPDATA%\SkyrimNanite\Logs\build.log` and `build-background.log`: the build window and worlds built
  while playing. `[Cache] LogPath=` moves them (`LogPath=cache` uses `<CachePath>\Logs`) and keeps a copy of
  `SkyrimNanite.log` there.
- `<cache folder>\<profile>\gpu-hang.ini`: written when the graphics driver reset while drawing. With
  `Detail=auto`, a reset on High makes the next build Balanced.

## License

[GNU General Public License, version 3](LICENSE). Every download comes with
the matching source: `scripts/package_mod.py` writes a source archive next to
the mod's zip. The libraries and their licenses are in the
[third-party notices](docs/THIRD_PARTY.md).

## Architecture Overview

- **`src/core/` (`SkyrimNaniteFormat` + `SkyrimNaniteCore`)**:
  - `.snan` binary & GPU-ready meshlet DAG format (32B zero-crack `float3` + octahedral normal/tangent vertices, 80B clusters with normal-cone backface bounds, 32B monotonic DAG groups & spatial BVH nodes).
  - `DagBuilder`: hierarchical cluster DAG builder using `zeux/meshoptimizer` + `clusterlod.h` (border-locked attribute simplification + foliage border dilation).
  - `NifLoader`: Skyrim SE `BSTriShape` / `BSLODTriShape` / `BSLightingShaderProperty` extractor via `ousnius/nifly` (supports disk and zero-copy in-memory BSA payloads).
- **`src/world/` (`SkyrimNaniteWorldLib`)**:
  - Multi-plugin `.esm`/`.esp`/`.esl` `WRLD`/`CELL`/`REFR` scanner with master FormID remapping, ESL light slots, zlib record decompression, override/deletion/disabled merging, and `.swld` binary world cache.
  - Full BSA v104 (zlib via `miniz`) and v105 (LZ4 frame via `lz4`) archive extractor + loose-override `VirtualFileSystem`.
- **`src/pipeline/` (`SkyrimNanitePipelineLib`)**:
  - Multi-threaded incremental `WorldCooker` (`.swld` + VFS -> content-hashed `.snan` cache + `.sman` manifest).
  - `DistantTextureAtlas`: hardware D3D11 resampler + `cs_5_0` **BC3 (DXT5)** block compressor baking up to **4,096 slices** across two D3D11 `Texture2DArray` resources with full mip chains in one `.satl` file.
- **`src/viewer/` (`SkyrimNaniteViewerLib` + `SkyrimNaniteViewer`)**:
  - Full D3D11 SM5.0 Path 1 GPU-driven renderer (multi-pass compute DAG cut, 2-phase Hi-Z occlusion culling in Reverse-Z `D32_FLOAT` or Standard-Z, GPU triangle compaction, `DrawInstancedIndirect` vertex pulling, BC3 `Texture2DArray` sampling + alpha-test, external-device/external-target composite pass for live Skyrim).
  - Interactive Win32 + ImGui sandbox viewer (`Lit`, `ClusterID`, `LodLevel`, `Normals`, `Overdraw`, `Wireframe`) and headless `--benchmark` CLI.
- **`src/skse/` (`SkyrimNanite.dll`)**:
  - Swapchain-free late-hook SKSE plugin for [these game versions](docs/RUNTIME_SUPPORT.md) via `CommonLibSSE-NG` and `Detours`. Verify ENB, Community Shaders, ReShade and frame generation with each configuration.
  - Conditional `.bto`/`.btt` draw-filter suppression in `SetupAndDrawPass` across normal, depth-prepass (`0x00..0x0C`), 3D World Map (`WorldMap=auto`), and water-reflection passes (preserving `.btr` terrain LOD, Flat/Paper World Maps, and the Local Map), `BSShaderAccumulator::FinishAccumulatingDispatch (0x2A)` main + planar water-reflection injection, `D3D11StateGuard`, live `ActiveCellMask` exclusion, runtime `GlowAtlas`, and `NaniteRuntimeBackend`.

## Building from Source

Requires Visual Studio 2022, CMake 3.24+, `VCPKG_ROOT` (`spdlog`, `simpleini`, `directxmath`, `directxtk`, `imgui`, `catch2`), and `TRP_DEPENDENCY_ROOT` (`CommonLibSSE-NG`, `detours`, `vcpkg_installed`).

```powershell
# 1. Fetch third-party C++ libraries (meshoptimizer, nifly, lz4, miniz)
.\scripts\fetch_deps.ps1

# Configure and package the universal release
cmake --preset vr -DSNAN_VR=ON -DSNAN_HARDWARE_TESTS=OFF
cmake --build --preset vr-release -- /m:3
python -I -B scripts/check_plugin_query.py out/build/vr/stage/Release/SKSE/Plugins/SkyrimNanite.dll --vr
python -B scripts/package_mod.py --build-dir out/build/vr
ctest --test-dir out/build/vr -C Release --output-on-failure
```

The default preset builds for desktop only. Use the VR preset above for the combined package and verify the extracted DLL with `check_plugin_query.py --vr`.
