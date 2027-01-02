# Changelog

## 0.5.0

**One download now covers Skyrim SE, AE and experimental Skyrim VR.** The update restores missing distant trees and scenery, improves grass detail and changes how older caches refresh.

### Installation

Install `SkyrimNanite-0.5.0.zip` in MO2 or Vortex. Replace the previous version as a unit so the plugin, Builder and cooker match. Disable any older VR overlay. Launch through [SKSE](https://skse.silverlock.org/).

- **SE and AE** use SKSE64 and the [Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/32444) for your game version. No VR libraries are needed.
- **Skyrim VR 1.4.15** uses SKSEVR 2.0.12 and the [VR Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/58101). The same DLL handles both eyes and uses a separate cache. This build has not been tested in a headset. The desktop settings panel, world map rendering, shadows and several effects stay off in VR.

### Upgrading from 0.4.x

Keep your existing cache. With the default `AutoBuild=true`, the first launch refreshes older profiles once, even if the mod list is unchanged. The builder reuses compatible meshes and textures. Allow extra time and disk space for this first launch.

If you disabled automatic builds, temporarily enable `AutoBuild` under `[Cache]` in `SkyrimNanite_Custom.ini` for one launch. You can turn it off again after the refresh. A generated cache installed as a separate mod takes priority. Disable that cache mod to switch to automatic builds, or rebuild it separately with the matching kit.

If the update fails, keep the old files and check `build.log` for a missing world or season. Fix the input before retrying. Skyrim can show its own distant scenery while the old cache is out of date.

### Changes in game

- Restored foliage on trees that could appear as bare trunks or disappear, including green aspens in Beyond Skyrim: Bruma.
- Preserved more of the Imperial City skyline where generated scenery meets the original distant landscape.
- Improved distant grass color and blade detail.
- Reduced gaps as Skyrim takes over nearby objects and when returning from seasonal variants.
- Added optional geometry compression, GPU memory controls and a distance cutoff for tree sway. These options start disabled.

Some rocks and small trees near the Bruma shoreline can still change as the view loads. Some modded standing stones can briefly flash on approach. In a river scene tested with ENB, the water seam remained visible with Skyrim Nanite disabled. Its cause is still unknown.

## 0.4.5

- Live distant Object Brightness and Saturation sliders (`ObjectBrightness`, `ObjectSaturation`, default `1.0`).
- City exterior visibility and generated-only LOD cell filtering (`DynDOLOD.esm`/`.esp` and `Occlusion.esp`), plus opt-in `TightCityExteriorFootprint=false`.
- Distant tree shading fixes for slender conical pine spires, two-sided `TREE_ANIM` normals, and CS SSGI ambient replacement.
- Detached buffered-cell FullLOD handoff fix requiring live exterior scene-graph attachment.
- Tabbed `Shift+Home` panel (`Picture`, `Build & Cache`, `Experimental`) and async two-step safe Cache Storage manager.
- Calibrated distant foliage cutout atlases (GitHub #12) and empty-footprint native object LOD preservation (GitHub #11).
- Opt-in `2048x2048` directional `NaniteVsmPageCache` limit, two-slot scratch cache, and time-based shadow debounce.

## 0.4.3

- Serialized startup cache checks with phase logging (#1206415) and drive compatibility for filesystems without file IDs or change times (#182997219).
- Opt-in `MultiViewCull=false` single-pass non-ENB shadow culling, shadow readback cache, off-thread shadow shader compilation, and ENB preset cache.
- 8 GB VRAM cliff sharpness under `ActiveCellWhitelist=true` and opt-in `ActiveCellWhitelistAllowTwoSided=false`.
- CS 2.x stale `AmbientCompositeCS.hlsl` ambient fix, NGIO-NG overlap check (PR #8), `ExcludeTrees` shared-NIF fix (PR #9), and cooker diagnostics.

## 0.4.2

- Opt-in experimental `NaniteShadowLod`, `NaniteVsmPageCache`, `NaniteShadowSwRaster`, and `ActiveCellWhitelist` (`MinRing=1`, `Scope=1`), all default OFF.

## 0.4.1

- GroundNoise calibration for LoreRim and Nolvus, in-game Seasons of Skyrim controls, winter grass rules, and `ExcludeTrees=true` billboard compatibility.

## 0.4.0

- Billboard snow limit removed on distant tree meshes, Seasons of Skyrim calendar support, heavy ENB fog & CS 2.x ACEScg fixes, Dragonsreach / city building handoff, and TruePBR emissive fix.

## 0.3.5 and earlier

- `0.3.5`: 3D World Map LOD (`WorldMap=auto`) and experimental Steam `1.6.640` / `1.7.104` and GOG `1.6.659` / `1.6.1179` runtime support.
- `0.3.4`: CS distant mountain-tip & Terrain Blending fog fixes, CS 1.0–1.4.x support, tinted snow fix, and zlib record diagnostics.
- `0.3.3`: Background modded worldspace cooking (`AutoCookInGame=true`), `Worlds=all`, NGIO grass fixes, and hardened PE metadata.
- `0.3.2`: Live Tree & Grass Brightness/Saturation sliders, CS complex-grass fixes, and consolidated 2-EXE footprint.
- `0.3.1`: `RGBA8` + `GenerateMips` glow atlas fix, 3D Distant Tree Sway, CS Snow Cover, and Win32 `VERSIONINFO` metadata.
- `0.3.0`: Initial opt-in Virtual Terrain, Software Rasterizer, Active-Cell Static Nanite, `ExcludeTrees`, and smooth `NativeGrassLimit=auto`.
