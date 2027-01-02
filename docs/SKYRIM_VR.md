# Skyrim VR

Support for Skyrim VR 1.4.15 is **experimental** and **has not yet been validated on a VR
headset**. Starting with `0.5.0` (`SNAN_VR=ON`), one `SkyrimNanite-0.5.0.zip` archive and one
`SkyrimNanite.dll` cover both desktop SE/AE ([Game versions](RUNTIME_SUPPORT.md)) and
Skyrim VR 1.4.15.

```powershell
cmake --preset vr -DSNAN_VR=ON -DSNAN_HARDWARE_TESTS=OFF
cmake --build --preset vr-release -- /m:3
python -I -B scripts/check_plugin_query.py out/build/vr/stage/Release/SKSE/Plugins/SkyrimNanite.dll --vr
python -B scripts/package_mod.py --build-dir out/build/vr
```

The packager reads `SNAN_VR` from the build cache and produces one all-runtime archive
containing the single `SkyrimNanite.dll`, builder/cooker tools, all shaders, this document,
and the single shared desktop-default `SkyrimNanite.ini` (no optional overlay, second DLL,
or FOMOD). The `default` preset (`SNAN_VR=OFF`) remains available as the flat-only control
build in `out/build/default`.

Players on Skyrim VR need SKSEVR 2.0.12 and
[VR Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/58101).
The universal DLL imports no VR-only runtime DLLs, so desktop SE/AE installations require
no VR libraries.

Distant objects, trees, grass and effects are drawn once for each eye. Because desktop and
VR share one `SkyrimNanite.ini`, stereo safety is enforced at runtime after every config
load and hot reload via `Config::RestrictToStereoSurfaces()` (keeping desktop defaults
untouched). On Skyrim VR these stay off whatever the INI, `auto` resolution, or
`SkyrimNanite_Custom.ini` says:

- The settings window, photo mode, debug views, split sweep, frame and scene
  capture, image-stage tracing and ribbon probes are disabled.
- `WorldMap`, `EnableWaterReflections`, `RepairWaterHorizon`, `SceneDepthHiZ`,
  `PreserveNativeDepthTies`, `MatchImageFog`, `ENBLighting` and `ENBShading` stay off.
- `DoubleTriangleCapacity`, `CompactWorkBuffers`, `CompactStreamingPool`,
  `NaniteBitstreamCompression`, `SnanV2Format`, `CompressedVramPool`,
  `NativeDetail`, `WideDetail`, `StaticLights`,
  `SurfaceMasks`, `TightCityExteriorFootprint` and `TreeSwayDisableDistance` stay off / 0.
- `SoftwareRaster`, `SoftwareRasterMasked`, `ForceSM5Raster`, `UnifiedVisBuffer`,
  `StreamedMaterials` and `GpuBvhCull` stay off for both eyes.
- `VirtualTerrain`, `LandSurface`, `ActiveCellStaticNanite`, `ActiveCellWhitelist`,
  `ActiveCellWhitelistCensus`, `ActiveCellWhitelistAllowTwoSided`,
  `ActiveCellWhitelistAllowEnvMap`, `ActiveCellEarlySuppress` and
  `ActiveCellNearShadows` stay off.
- Shadow restrictions cover `GroundShadows`, `TerrainShadows`, `DistantSunShadows`,
  `ShadowOverlap`, `ShadowRangeHandoff`, `EnableShadowCascadeBatching`,
  `EnablePointSpotShadowBatching`, `ShadowBatchIncludeAlphaTest`, `NaniteShadowLod`,
  `NaniteShadowSwRaster`, `NaniteVsmPageCache` and `MultiViewCull`.
- `ReuseDistantGrass`, `PredictiveStreaming`, `PrewarmBeforeSuppression` and
  `SmoothCellHandoff` stay off. `FreezeHandoffOnLoad` is disabled. `DistantRenderScale` is fixed at 1.

Edit `SkyrimNanite.ini` or `SkyrimNanite_Custom.ini` instead. A saved change applies
within a second or two and re-applies stereo restrictions automatically. A newly visited
world is built at the next start.

The log is `Documents\My Games\Skyrim VR\SKSE\SkyrimNanite.log`. Skyrim VR sorts the
official masters by file date, so the plugin writes the order it saw to
`SkyrimNanite-LoadedOrder.txt` in the same folder for the next build. Skyrim VR keeps its
own profile cache identity and cache key so a VR installation never reuses or collides
with a desktop SE/AE cache, even when an MO2 profile name matches.

Status: an earlier `0.2.7` VR port was played in a headset; Skyrim VR 1.4.15 in this unified
`0.5.0` single-DLL build remains experimental (`experimental VR port, headset validation pending`
in `RuntimeProfiles.h`, preserving the existing VR hook selection and validation semantics).
Offline `SKSEPlugin_Query` / pair admission and PE-import checks pass separately from VR headset
validation, which remains pending.
