# Skyrim VR

Support for Skyrim VR 1.4.15 is **experimental** and off by default. A build with
`SNAN_VR` accepts it next to the versions in [Game versions](RUNTIME_SUPPORT.md).

```powershell
cmake --preset vr -DSNAN_VR=ON -DSNAN_HARDWARE_TESTS=OFF
cmake --build --preset vr-release -- /m:4
python -I -B scripts/check_plugin_query.py out/build/vr/stage/Release/SKSE/Plugins/SkyrimNanite.dll --vr
python -B scripts/package_mod.py --build-dir out/build/vr
```

The packager reads `SNAN_VR` from the build cache and writes the
`-VR-Experimental.zip` optional file. Its INI disables experimental rendering options, including
compact streaming, extra detail, static lights, surface masks and double triangle
capacity. The default preset explicitly selects the flat build in `out/build/default`.

Players need SKSEVR 2.0.12 and
[VR Address Library](https://www.nexusmods.com/skyrimspecialedition/mods/58101).

Distant objects, trees, grass and effects are drawn once for each eye. These stay
off whatever the INI says, see `Config::RestrictToStereoSurfaces`:

- The settings window, photo mode, debug views, split sweep, frame and scene
  capture, image-stage tracing and ribbon probes are disabled.
- `WorldMap`, `EnableWaterReflections`, `RepairWaterHorizon`, `SceneDepthHiZ`,
  `PreserveNativeDepthTies`, `MatchImageFog`, `ENBLighting` and `ENBShading` stay off.
- `SoftwareRaster`, `SoftwareRasterMasked`, `ForceSM5Raster`, `UnifiedVisBuffer`,
  `StreamedMaterials` and `GpuBvhCull` stay off for both eyes.
- `VirtualTerrain`, `LandSurface`, `ActiveCellStaticNanite`, `ActiveCellWhitelist`,
  `ActiveCellWhitelistCensus`, `ActiveCellWhitelistAllowTwoSided` and
  `ActiveCellWhitelistAllowEnvMap` stay off.
- Shadow restrictions cover `GroundShadows`, `TerrainShadows`, `DistantSunShadows`,
  `ShadowOverlap`, `ShadowRangeHandoff`, `EnableShadowCascadeBatching`,
  `EnablePointSpotShadowBatching`, `ShadowBatchIncludeAlphaTest`, `NaniteShadowLod`,
  `NaniteShadowSwRaster`, `NaniteVsmPageCache` and `MultiViewCull`.
- `ReuseDistantGrass`, `PredictiveStreaming`, `PrewarmBeforeSuppression` and
  `SmoothCellHandoff` stay off. `FreezeHandoffOnLoad` is disabled. `DistantRenderScale` is fixed at 1.

Edit `SkyrimNanite.ini` or `SkyrimNanite_Custom.ini` instead. A saved change applies
within a second or two. A newly visited world is built at the next start.

The log is `Documents\My Games\Skyrim VR\SKSE\SkyrimNanite.log`. Skyrim VR sorts the
official masters by file date, so the plugin writes the order it saw to
`SkyrimNanite-LoadedOrder.txt` in the same folder for the next build.

The log says "tested in game" for this version. That stands for the port of 0.2.7,
which was played in a headset. Versions 0.3.5, 0.4.1, 0.4.2 and 0.4.3 have only been tested headless here. 0.4.5 has
not run in the game yet.
