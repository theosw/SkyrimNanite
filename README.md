# SkyrimNanite 0.5.1 - GPU-Driven Clustered Geometry & Runtime Distant World for Skyrim SE/AE & VR (Experimental)

UE5 Nanite-inspired virtualized meshlet DAGs, continuous screen-space error LOD, 2-phase Hi-Z occlusion culling, and GPU-compacted `DrawInstancedIndirect` rendering built natively on **Direct3D 11 / Shader Model 5.0** for Skyrim SE/AE (and experimental Skyrim VR 1.4.15 in the same DLL).

**Tested in game** on Steam 1.5.97 and 1.6.1170. This build also offers **experimental support**
for Steam 1.6.640, 1.6.1130 and 1.7.104, GOG 1.6.659 and 1.6.1179, and **Skyrim VR 1.4.15** (included in the
same `SkyrimNanite.dll`; stereo safety is enforced at runtime and **VR headset validation is still
pending**). Some players report success on 1.7.x; only 1.7.104 is enabled in that series. Use
SKSE64/SKSEVR for your store and game version and the matching Address Library (desktop SE/AE
needs no VR libraries). See [game versions and verification](docs/RUNTIME_SUPPORT.md) and
[Skyrim VR notes](docs/SKYRIM_VR.md).

## One-click mod

### Upgrading an existing profile

Keep your existing `0.5.0` cache and install the matching plugin, builder, and cooker together. No `.snan`, `.swld`, or `.sgrs` format change is introduced. Profiles containing Base Object Swapper `_SWAP.ini` files refresh once automatically under `AutoBuild=true`. To pick up the improved sparse pine needle fullness (atlas recipe `7`) and stacked Complex Grass boundary fixes incrementally, click **Rebuild at the next launch** once in `Shift+Home -> Build & Cache`. See [upgrading and retrying a build](docs/ONE_CLICK.md#upgrading-an-existing-profile).

### What's new in 0.5.1

See [CHANGELOG.md](CHANGELOG.md) for the full release summary. Existing `0.5.0` caches stay compatible (profiles with BOS swap files refresh once automatically; click **Rebuild at the next launch** once to pick up the updated pine needle fullness and stacked grass atlas slices incrementally). All experimental switches remain off by default.

- **Experimental Steam `1.6.1130` runtime support:** Offline-verified against the original `1.6.1130.0` depot executable (48/48 Address Library IDs, 42/42 executable checks); live in-game validation is pending.
- **In-game `Shift+Home -> Keys` rebinding & live `Use Skyrim's distant trees` toggle:** Rebind menu and renderer toggle shortcuts directly in the panel (with conflict guards and fixed `Home`/`End`/`Insert` scan codes) and toggle distant trees live without invalidating or rebuilding the cache.
- **`Shift+Home` D3D11 FL11.1 UAV & ImGui context state-guard fixes (#1207415):** Preserves all 64 Feature Level 11.1 OM UAV slots and restores the host's ImGui context across panel/toast draws even when Nanite rendering is toggled off.
- **Open Shaders shadowed-tree ambient parity:** Reorients ambient/IBL normals for Open Shaders `TREE_ANIM` leaves (plus Open Shaders `2.25` Snow Cover compatibility) so shadowed distant trees match nearby foliage without overexposing sunlit trees.
- **Distant pine needle fullness & stacked Complex Grass boundary fixes:** Extends bounded foliage mip-0 alpha calibration up to `8x` with a 10% overcoverage guard (atlas recipe `7`) and fixes normal-half bleed across stacked Complex Grass crops, base samples, and baked grass cards.
- **BOS `4.0` `[Transforms]` & ESM parser hardening:** Adds BOS `4.0` `Data\BaseObjectSwapper` discovery/filters, reference EditorID resolution, exact-rotation preservation, and bounded ESM read-ahead with detailed `Record exceeds group` diagnostics.

### Changes in 0.5.0

See [CHANGELOG.md](CHANGELOG.md) for the full release summary. All experimental switches remain off by default in `SkyrimNanite.ini` and under `Shift+Home -> Experimental (opt-in)`.

- **One universal DLL for desktop SE/AE and experimental Skyrim VR 1.4.15:** `SkyrimNanite-0.5.0.zip` ships one `SkyrimNanite.dll` and one shared desktop-default `SkyrimNanite.ini` (no separate VR archive or FOMOD, and zero VR-only runtime imports on desktop). On Skyrim VR 1.4.15 (requires SKSEVR `2.0.12` + VR Address Library), `Config::RestrictToStereoSurfaces()` enforces stereo safety after every config load and hot reload, and VR maintains a separate profile cache identity from desktop MO2 profiles. **Skyrim VR 1.4.15 remains experimental and has not yet been validated on a VR headset.**
- **Legacy skin-partition tree geometry recovery and one-time managed cache refresh:** Recovers tree and plant faces stored only in Skyrim `BSDismemberSkinInstance` / `NiSkinPartition` blocks (restoring legacy trees such as Beyond Skyrim: Bruma aspens that earlier builds skipped or cooked as bare trunks), and automatically refreshes older managed caches once (`v10`) while reusing unchanged rigid meshes and compatible texture slices.
- **Mixed-border native object LOD preservation:** Keeps native object LOD visible beyond cooked edges in mixed border tiles (such as Beyond Skyrim: Bruma's Imperial City border).
- **Distant grass color and blade retention (PR #18):** Preserves distant grass blade detail and color on fresh and refreshed caches, with stacked-sheet 64 px fine grass UV taps inset cleanly to `0.008..0.492` to avoid cross-sheet bilinear bleed.
- **Active-cell handoff, seasonal base-swap, and pre-water depth hardening:** Keeps cooked interactive and seasonal-swap placements covered in partial cells until native 3D attaches without static probe delays or dissolves, handles Seasons-to-base world returns without restarting resolved waits, and protects pre-water depth at rounded D24 cell edges.
- **Optional `.snan` v2 compressed container, 2-tier compressed VRAM pool, and experimental switches (all default OFF):** Adds opt-in `SnanV2Format=false` (separate `meshes_v2/` path leaving v1 caches intact), `CompressedVramPool=false` (`DecodedCacheMB=32`, `0 B` extra VRAM when off; restart required), `NaniteBitstreamCompression=false`, `GpuBvhMinClusters=64`, `TreeSwayDisableDistance=0`, `ActiveCellEarlySuppress=false`, and `ActiveCellNearShadows=false`.
- **Known visual caveats:** Skyrim VR 1.4.15 is experimental and unverified on a headset; at the immediate baked-only border of Bruma's Imperial City tile (`bsheartland.4.20.32.bto`), some border rocks/foliage can still differ from native LOD; some close-range FullLOD structures (such as modded standing stones) can briefly flash before fading in on approach; and sharp diagonal seams on distant river water under ENB/water mods are native Skyrim/ENB water-cell transitions (reproducible with `Ctrl+Shift+F9` off) untouched by Skyrim Nanite's fog repair.

### Changes in 0.4.5

All experimental switches remain off by default in `SkyrimNanite.ini` and under `Shift+Home -> Experimental (opt-in)`.

- **Live distant Object Brightness and Saturation sliders (`ObjectBrightness`, `ObjectSaturation`, default `1.0`, Nexus #183008628):** Adjust distant non-foliage object brightness (`0.25x` to `2.00x`) and saturation (`0.00x` to `2.00x`) live in `Shift+Home` alongside the Tree and Grass sliders, with neutral `1.00x` identity and `Undo my changes` support. Applies only to distant rocks, cliffs, mountains, ruins, and buildings across ENB and Community Shaders while leaving terrain, trees, grass, active-cell/near objects, and emissive windows untouched.
- **City exterior visibility and generated-only LOD cell filtering (Nexus #183008055, #182991051):** Walled-city parent-LOD masking now excludes DynDOLOD (`DynDOLOD.esm`/`.esp`) and `Occlusion.esp` generated-only LOD cells that contain no authored city content, keeps the full 3x3 wall margin around walkable navmeshed city cells while excluding outer non-navmesh dock/fringe cells 1x1 (unmasking adjacent Hjaalmarch swamp around Solitude without duplicating docks, while keeping Markarth and navmesh-less modded worldspaces on conservative 3x3 margins), logs `[ParentLOD]` footprint counts and mask bounds in `SkyrimNanite.log`, and adds an opt-in `TightCityExteriorFootprint=false` switch (in `SkyrimNanite.ini` and under `Shift+Home -> Experimental`) that skips empty runtime placeholder cells outside the city's authored footprint while still keeping cells with authored content, land, or navmesh (never changes Markarth).
- **Distant tree shading fixes (Nexus #182985363, #182983404):** Fixes overly dark upper spires on narrow conical pines by bounding `CanopyLighting` occlusion cleanly at slender tops, keeps two-sided `TREE_ANIM` leaf G-buffer normals facing the camera in Community Shaders, and restores crown shading into albedo when CS SSGI replaces deferred ambient (`ssgiSettings.ReplaceAmbient` or legacy CS 1.0-1.3.6 `AmbientCompositeCS.hlsl`).
- **Detached buffered-cell FullLOD handoff fix:** Live-reference suppression now requires native 3D to be attached to Skyrim's live exterior scene graph (`WorldRootNode` / `shadowSceneNode[0]`), preventing detached cells sitting in Skyrim's Exterior Cell Buffer from hiding distant FullLOD structures (such as upper tower shafts from Imperial Castles of Skyrim) while preserving normal close-range handoffs and swaying FullLOD trees.
- **Tabbed `Shift+Home` panel and safe Cache Storage manager (`Shift+Home -> Build & Cache -> Cache storage`):** Organizes the in-game menu into `Picture`, `Build & Cache`, and `Experimental` tabs with a top-anchored layout and pinned `Undo my changes` / `Close` footer so Build and Cache controls stay immediately discoverable at normal and scaled resolutions. Cache storage scans and cleans off the render thread only when opened, showing your active cache folder, active build, total used space, drive free space, previous stale `build-*` folders (with an "up to" reclaimable total because shared files may be hard-linked), pending `.tmp` folders, and an estimated space range for a rebuild. Includes a two-step **Preview old build cleanup...** and explicit **Confirm delete old builds** action that removes only verified generated timestamp `build-*` directories inside the active profile's cache folder while protecting the active build, pending `.tmp` folders, user copies and unrecognized files/folders, shared-profile builds, active cooks, and symlinks or reparse points.
- **Calibrated distant foliage cutout atlases (GitHub #12):** Calibrates distant cutout atlas mip 0 against full-resolution source mip 0 using each NIF's alpha threshold and preserves authored weighted leaf mip chains within tight coverage bounds, reducing distant foliage bloat and thinning on fresh or rebuilt caches.
- **Empty-footprint native object LOD preservation (GitHub #11):** In modded worldspaces (such as Beyond Skyrim: Bruma) where Skyrim Nanite cooked no distant objects inside a native `.bto` LOD tile footprint, Skyrim Nanite now keeps that tile's native object LOD visible instead of hiding distant border skylines.
- **2048x2048 VSM-Lite page cache and shadow debounce updates (opt-in, `NaniteVsmPageCache=false`):** Raises the experimental directional `NaniteVsmPageCache` limit from `1024 px` to `2048 px` per cascade (allowing `iShadowMapResolution=4096` setups to test VSM-Lite with `EnableShadowCascadeBatching=true`), adds a two-slot VSM scratch cache with clean fallback on allocation failure, moves active-cell shadow registry debouncing to a time-based window, and batches shadow staging readbacks with a retry cap. `NaniteShadowSwRaster` stays capped at `1024 px` per cascade and off by default.

### Changes in 0.4.3

- Startup cache checks now run one at a time and log each phase, to address launches that stall at 'Checking the installed build' (#1206415).
- Builds now work on drives that do not report file IDs or change times (#182997219).
- **Multi-view single-pass shadow culling (opt-in, `MultiViewCull=false`):** With `EnableShadowCascadeBatching=true`, non-ENB directional sun cascades on matching atlas quadrants or Texture2DArray targets can now be culled in a single GPU compute pass instead of four separate passes (ENB stays on per-cascade DAG). In GTX 1070 Ti GPU replays across four cascades, `MultiViewCull=true` cut shadow cull time by 16.9% to 19.6% and total 4-cascade GPU time by 9.5% to 12.1% (replay-only so far; not yet live-benchmarked). Enabling `NaniteShadowSwRaster=true` makes `MultiViewCull` fall back to sequential culling.
- With shadow batching enabled, the active-cell shadow registry uses a debounce designed to merge bursts of cell-load rebuilds (7 to 1 in a simulated test, not yet benchmarked live). Both `EnableShadowCascadeBatching` and `EnablePointSpotShadowBatching` default to `false`.
- With shadow batching enabled, a 128 MiB cache stores static geometry readbacks.
- With shadow batching enabled, shadow shaders compile off the render thread when you toggle settings in game.
- For ENB users, the preset cache lets you toggle settings in the `Shift+Home` panel without re-parsing 128 weather INIs on the UI thread.
- `HandoffSuppression` now uses lock-free render-thread lookups. Worker threads still take a shared lock. Auxiliary shadow probes no longer trigger `CaptureCascade` warnings.
- **8 GB VRAM cliff sharpness and opt-in two-sided mountain whitelist:** On cards with 8 GB of VRAM or less (`HalfSizeTextures=0` without `StreamedMaterials=true`), enabling `ActiveCellWhitelist=true` now keeps rock, cliff, mountain and glacier texture slices at full baked resolution (256 px on automatic Balanced 8 GB builds, 512 px on High). Other opaque slices stay half-size. Extra VRAM use was about 17 to 22 MiB on two tested caches (capped at 256 extra slices per atlas). On cards with 8 GB of VRAM or less, toggling the whitelist in game briefly reloads the exterior. Vanilla LOD appears during the reload. Also adds opt-in `ActiveCellWhitelistAllowTwoSided=false` to include opaque rigid double-sided mountain and cliff slabs when testing the whitelist.
- **Community Shaders 2.x stale SSGI ambient fix (Nexus #1205930 / GitHub #10):** A leftover `Shaders/AmbientCompositeCS.hlsl` from an older CS 1.0-1.3 install no longer disables distant ambient lighting on CS 1.4+, CS 2.x, or Open Shaders (preventing dark backlit rocks, mountains, and trees).
- **NGIO-NG overlap check, `ExcludeTrees` shared-NIF fix, and cooker diagnostics:** Now detects `NGIO-NG.dll` and `[GrassConfig]` in `GrassControl.ini` for extended-grass overlap warnings (PR #8, thanks `pondturtle`), filters `ExcludeTrees=true` by placement type rather than mesh type so statics sharing a tree NIF are kept (PR #9, thanks `pondturtle`), and adds stage and exception-type diagnostics in `snan_cook_world.exe` for Linux/Proton build failures (Issue #7).

### Changes in 0.4.2

Open `Shift+Home` and expand `Experimental (opt-in)` to try the new performance options. All start off. The matching settings are listed in `SkyrimNanite.ini`.

- Nanite Shadow LOD (`NaniteShadowLod=true`) selects detail by projected size. At the default `NaniteShadowErrorTexels=1.0`, shadow passes ran about 1.8x to 3x faster in GPU replays than the mod's previous passes without LOD. Reaching 3.5x required `NaniteShadowErrorTexels=2.0`. With Community Shaders, also enable `DistantSunShadows` or directional shadow batching for shadow LOD to take effect.
- Both the VSM-Lite cache and software rasterizer require directional shadow batching (`EnableShadowCascadeBatching=true`) and 1024 px or less per cascade. Setting `iShadowMapResolution=4096` automatically disables both.
- With the camera stationary in GPU replays, the VSM-Lite page cache (`NaniteVsmPageCache=true`) ran shadow passes 6.6x to 7.6x faster than Shadow LOD alone and 15x to 16x faster than the mod's previous flat shadow batcher. The cache has yet to be benchmarked in live gameplay.
- Experimental GPU software rasterization for tiny shadow triangles (`NaniteShadowSwRaster=true`) improved only the farthest cascade (C3) in GPU replays. C3 took 6.5% to 10.3% less time, but all four cascades combined took 1.4% to 5.4% more time.
- The active-cell static whitelist (`ActiveCellWhitelist=true`) replaces eligible rocks, cliffs and buildings with objects rendered using Nanite's distant materials. The default `ActiveCellWhitelistMinRing=1` skips your current cell to avoid nearby seams and physics issues. With ENB, replaced walls may overwrite smoke, fog or decals in front of them.
- The whitelist cut about 210 to 840 native draw calls per frame at the default `ActiveCellWhitelistScope=1` and up to 880 at scope 2 in Whiterun and Riverwood tests. FPS varies by scene and lighting mod. In settled Community Shaders scenes, FPS was mostly flat, though one Markarth run was about 10% slower before a later fix. On cards with 8 GB of VRAM or less, opaque distant atlases automatically run at half size, so `ActiveCellWhitelist=true` could soften close-up rock and cliff detail unless you also enabled `StreamedMaterials=true` (improved in 0.4.3).
- On cards with 8 GB of VRAM or less, the opaque atlas bank now automatically stays BC1 when unused alpha textures fit in the first bank. On those cards, the mip floor fix applies only if you opt in with `StreamedMaterials=true`. With automatic sizing, streamed materials use the smaller atlas bank as their mip floor.

### Changes in 0.4.1

- Adjusted GroundNoise for LoreRim and Nolvus. With an existing 0.4.0 LoreRim cache, turn off `Even distant ground` or choose `Rebuild at the next launch` once to use the new calibration. Non-seasonal caches stay compatible.
- With Seasons of Skyrim, open `Shift+Home` to see the active season, cached folders and pending calendar changes. Choose a season, return to `Auto (SoS)` or use `Apply calendar now` outdoors. If the builder is waiting for the winter snow list, reach the main menu and restart once.
- Winter grass uses matching cache files first. Where they are missing, seasonal ground rules can remove or replace fallback grass.
- Community Shaders now shades the tops and interiors of distant tree crowns differently. On cards with 8 GB of VRAM or less, automatic texture sizing keeps leaves at their baked resolution. `Ctrl+Shift+F3` requests one full mip level of extra needle detail.
- Set `ExcludeTrees=true` to use vanilla, xLODGen or TreeLODGen tree billboards. Since 0.5.1 this takes priority over `SuppressVanillaTreeLOD=true`.

### Changes in 0.4.0

Version 0.4.0 removes the billboard snow limit from distant tree meshes.
AutoCook follows the Seasons of Skyrim calendar in Tamriel and adds spring or
summer when their swap rules apply. Seasonal caches refresh once for the new
diagnostics. Check Shift+Home for missing terrain, grass or winter swaps.

Distant silhouettes no longer look dark or flat in heavy ENB fog, including with per-weather presets. Skyrim Nanite now detects `enableACEScg` in Community Shaders 2.x preset packs, fixing overly bright or neon green distant trees on ACEScg presets such as Azure Soul.

This release keeps the existing renderer settings by default. Unified visibility,
masked software rasterization, GPU BVH culling, compact geometry streaming and
material streaming are opt-in. The experimental foliage LOD builder stays disabled
in the world cooker. It has no in-game switch.

This release fixes overlapping distant city buildings, including the top of
Dragonsreach. The plugin reads the Tamriel cache's `city-buildings.txt` to hide
the detailed pieces while Skyrim draws their large reference. Existing caches
with this report need no rebuild. If the report is missing or damaged, the cache
still loads. Rebuild Tamriel with city buildings enabled to restore the mappings.

TruePBR surfaces without a glow texture no longer use leftover emissive tints.
Existing caches with diffuse paths under `textures\pbr\` are corrected at upload,
including Tomato's Whiterun lattice. Old caches do not store the NIF's TruePBR
shader bit. If a mesh uses only that bit and a conventional texture path, it needs
a fresh geometry cook to pick up the fix. The TruePBR correction preserves the geometry cache format and reuse key.

Version 0.3.5 adds **3D World Map LOD** (`WorldMap=auto`, toggleable in `Shift+Home` and
`SkyrimNanite.ini`, renders 3D landmarks, buildings, and trees on the 3D World Map using
the loaded exterior cache, automatically skips Flat/Paper World Maps such as FWMF, never
affects the Local Map, and keeps the game's map indoors) and **experimental runtime &
store-aware builder support** for Steam `1.6.640`, Steam `1.7.104`, GOG `1.6.659`, and
GOG `1.6.1179` alongside standard Steam `1.5.97` and `1.6.1170` (with exact SKSE +
executable profile matching, fail-closed hook target checks, and automatic GOG profile
path plumbing; see [docs/RUNTIME_SUPPORT.md](docs/RUNTIME_SUPPORT.md)). Existing
`0.2.1-0.3.4` caches are reused when mods and build settings stay unchanged.

Version 0.3.4 fixes **distant mountain tips and far-horizon silhouettes losing fog and
mist** under Community Shaders, including with **Terrain Blending** enabled (merging
Nanite depth into both CS's `R32_FLOAT` and `R16_UNORM` blended depth copies on
standard-Z, plus `kSkyDepthMargin = 65/16777216` clearing CS `1e-6` fog/composite,
Skyrim's `worldMaxDepth`, `3e-6` sun rays, and `ExtendedHorizon`), adds **Community
Shaders 1.0.0-1.4.x compatibility** (header-probed legacy `Color`/`SharedData`/
`ShadowSampling` fallbacks, unguarded `TerrainShadows`/`CloudShadows` includes, and
legacy `SSGI` ambient handling), fixes **overly bright distant snow** with parallax and
tinted snow mods (such as Vanaheimr Landscapes, reading `projecteddiffuse.dds` RGB
with `ReadDiffuseTail` and applying single-pass `SnowLODMaterialHD` tint), and fixes
false `"Invalid compressed record"` build failures on valid padded zlib records while
logging the exact `<4CC> <FormID>` when decompression fails. Existing `0.2.1-0.3.3`
caches are reused when mods and build settings stay unchanged.

Version 0.3.3 adds **modded worldspace background building** (`AutoCookInGame=true`,
CPU-only atlas with zero VRAM impact, live hot-load without restarting Skyrim, 6 GB free
RAM safety guard), **`Worlds=all`** and an in-game unbuilt worldspaces list in
`Shift+Home` (`Build now` / `Next launch`), fixes **planar CGID distant grass rotation**
(PR #3, thanks `@pondturtle`; existing caches keep prior grass rotation until rebuilt)
and **order-independent first-load grass handoff** (PR #2, thanks `@pondturtle`), adds an
**NGIO extended-grass overlap warning** in `Shift+Home` and `SkyrimNanite.log` (Issue
#4), fixes the builder's **Change folder** dialog closing early on fast builds, and
hardens Release PE headers and Win10/11 manifests (`/RELEASE`, `/guard:cf`,
`/CETCOMPAT:NO` for MO2 USVFS compatibility) to reduce antivirus false positives.
Existing `0.2.1-0.3.2` caches are reused when mods and build settings stay unchanged.

Version 0.3.2 adds live in-game **Tree & Grass Brightness / Saturation** sliders
(`TreeBrightness`, `TreeSaturation`, `GrassBrightness`, `GrassSaturation` in
`Shift+Home` / `Ctrl+Shift+N` and `SkyrimNanite.ini`, true `1.0` slider identity by
default, zero cache rebuild under ENB and Community Shaders), fixes Community Shaders
`2.2.0` + Freak's Floral Fields / complex-grass wrong textures & glowing distant grass
(exact mip-0 stacked complex-grass UV detection, per-mesh uncropped-complex flagging,
back-lit CS grass lighting, and native CS Snow Cover `0.5 * n.z + 0.5` grass angle
matching), fixes `Skyrim.ccc` `.esp` load-order positioning and whitespace trimming,
refreshes `GroundNoise` immediately on `Ctrl+Shift+F9` toggle, and folds
`snan_add_season.exe` and `snan_grass_lod.exe` into `snan_cook_world.exe`
(`--add-season`, `--grass-lod`) so the mod ships only two executables
(`SkyrimNaniteBuilder.exe`, `snan_cook_world.exe`) plus `SkyrimNanite.dll`. Existing
`0.2.1-0.3.1` caches are reused when mods and build settings stay unchanged; users
upgrading from a pre-0.3.2 complex-grass cache can click **Rebuild at the next launch**
to re-bake grass slices in a few seconds.

Version 0.3.1 replaced `UploadGlowAtlas`'s `0.2.6-0.3.0` compute BC1 encoder and
cross-format `R32G32_UINT -> BC1` subresource copies (the primary suspect behind `0.2.6+`
exterior-load freezes / `DXGI_ERROR_DEVICE_HUNG`) with the proven `0.2.5`-style `RGBA8`
+ `GenerateMips` path using adaptive `512x512` / `256x256` sizing (`17.0 MiB` on LoreRim
for 50 glow maps), fixed pure-vanilla Skyrim SE (`bUse64bitsHDRRenderTarget=0`,
`R11G11B10_FLOAT` `kMAIN`) double blue fog, added **3D Distant Tree Sway** (`TreeSway=true`,
live weather wind with sway-padded culling bounds) and **Community Shaders Snow Cover**
integration (`CSSnowCover=true`), fixed dark backlit distant pine trees under CS
`NativeLighting=true`, updated opt-in **Virtual Terrain** (`VirtualTerrain=false` default),
and embedded Win32 `VERSIONINFO` metadata in all shipped binaries.

Version 0.3.0 added three opt-in experimental renderer features, clustered
**Virtual Terrain** (`VirtualTerrain=false`), the updated adaptive/coverage
**Software Rasterizer** (`SoftwareRaster=false`), and **Active-Cell CS Static
Nanite** (`ActiveCellStaticNanite=false`, AE + Community Shaders), along with
`ExcludeTrees=true`, smooth `NativeGrassLimit=auto` grass cross-fade, `Ctrl+Shift+F9`
Quick-Load prevention, PGPatcher landscape paths, and unique-transform DynDOLOD handoff.
See the [INI examples](package/SKSE/Plugins/SkyrimNanite.ini).

Install one zip with Mod Organizer 2 or Vortex and start the game. The
first launch builds the distance from the installed mods in a small window.
If Seasons of Skyrim creates its winter snow list during that launch,
SkyrimNanite updates the build on the next start. **Shift+Home** or
**Ctrl+Shift+N** opens the settings.
See the [one-click guide](docs/ONE_CLICK.md). The builder kit described
below remains for controlled tests and command-line builds.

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

**Built once, streamed while you play.** Skyrim Nanite does not make LOD every frame. The first launch builds a cache on disk from your mods: every model split into small clusters at several levels of detail, plus texture atlases. It is built again only when your mods or build settings change. While you play, the plugin streams parts of that cache to the graphics card, and each frame the GPU only chooses which of the already built levels to draw for each cluster, by its size on screen.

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

## Private preview 9 - continuity test 2f

**Test 2f** keeps the player's cell native in the 1x1 photo comparison.
It checks placement coverage before hiding an object and records the
engine and comparison centers separately. The private kit also includes
a Windows [thread sampler](docs/GRID_CONTINUITY.md#first-visit-waits).
It runs outside the game. Normal play still uses Skyrim's 5x5 grid.

**2e walk test** adds five optional changes for studying the active-grid boundary.
A separate caster mask extends distant shadows one cell inward. Exterior
lights can illuminate nearby distant surfaces, and opaque highlights can
use the normal sheet's specular mask. Two draw windows reuse a smaller
index buffer. Direct player samples make walking comparisons possible
even with the renderer disabled. All five settings start off. See the
[walk procedure](docs/GRID_CONTINUITY.md#test-2e) for controls and limitations.

The [Whiterun tests](docs/GRID_CONTINUITY.md#whiterun-results) reproduced
first-visit stalls with rendering enabled and disabled. Call stacks traced
them to a lock inversion between TerrainHelper and HardwareTextureStreaming.
They also occur [without SkyrimNanite](docs/GRID_CONTINUITY.md#whiterun-first-visit-stall-cause). The corrected
comparison preserved the nearby pine and wall. Nighttime roofs still
darkened when forced distant. A separate low-angle terrain shadow
experiment reduced that difference at this site. It remains outside
the default shader. Compact buffers saved about 192 MiB in replay.

The current development kit adds an optional [grid continuity test](docs/GRID_CONTINUITY.md).
It draws textured ground and static shadows outside the active grid, improves
nearby materials and geometry, and blends color at cell crossings.
The optional **Wide detail** checkbox adds a 25-cell-wide object detail area
and predicts geometry requests during camera turns. Skyrim still loads its
usual 5x5 cells. Test 2 ran in LoreRim AE without a reported overflow or
fallback. The camera moved during the crossing, leaving visual continuity
unverified. Test 2b cut terrain work and corrected grass shadow sampling.
During a LoreRim walk, a visible tree boundary and hitches remained.
Test 2c added nearby leaf normals and a slow-frame trace. Visible fades
and pops remained in LoreRim. Test 2d lets individual trees and statics
switch when their native scene nodes attach. The visual impact still
needs a walking comparison. The live RC2 results
below predate these changes and the [Solitude depth fix](docs/PREVIEW_9_RC2.md#development-fix-after-rc2).

The test kit builds profile-specific distant objects, trees and optional grass
for Tamriel and optionally Solstheim. Keep the kit and generated assets private. Read the
[setup and rollback guide](package/START%20HERE.md) before enabling it on
a copied MO2 profile. The builder supports incremental cache builds,
an optional [profile audit](docs/INDEPENDENT_LOD.md) and a high-detail
preset. See the [earlier preview report](docs/PREVIEW_2.md) for the
previous setup and Nolvus results.
The [RC2 test report](docs/PREVIEW_9_RC2.md) covers the earlier renderer,
memory use, hardware tests and remaining gaps. The [RC1 report](docs/PREVIEW_9_RC1.md)
explains the LoreRim CRDW repair and the original two-world test.
The kit requires freshly generated profile data. It checks the source
files and world manifests before upload and verifies enable-parent coverage
for every MO2 build.

**Under ENB**, build with **High detail for ENB** (`--preset high-detail`).
It turns on `ENBShading` and `GroundShadows`: distant surfaces get a sun
shadow and occlusion, distant objects shade the ground until the game's own
shadows arrive, and objects blend over to the game's copies. A default
build turns both on by itself under ENB. The optional `--ground-noise` switch evens out a dark
distant ground texture, and is undone by deleting one file. See
[settings](docs/PUBLIC_BETA_GUIDE.md#settings-to-know-about) and
[pale roads](docs/PUBLIC_BETA_GUIDE.md#pale-roads-and-fields-far-away).

The private [photo mode](docs/PHOTO_MODE.md) compares adaptive detail,
full cached geometry and original DDS textures in the live main view, with
interactive **Nanite Handoff Grid** (`1x1` through arbitrary loaded grids) and
**Native active-grid detail boost** controls plus live `F8` shader hot-reload.

**Rebuild the mod with this kit.** The Windows builder can include Solstheim
in the same mod. The [command line](docs/MO2_CACHE.md#worldspaces) accepts
additional exterior worlds. The runtime switches datasets when the player
travels between supported worlds. This candidate adds distant fires,
waterfalls, emittance, rigid animations and filtering for large references
already drawn by the game. It also expands the city building selection.

At the time of RC2, AE 1.6.1170 had additional terrain-node guards for missing
object LOD blocks. SE 1.5.97 has since gained those guards. If changing
TexGen or DynDOLOD output, [check CRDW](docs/INDEPENDENT_LOD.md#profiles-using-cache-recursive-directory-walk-crdw)
before testing. RC2 completed Tamriel -> Solstheim -> Tamriel on both
LoreRim AE and [Nolvus SE](docs/PREVIEW_9_RC2.md#rc2-live-nolvus-check).
Nolvus kept its generated plugins enabled. Independent SE operation,
water reflections and performance on older GPUs still need testing.

### Preview 9 performance

RC1 took slightly longer per frame than DynDOLOD on average in four
fixed LoreRim views. Two launch pairs per machine gave 14.84 vs 14.57 ms
on the 4080 SUPER and 23.40 vs 22.83 ms on the 1070 Ti. Some 4080 samples
overlapped local build and test activity. On the 1070 Ti, Windhelm
left only 12 MiB of local GPU memory budget in one RC1 run.
See the [results and limitations](docs/PREVIEW_9_RC2.md#rc1-paired-lorerim-runs).
RC2 reduces diffuse texture storage, but its effect on frame times
and peak live memory still needs paired testing.

### Previous testing with Preview 8

These results describe the previous build. The paired runs above
use newer geometry and effects.
- **Zero-dropout LOD suppression & interior returns:** Vanilla `.bto`/`.btt`
  suppression runs exclusively at `SetupAndDrawPass` across normal, depth-prepass
  (`0x00..0x0C`) and water-reflection passes, eliminating terrain LOD dropouts
  and Dragonsreach keep holes while preserving `.btr` terrain. Single-pass
  parallel verification resumes the warm exterior cache across interior visits
  with `0` geometry re-upload (`~0.006 ms` activation) and `fallback=0`.
- **Distant window glow and lighting changes** include runtime 512px linear
  `GlowAtlas` window masks (with noise floor and PostZ depth propagation),
  per-weather ENB exterior lighting & dark-sky IBL tuning, Reverse-Z slope-bias
  smear removal, and 11x11-calibrated tree foliage, bark, glint, and snow
  shading. `PreserveNativeDepthTies` is enabled in `--preset high-detail`.
- **Geometry & handoff fixes:** Applies root NIF transforms, keeps Z-writing
  decals native in handoff, and extends handoff suppression cleanly to
  `skyCell`/persistent refs, controlled statics, activators, and doors.
  Animated distant flames and some small ponds remain outside this preview.

#### LoreRim AE fixed views at `f8a5f4b`

Mean frame time saved by SkyrimNanite versus DynDOLOD in separate launches,
in milliseconds. Negative values mean SkyrimNanite took longer.

| GPU and internal resolution | Launch pairs | Whiterun | Solitude | Windhelm | Markarth |
|---|---:|---:|---:|---:|---:|
| GTX 1070 Ti, 1280x720 | 2 | +1.50 | +0.37 | +2.28 | +0.50 |
| RTX 4080 SUPER, 5120x1440 | 1 | -0.64 | -2.67 | -1.57 | -0.85 |

The 1070 Ti used FSR to 2560x1440 with TRP NR and frame generation off.
Its second Markarth pair was 0.91 ms slower on average and 10.18 ms worse
at p99. Windhelm reached 6,592 MiB of a 6,852 MiB local budget. On the
4080 SUPER the second independent run stopped on a console automation
error. The different resolutions, small sample sizes and lack of a matched
visual assessment limit the conclusions. Neither row predicts RC1 performance.

Both adapters completed traversal routes 501 and 601 with no logged fallback.
The 1070 Ti also resumed the exterior 14 times without a geometry re-upload.
The 4080 SUPER had no observed terrain dropouts on nine interior returns.

The [startup handoff](docs/CAPTURE_RETENTION.md#compare-the-first-visible-image) is optional.
Keep `PrewarmBeforeSuppression=false` outside controlled tests.
Keep your current LOD setup for existing saves. Both shadow batching
options remain experimental and disabled by default.
See the [dependency notices](docs/THIRD_PARTY.md).

For private validation, see [independent timings and traversal](docs/INDEPENDENT_BENCHMARK.md),
[scoring against loaded objects](docs/LOADED_REFERENCE.md),
[scene input controls](docs/IMAGE_STAGE_TRACE.md#separating-scene-inputs-from-the-replacement-draw),
[native depth comparisons](docs/NATIVE_DEPTH_TIES.md) and
[capture limits and retention](docs/CAPTURE_RETENTION.md).

## Standalone Tamriel benchmark (RTX 4080 SUPER, 2560x1440, D3D11 SM5.0)

These measurements describe a specific viewer workload. Live performance
also depends on the active mod list, resolution, weather and other renderers.

| Stage / Metric | Measured Result |
|---|---:|
| Multi-plugin `.esm`/`.esp`/`.esl` world scan (`Skyrim` + `Update` + 3 DLCs) | **772.9 ms** (244,294 placements - 2,837 unique NIFs) |
| Cold full-Tamriel `.nif` -> `.snan` DAG cook (from `Meshes0/1.bsa`) | **4.74 s** *(warm incremental cache: **212 ms**)* |
| GPU-compressed BC3 (DXT5) distant diffuse atlas (`772` slices, `99.5%` materials) | **6.81 s bake - 85.8 MB GPU VRAM** |
| Real Tamriel render (`179,483` placements - `138,733` clusters - `7.1M` unique tris) | **1.072 ms GPU** (1.064-1.083 ms) |
| Indirect draw calls / frame | **8** *(4 draw buckets x 2 Hi-Z phases)* |
| 2-phase Hi-Z cluster culling reduction | **73.0%** *(92.1% on dense ground view; `0.0000%` pop-in on instant 180 degrees turns)* |
| D3D11 Debug Layer warnings / errors | **0** |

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

## Modded worlds and verification

- [Cook and package an MO2 profile](docs/MO2_CACHE.md) for LoreRim or Nolvus.
- [Distant normal maps and directional snow](docs/DISTANT_MATERIALS.md) covers the optional atlas, cache versions and viewer controls.
- [Shadow submission benchmark](docs/CPU_BENCHMARK.md) separates CPU submission cost from the live frame budget and describes what to measure before replacing camera depth draws.
- [Cross-GPU results and setup](docs/CROSS_GPU.md) covers the GTX 570, GTX 1070 Ti and RTX 4080 SUPER, including adapter selection on hybrid systems.
- [LoreRim mist diagnostics](docs/LORERIM_RIBBONS.md) isolates colour, depth and named post-world draws. Probes are off by default.

## Building from Source

Requires Visual Studio 2022, CMake 3.24+, `VCPKG_ROOT` (`spdlog`, `simpleini`, `directxmath`, `directxtk`, `imgui`, `catch2`), and `TRP_DEPENDENCY_ROOT` (`CommonLibSSE-NG`, `detours`, `vcpkg_installed`).

```powershell
# 1. Fetch third-party C++ libraries (meshoptimizer, nifly, lz4, miniz)
.\scripts\fetch_deps.ps1

# 2. Configure & build all tools, viewer, SKSE plugin, and tests
cmake --preset default
cmake --build --preset release

# 3. Run the CPU and software D3D11 (WARP) suites (SNAN_HARDWARE_TESTS=OFF by default)
ctest --test-dir out/build/default -C Release --output-on-failure

# 4. With Python 3.10+ and Tcl/Tk, build and test the private kit locally
python -B scripts/test_build_mo2_cache.py
python -B scripts/package_preview.py
python -B scripts/test_preview.py
```

The default `SNAN_HARDWARE_TESTS=OFF` build runs CPU tests and uses WARP for
D3D11 shader creation, shadows, texture baking and synthetic backend tests.
The optional `[community-lighting]` check uses the same software device with
`SNAN_TEST_HOST_SHADERS` pointing to the installed Shaders directory. These
checks do not measure GPU performance or debug-layer diagnostics.

Standalone hardware tests are excluded from the default build. The real
Tamriel backend upload also stays hidden in hardware builds. Hardware debug
device tests have coincided with system resets on the development machine.
This test setting does not change the plugin, viewer or cookers.

## CLI Workflow (Offline Scan -> Cook -> Real Tamriel Flyover)

```powershell
# Scan worldspace placements from Skyrim Data directory
out\build\default\Release\snan_scan_world.exe --data "<Skyrim>\Data" --world 0x0000003C --out tamriel.swld --verify-bsa

# Cook unique NIFs to .snan DAGs & bake 2048-slice BC3 distant texture atlases
out\build\default\Release\snan_cook_world.exe --swld tamriel.swld --data "<Skyrim>\Data" --out tamriel_cache --atlas-size 256 --max-atlas-slices 2048 --format bc3

# Launch interactive real-Tamriel viewer or headless 1440p GPU benchmark
out\build\default\Release\SkyrimNaniteViewer.exe --tamriel-swld tamriel.swld --tamriel-manifest tamriel_cache\tamriel.sman --tamriel-atlas tamriel_cache\tamriel_diffuse.satl
```


## Large mod lists and diffuse atlas coverage

The cooker defaults to 2,048 slices, including the white fallback. For lists with
more textures, use `--max-atlas-slices 4096`. The cooker prioritizes grass, then
weights world textures by mesh placements and cluster count. Only successfully
baked slices take space.

Caches with 2,048 or fewer slices retain the original SATL v1 (RGBA8) or v2 (BC3)
format. Larger caches use SATL v3. Deploy the matching plugin and complete shader
directory, including `NaniteDiffuse.hlsli`, before using a v3 cache. Older plugins
cannot read v3. Existing caches work with the updated renderer.

The renderer maps logical diffuse slices 0-2,047 to pixel shader slot `t10` and
2,048-4,095 to `t11`. Only logical slice 0 is reserved. Distant objects, grass
and alpha-tested shadows share this mapping. Increasing the limit adds no draw
buckets. See [the Nolvus atlas comparison](docs/ATLAS_VERIFICATION.md) for
coverage, GPU memory and remaining gaps.
