# Changelog

All notable changes to Skyrim Nanite are documented here.

## 0.5.1

### Upgrade behavior

- **Keep your existing 0.5.0 cache.** No `.snan`, `.swld`, or `.sgrs` binary format change is introduced.
- Profiles containing Base Object Swapper `_SWAP.ini` files refresh once automatically under `AutoBuild=true` to apply BOS 4.0 transforms and named reference overrides.
- To pick up the improved sparse pine needle coverage (atlas recipe `7`) and stacked Complex Grass boundary fixes on an existing 0.5.0 cache, click **Rebuild at the next launch** once in `Shift+Home -> Build & Cache` (unchanged rigid meshes and unaffected atlas slices are reused incrementally).

### Highlights

- **Experimental Steam `1.6.1130` support:** Passed all 48 Address Library ID checks and 42 offline executable checks on the original depot `SkyrimSE.exe` (`1.6.1130.0`, `UpdateActiveGridObjectSubsegments` ID `31847`). Marked experimental pending live in-game validation (active-cell submission stays `1.6.1170`-only).
- **In-game keybind rebinding & live tree toggle (`Shift+Home`):**
  - Added a **Keys** tab to rebind the primary menu shortcut, alternate shortcut, and renderer toggle in game (`Ctrl`/`Shift`/`Alt` combos, `Esc` cancel, conflict and bare-alphanumeric guards, DirectInput navigation-key `Home`/`End`/`Insert` mapping fix, per-mod-list INI and Undo persistence).
  - Added **Picture -> Use Skyrim's distant trees** (`ExcludeTrees`) to switch live between Nanite distant trees and Skyrim's native tree LODs via async exterior reload from the existing cache without invalidating the cache or triggering AutoBuild, while ensuring native tree LOD suppression is disabled.
- **`Shift+Home` D3D11 state-guard & ImGui context fixes (#1207415):** Preserves all 64 Feature Level `11.1` output-merger UAV slots (previously only slots `0-7` were checked before replaying `OMSetRenderTargets`) and saves/restores the caller's `ImGuiContext*` across panel draws, toast draws, and shutdown — eliminating state corruption even when Nanite rendering is toggled off.
- **Open Shaders shadowed-tree lighting parity:** Matches Open Shaders' `TREE_ANIM` ambient/IBL normal reorientation (including optional `EnableFoliageAmbientFlip` and Open Shaders `2.25` Snow Cover compatibility) so shadowed distant leaves no longer turn near-black relative to sunlit leaves, without altering Vanilla, ENB, Community Shaders, Bottled Shaders, or VR.
- **Distant pine needle fullness (atlas recipe `7`):** Extends bounded mip-0 alpha-coverage calibration up to `8x` (with a 10% overcoverage guard and fallback) for single-cutoff foliage sheets so thin 1 px needle strokes survive downsampling into 256 px Balanced atlases at high alpha cutoffs without making foliage blocky.
- **Stacked Complex Grass boundary fixes (#1204262):** Stops normal-half color/alpha bleeding across the `V = 0.5` split in square stacked DDS crops, shared stacked base samples (`NaniteGrass.hlsl`), and baked grass LOD cards.
- **Base Object Swapper `4.0` `[Transforms]` & named reference overrides:** Adds BOS `4.0` `Data\BaseObjectSwapper` discovery and compound place-filter semantics, reference EditorID resolution, exact-rotation clamping fixes, and BOS `4.0` cache `InputKey` tracking.
- **ESM parser bounds & diagnostics:** Fixes compressed-record speculative read-ahead to stay strictly inside parent group bounds without 32-bit size overflow, and reports exact record signature, FormID, offset, declared size, parent end, and file size when a malformed plugin triggers `Record exceeds group`.

## 0.5.0

### Upgrade behavior

- **Keep your existing cache and install the matching `SkyrimNanite.dll`, `SkyrimNaniteBuilder.exe`, and `snan_cook_world.exe` together.**
- **Managed automatic caches (`AutoBuild=true`):** On the next launch, older profiles refresh once (rest-pose geometry recipe `v10`, even when your mod list has not changed) to recover tree and plant faces stored only in Skyrim skin partitions, refresh distant grass, and reuse unchanged rigid meshes and compatible texture slices while keeping your selected worlds and seasons. Subsequent launches with unchanged mods go straight into Skyrim.
- **Manual / `AutoBuild=false`:** Skyrim uses its own distance while an older build is outdated (check `Shift+Home -> Build & Cache` for the status). To refresh once, temporarily set `AutoBuild=true` under `[Cache]` in `SkyrimNanite_Custom.ini`, launch Skyrim to let the refresh finish, and turn `AutoBuild=false` back on afterward.
- **Kit / Data-installed caches:** A cache installed as a mod under `Data` takes priority and must be rebuilt with the matching builder kit (`docs/MO2_CACHE.md`).
- **Optional `.snan` v2 caches (`SnanV2Format=false` by default):** Recipe 10 rest-pose repacks use `meshes_v2/<hash>-rest.r10.snan2`. Stale unversioned `*-rest.snan2` overlays are ignored and fall back cleanly to `.snan` v1.

### Highlights

- **One universal DLL for desktop SE/AE and experimental Skyrim VR 1.4.15:** `SkyrimNanite-0.5.0.zip` now ships a single `SkyrimNanite.dll` and one shared desktop-default `SkyrimNanite.ini` covering Steam `1.5.97` and `1.6.1170` (tested in game), experimental Steam `1.6.640` / `1.7.104` and GOG `1.6.659` / `1.6.1179`, and **experimental Skyrim VR 1.4.15** (requires SKSEVR `2.0.12` and VR Address Library; desktop SE/AE requires no VR runtime DLLs). On Skyrim VR, `Config::RestrictToStereoSurfaces()` enforces stereo safety after every config load and hot reload, and VR keeps an isolated cache identity so it never collides with a desktop MO2 profile. **Skyrim VR 1.4.15 has not yet been validated on a VR headset.**
- **Legacy skin-partition tree geometry recovery:** Recovers tree and foliage faces stored only inside Skyrim `BSDismemberSkinInstance` / `NiSkinPartition` blocks (restoring legacy trees such as Beyond Skyrim: Bruma aspens that earlier builds skipped or cooked as bare trunks), paired with automatic one-time managed cache refresh (`v10`).
- **Mixed-border native LOD preservation:** Preserves native object LOD beyond cooked edges in mixed border tiles (such as Beyond Skyrim: Bruma's Imperial City skyline border).
- **Distant grass blade & color retention (PR #18):** Preserves distant grass color and blade definition on fresh and refreshed caches, with stacked-sheet 64 px fine grass UV taps inset to `0.008..0.492` to prevent cross-sheet bilinear bleed.
- **Active-cell handoff, seasonal swap, and pre-water depth hardening:** Keeps cooked interactive and seasonal-swap placements covered in partial cells until native 3D attaches without static probe delays or dissolves, handles Seasons-to-base world returns without restarting resolved waits, and protects pre-water depth at rounded D24 cell edges.
- **Opt-in experimental options (all OFF by default in `SkyrimNanite.ini` and `Shift+Home -> Experimental`):**
  - Optional `.snan` v2 compressed geometry container (`SnanV2Format=false`, separate `meshes_v2/` storage leaving v1 caches intact) and 2-tier compressed GPU VRAM pool (`CompressedVramPool=false`, `DecodedCacheMB=32`, allocates `0 B` extra VRAM when off; restart required).
  - Optional cluster bitstream GPU transcode (`NaniteBitstreamCompression=false`), GPU BVH minimum-cluster threshold (`GpuBvhMinClusters=64`), distant tree wind-sway disable distance (`TreeSwayDisableDistance=0`), and opt-in early `OnVisible` active-cell suppression / near-range cascade shadows (`ActiveCellEarlySuppress=false`, `ActiveCellNearShadows=false`).

### Known visual caveats

- **Skyrim VR 1.4.15:** Experimental and unverified on a real VR headset; stereo restrictions disable `Shift+Home`, `WorldMap`, ENB/CS hooks, shadows, and experimental options on VR.
- **Bruma mixed-border clipping:** Right at the baked-only border edge of Bruma's Imperial City tile (`bsheartland.4.20.32.bto`), some border rocks and small trees at the immediate seam can still differ from native LOD (the Imperial City skyline, bridges, shoreline, and restored aspen slopes render intact).
- **Close-range FullLOD handoff flash:** Some close-range FullLOD structures (such as modded standing stones) can briefly flash before fading in on approach.
- **Native river water-cell transitions:** Sharp diagonal seams on distant river water under ENB/water mods are native Skyrim/ENB water-cell transitions (reproducible with `Ctrl+Shift+F9` off) and are not altered by Skyrim Nanite's fog repair.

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
