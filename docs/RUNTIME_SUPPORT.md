# Game versions

This build accepts the seven desktop SE/AE combinations below, plus **experimental
Skyrim VR 1.4.15** when built with `SNAN_VR=ON`. Steam 1.6.1130 support was added
after 0.5.0. Install SKSE64 (or SKSEVR 2.0.12 on VR) for your store and game version,
plus the matching Address Library table for that executable.
**Experimental** means the plugin accepts the version and keeps its hook
checks enabled. A successful launch alone does not establish that every
rendering feature works.

| Game | Status | Version from SKSE | File version | Evidence for SkyrimNanite |
| --- | --- | --- | --- | --- |
| Steam 1.5.97 | Standard | 1.5.97.0 | 1.5.97.0 | Previously played on Nolvus Awakening |
| Steam 1.6.1170 | Standard | 1.6.1170.0 | 1.6.1170.0 | Previously played on LoreRim and HexRim, 42/42 offline checks on a reference image |
| Steam 1.6.640 | **Experimental** | 1.6.640.0 | 1.6.640.0 | All audited Address Library IDs resolve; 24/24 data, vtable, and getter checks pass on the Steam depot executable (18 `.text` code sites are SteamStub-encrypted on disk and checked live at load) |
| GOG 1.6.659 | **Experimental** | 1.6.659.1 | 1.6.659.0 | All audited Address Library IDs resolve. Executable still needed |
| Steam 1.6.1130 | **Experimental** | 1.6.1130.0 | 1.6.1130.0 | 42/42 offline checks on the original depot executable. In-game validation pending |
| GOG 1.6.1179 | **Experimental** | 1.6.1179.1 | 1.6.1179.0 | 42/42 offline checks on the original executable from a ZIP |
| Steam 1.7.104 | **Experimental** | 1.7.104.0 | 1.7.104.0 | 42/42 offline checks on the unmodified depot executable |

Some players report success on 1.7.x. Only **1.7.104** is enabled in that
series. 1.7.99, other unlisted builds, Epic and Game Pass are excluded. Skyrim VR
1.4.15 (`1.4.15.1` SKSEVR / `1.4.15.0` file version) is admitted only when the
plugin is [built with `SNAN_VR=ON`](SKYRIM_VR.md) and remains experimental
(`experimental VR port, headset validation pending`; `scripts/runtime_audit.py`
does not audit `SkyrimVR.exe`, and offline query/pair checks are separate from
in-headset validation).
All experimental profiles still need reproducible in-game checks.

## If you try an experimental version

Use a copy of your profile and a test save. Start with the default settings.
Check whether the cache builds, load an exterior and toggle the distant view
with **Ctrl+Shift+F9**. Check a cell transition, the world map and a return
from an interior. If a problem appears, record the location and whether the
toggle changes it.

Include the exact version, store, SKSE version, modlist, graphics mods and
the `[Session Summary]`, `[Runtime]` and relevant hook warnings from the log.
Review paths for personal details before sharing.

- Steam logs to `Documents\My Games\Skyrim Special Edition\SKSE\SkyrimNanite.log`.
- GOG logs to `Documents\My Games\Skyrim Special Edition GOG\SKSE\SkyrimNanite.log`.
- Skyrim VR logs to `Documents\My Games\Skyrim VR\SKSE\SkyrimNanite.log`.
- The automatic builder logs to `%LOCALAPPDATA%\SkyrimNanite\Logs\build.log`.
  Install the included builder and DLL together. The plugin passes the verified
  store to the startup and background builds. On GOG the builder reads only
  the GOG profile folders for `plugins.txt` and `SkyrimPrefs.ini`. It waits if
  the plugin list is missing. Only a standalone builder without `--store`
  uses `Galaxy64.dll` to identify GOG.

## How the plugin selects a runtime

[RuntimeProfiles.h](../src/skse/RuntimeProfiles.h) separates the support label
from the available evidence. As in Theo's Render Pipeline, the fourth field
from SKSE identifies the store. GOG uses `RUNTIME_TYPE_GOG` (1). The game file
version ends in zero and selects the Address Library table. For example,
GOG 1.6.1179 needs `versionlib-1-6-1179-0.bin`.

[Plugin.cpp](../src/skse/Plugin.cpp) exports `SKSEPlugin_Version` with
`UsesAddressLibrary()` and `UsesUpdatedStructs()`. `SKSEPlugin_Query` checks
the SKSE runtime and rejects the editor. AE loaders can go directly from
metadata to `SKSEPlugin_Load`. Load repeats that check and requires the file
version from CommonLib to select the same profile before registering hooks.
Steam 1.7.104 uses the format 5 table and ID `523589` for
`UpdateActiveGridObjectSubsegments`. Earlier AE builds use `31847`.

On 1.6.640 and 1.6.659 the tables establish that the IDs exist. The spacing
between entries does not establish instruction bytes or function boundaries.
Theo's Render Pipeline separately confirmed the 1.6.640 render-world anchor
(`106583 + 0x84` calls `106609`) and the graphics state layout (runtime data
at `+0x60`, camera stride `0x290`, jitter flag `+0x284`). The other Nanite
sites still need those exact executables.

- Entry hooks check the instructions to copy. Terrain guards check prologues
  or unique patterns and skip incompatible sites.
- On the two builds without verified unencrypted code sites (`1.6.640` and
  `1.6.659`), the `Main::RenderWorld + 0x308` hook (used for ground shadows,
  early 3D World Map draws, and ENB with dormant CS) must lead to ID `106587`
  when Community Shaders does not own the call. With active Community Shaders
  the existing call-ownership checks apply. The fallback call at
  `Renderer::End + 9` must lead to `109135` and the `DetachAll` release call
  must lead to `31633`. A mismatch skips that hook.
- Active-cell submission stays restricted to Steam 1.6.1170.

## Steam 1.6.1130 offline evidence

The depot image recorded in `RuntimeProfiles.h` has readable `.text` and no
`.bind` section. Its format 2 table resolves all 48 distinct IDs in the 42
checks. Disassembly confirmed whole, position-independent instruction prefixes
at all 13 entry detours and these direct calls (offsets from the named ID).

| Site | Caller + offset | Callee |
| --- | --- | --- |
| Renderer end fallback | `77246 + 0x09` | `109135` |
| Render-world anchor | `106583 + 0x84` | `106609` |
| Render-world deferred | `106583 + 0x308` | `106587` |
| DetachAll release | `31839 + 0x18A` | `31633` |

The unique null-block branch pattern starts at `31837 + 0x2A5`. Its patched
jump lands at `+0x2CB`, the instruction after both visibility paths. The
12-byte subsegment signature matches ID `31847`. ID `523589` is absent.

These additional layout checks used the 1.6.1130 instructions and CommonLib
accessors. They are separate from the automated inventory.

| Area | Evidence in 1.6.1130 |
| --- | --- |
| World and cells | TES world space at `+0x148`. Cell constructor `18876` initializes cell data at `+0x68`, water at `+0x78`, lock at `+0x120` and world space at `+0x128`. |
| Plugin lists | `13716` reads TESDataHandler full and light arrays at `+0xD70` and `+0xD88`, with counts at `+0xD80` and `+0xD98`. |
| Scene visibility | `70272` initializes NiAVObject flags at `+0xF4` and user data at `+0xF8`. The OnVisible hook uses the NiCullingProcess base fields at `+0x08`, `+0x18` and `+0x20` (constructor `71079`). |
| Renderer and camera | Depth stencils start at `+0x2018`. Camera lookup `77503` uses State cache pointer/count `+0xA8/+0xB8`, stride `0x290` and jitter byte `+0x284`. |
| Shaders | Accumulator flags at `+0x128`, render mode at `+0x150`, shader filename at `+0x88` and ImageSpaceManager sunlight scale at `+0xE0`. |

## Reproduce the offline checks

Run from the repository root. The audit reads files without launching Skyrim.
A ZIP containing one `SkyrimSE.exe` also works as an `--exe` input.

```powershell
python -I -B scripts/runtime_audit.py --addrlib "<Address Library>/SKSE/Plugins" --exe "<game>/SkyrimSE.exe" --json out/runtime-audit.json
python -I -B scripts/check_plugin_query.py out/build/default/stage/Release/SKSE/Plugins/SkyrimNanite.dll
python -B -m unittest discover -s scripts -p test_runtime_audit.py
out/build/default/Release/SkyrimNaniteSkseUnitTests.exe "[guards]"
out/build/default/Release/SkyrimNanitePipelineTests.exe "[autocook][runtime]"
```

Omit `--exe` for table coverage alone. The audit matches the exact canonical
filename and table header and ignores suffixed alternatives during directory
discovery. For example, `versionlib-1-6-1170-0-1.bin` has different mappings
from `versionlib-1-6-1170-0.bin`. Set `SNAN_ADDRLIB_DIR` to a real AE table
directory to include the optional test against the recorded table hashes.

The 42 checks cover 18 code sites, 6 virtual function slots, 16 data addresses
and 2 getters. Calls and virtual slots with known target IDs must lead to the
expected addresses. A `.bind` section alone says nothing about whether the
checks will pass. Try the original file first. The 1.6.1130 and 1.7.104 depot files
pass as supplied. A stock 1.6.1170 file failed most code checks, while the retained
1.6.1170 reference passed. A failure on disk needs investigation before
drawing conclusions about the running game.

The DLL check reads the exports and exercises Query with a stand-in SKSE
interface in 52 game/editor cases. Pass `--vr` for a VR-enabled DLL. Unit tests
cover all 49 pairings of the seven desktop SKSE and file identities.
These tests do not run Load inside Skyrim.
Keep the exact executable SHA-256 and table hashes with the profiles when
recording new evidence. A complete offline pass alone leaves the support
label experimental.
