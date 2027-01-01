# Third-party notices and source references

This inventory covers the x64 Release build of `SkyrimNanite.dll`,
`SkyrimNaniteBuilder.exe`, `snan_cook_world.exe` (and optional developer tools
`snan_scan_world.exe`, `snan_grass_lod.exe`, and `snan_add_season.exe`), their
HLSL files and the Python cache builder. The links under **Notices** open the
accompanying license texts. Each license applies to the named dependency.

## World scanner and cooker

The scanner reads plugins and archives through the world library. The
cooker adds the geometry compiler and the Direct3D texture pipeline.
The SKSE plugin links the world, pipeline and renderer libraries.

| Component | Source revision used | Notices |
|---|---|---|
| LZ4 library and bundled xxHash | [lz4/lz4](https://github.com/lz4/lz4/tree/e04b4e2a86fa54aea5f7ac7c24d221be2a2b57ea/lib) | [LZ4 BSD-2-Clause](third_party/lz4.txt), [xxHash BSD-2-Clause](third_party/xxhash.txt) |
| miniz | [richgel999/miniz](https://github.com/richgel999/miniz/tree/347653fb1b4dec254f71cebe3b6ca40fdaeab458) | [MIT](third_party/miniz.txt), [additional miniz_zip.c attribution](third_party/miniz-zip.txt) |
| meshoptimizer and `demo/clusterlod.h` | [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer/tree/a225a5772c29aef9fc8c182791dcaba048817cf9) | [MIT](third_party/meshoptimizer.txt) |
| nifly | [ousnius/nifly](https://github.com/ousnius/nifly/tree/108d7d6168aae5dbbc4bd7169b70fbdc8fa5f515) | [GNU GPL v3](third_party/nifly-GPL-3.0.txt) |
| Miniball by Bernd Gaertner | [Header bundled with nifly](https://github.com/ousnius/nifly/blob/108d7d6168aae5dbbc4bd7169b70fbdc8fa5f515/external/Miniball.hpp) | [Header notice](third_party/nifly-Miniball.txt), [GNU GPL v3 or later](third_party/nifly-GPL-3.0.txt) |
| half 2.2.1 by Christian Rau | [Header bundled with nifly](https://github.com/ousnius/nifly/blob/108d7d6168aae5dbbc4bd7169b70fbdc8fa5f515/external/half.hpp) | [MIT](third_party/nifly-half.txt) |

## Plugin integration

| Component | Source | Notices |
|---|---|---|
| CommonLibSSE-NG 8.1.0 | [alandtse/CommonLibSSE-NG](https://github.com/alandtse/CommonLibSSE-NG) | [GNU GPL v3 or later](third_party/commonlibsse-ng-GPL-3.0.txt), [modding and linking exceptions](third_party/commonlibsse-ng-EXCEPTIONS.md), [original MIT attribution](third_party/commonlibsse-ng-legacy-MIT.txt) |
| Hacker Disassembler Engine 64 from MinHook v1.3.4 | [TsudaKageyu/minhook](https://github.com/TsudaKageyu/minhook/tree/c3fcafdc10146beb5919319d0683e44e3c30d537/src/hde) | [MinHook](third_party/minhook.txt), [HDE64](third_party/hde64.txt) |
| Detours by Nukem | [Nukem9/Detours](https://github.com/Nukem9/Detours) | [MIT](third_party/detours.txt) |
| Zydis and Zycore | Bundled in the Detours source tree under `detours/zydis` and `detours/zydis/dependencies/zycore` | [Zydis MIT](third_party/zydis.txt), [Zycore MIT](third_party/zycore.txt) |

The CommonLibSSE-NG and Detours directories used for this build were
source snapshots without Git metadata. Preserve those exact snapshots
when preparing the corresponding source. The inventory links identify
upstream projects and cannot reconstruct local changes.

## Graphics, logging and settings

The build used the vcpkg `x64-windows-static-md` triplet. The package
versions and upstream tags come from the installed vcpkg SPDX records.

| Component | Port version and upstream tag | Notices |
|---|---|---|
| DirectXMath | [2024-02-14#1, feb2024b](https://github.com/microsoft/DirectXMath/tree/feb2024b) | [MIT](third_party/directxmath.txt) |
| DirectX Tool Kit for DirectX 11 | [2024-06-04, jun2024](https://github.com/microsoft/DirectXTK/tree/jun2024) | [MIT](third_party/directxtk.txt) |
| spdlog | [1.14.1, v1.14.1](https://github.com/gabime/spdlog/tree/v1.14.1) | [MIT](third_party/spdlog.txt) |
| fmt | [10.2.1#2, 10.2.1](https://github.com/fmtlib/fmt/tree/10.2.1) | [MIT with optional exception](third_party/fmt.txt) |
| Dear ImGui | [1.90.7, v1.90.7](https://github.com/ocornut/imgui/tree/v1.90.7) | [MIT](third_party/imgui.txt) |
| SimpleIni | [4.22, v4.22](https://github.com/brofield/simpleini/tree/v4.22) | [MIT](third_party/simpleini.txt), [installed header notice](third_party/simpleini-header.txt) |

The cache builder uses the Python standard library. Python, Skyrim,
SKSE, user assets, generated caches and Windows runtime libraries are
external to this inventory. Catch2 belongs to separate test executables.
This plugin configuration disables Xbyak, and VR unless built with `SNAN_VR`.

## Preparing a public download

The [CommonLibSSE-NG license notes](https://github.com/alandtse/CommonLibSSE-NG/blob/ng/README.md#license)
describe the original MIT notice as historical attribution and explain
the GPL-compatible licensing requirement for statically linked plugins.
Review the [exceptions](third_party/commonlibsse-ng-EXCEPTIONS.md) and
the [GNU GPL v3 source provisions](https://spdx.org/licenses/GPL-3.0-only.html)
in sections 1, 5 and 6 alongside the actual source files.

SkyrimNanite itself is under the [GNU GPL v3](../LICENSE), like nifly. For a
downloadable release, offer the matching machine-readable corresponding source
alongside the binaries at no additional charge, with clear download
instructions. Include build and installation scripts, exact library
sources needed for the build, local changes and license notices. Retain
this inventory and its `third_party` directory together.
`scripts/package_mod.py` puts the license into the zip and writes the
project's source archive for the same commit next to it. Upload both. That
archive leaves out the libraries, which the table above pins.
