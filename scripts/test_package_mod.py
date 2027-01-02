"""The player's zip holds everything for a first launch, at paths that a mod manager can install as they are."""
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from zipfile import ZipFile

import package_mod
import package_preview


class PackageModTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.build = self.root / "build"
        cache = package_mod.cache
        self.stage = self.build / "stage/Release"
        plugins = self.stage / cache.PLUGIN
        self.tools = plugins / "SkyrimNanite/Tools"
        self.tools.mkdir(parents=True)
        (plugins / cache.SHADERS).mkdir(parents=True)
        (self.build / "Release").mkdir()
        (plugins / "SkyrimNanite.dll").write_bytes(b"MZ")
        shutil.copyfile(package_mod.ROOT / "package" / cache.PLUGIN / "SkyrimNanite.ini", plugins / "SkyrimNanite.ini")
        for name in cache.REQUIRED_SHADERS:
            shutil.copyfile(package_mod.ROOT / "src/viewer/Shaders" / name, plugins / cache.SHADERS / name)
        for name in package_mod.TOOLS:
            for folder in (self.tools, self.build / "Release"):
                (folder / name).write_bytes(name.encode())

    def test_layout(self):
        with ZipFile(package_mod.package(self.build, self.root / "out")) as archive:
            self.assertEqual(Path(archive.filename).name, "SkyrimNanite-0.5.0.zip")
            names = archive.namelist()
            ini = archive.read("SKSE/Plugins/SkyrimNanite.ini").decode()
            for option in ("SoftwareRaster", "SoftwareRasterMasked", "UnifiedVisBuffer", "GpuBvhCull",
                           "CompactStreamingPool", "NaniteBitstreamCompression", "SnanV2Format", "CompressedVramPool",
                           "StreamedMaterials", "LandSurface", "ActiveCellWhitelist",
                           "ActiveCellEarlySuppress", "ActiveCellNearShadows",
                           "ActiveCellWhitelistAllowTwoSided", "ActiveCellWhitelistCensus",
                           "EnableShadowCascadeBatching", "EnablePointSpotShadowBatching",
                           "ShadowBatchIncludeAlphaTest", "NaniteShadowLod", "NaniteShadowSwRaster",
                           "NaniteVsmPageCache", "MultiViewCull", "TightCityExteriorFootprint"):
                settings = [line for line in ini.splitlines() if line.startswith(option + "=")]
                self.assertEqual(settings, [option + "=false"])
            self.assertIn("DecodedCacheMB=32", ini.splitlines())
            self.assertIn("ActiveCellStaticNanite=false", ini.splitlines())
            self.assertIn("GpuBvhMinClusters=64", ini.splitlines())
            self.assertIn("VirtualTerrain=false", ini.splitlines())
            self.assertIn("PreserveTerrainLOD=true", ini.splitlines())
            self.assertIn("ShadowRangeHandoff=false", ini.splitlines())
            self.assertIn("TreeSway=true", ini.splitlines())
            self.assertIn("TreeSwayDisableDistance=0", ini.splitlines())
            self.assertIn("CSSnowCover=true", ini.splitlines())
            self.assertIn("TreeBrightness=1.0", ini.splitlines())
            self.assertIn("TreeSaturation=1.0", ini.splitlines())
            self.assertIn("GrassSaturation=1.0", ini.splitlines())
            self.assertIn("ObjectBrightness=1.0", ini.splitlines())
            self.assertIn("ObjectSaturation=1.0", ini.splitlines())
            self.assertIn("AutoCookInGame=true", ini.splitlines())
            shaders = "SKSE/Plugins/SkyrimNanite/Shaders/"
            for source in (package_mod.ROOT / "src/viewer/Shaders").iterdir():
                if source.is_file():
                    self.assertEqual(archive.read(shaders + source.name), source.read_bytes(), source.name)
            note = archive.read("SKSE/Plugins/SkyrimNanite/SOURCE.txt").decode()
            self.assertIn("https://github.com/theosw/SkyrimNanite\n", note)
            self.assertIn(package_mod.git("rev-parse", "HEAD"), note)
        self.assertTrue(all(name.startswith("SKSE/Plugins/SkyrimNanite") for name in names))
        for name in ("SkyrimNanite.dll", "SkyrimNanite.ini", "SkyrimNanite/Tools/SkyrimNaniteBuilder.exe",
                     "SkyrimNanite/Tools/snan_cook_world.exe",
                     "SkyrimNanite/Shaders/NaniteDraw.hlsl", "SkyrimNanite/Shaders/CommunityLighting.hlsl",
                     "SkyrimNanite/Shaders/NaniteShadowMultiViewCS.hlsl",
                     "SkyrimNanite/Shaders/VirtualTerrain.hlsl", "SkyrimNanite/Shaders/VirtualTerrainMaterial.hlsli",
                     "SkyrimNanite/Shaders/NativeSurface.hlsli", "SkyrimNanite/Shaders/NaniteDecodedCacheCS.hlsl",
                     "SkyrimNanite/Licenses/THIRD_PARTY.md", "SkyrimNanite/RUNTIME_SUPPORT.md",
                     "SkyrimNanite/LICENSE", "SkyrimNanite/SOURCE.txt"):
            self.assertIn("SKSE/Plugins/" + name, names)
        for retired in ("snan_grass_lod.exe", "snan_add_season.exe"):
            self.assertNotIn("SKSE/Plugins/SkyrimNanite/Tools/" + retired, names)
        # No scripts, bakes or game data.
        self.assertFalse([n for n in names if n.endswith((".py", ".cmd", ".cso", ".snan", ".satl", ".ssrc",
                                                        ".svt", ".svm", ".dds"))])

    def test_vr_cache_and_preview_guard(self):
        for value in ("On", "1", "true", "YeS", "Y", "2", "-1", "+0.5", ".25", "1e-3", "0x10"):
            with self.subTest(value=value):
                (self.build / "CMakeCache.txt").write_text(f"SNAN_VR:BOOL={value}\n")
                self.assertTrue(package_mod.is_vr_build(self.build))
                with self.assertRaisesRegex(ValueError, "SNAN_VR=OFF"):
                    package_preview.files(self.build)
        (self.build / "CMakeCache.txt").write_text("SNAN_VR:BOOL=OFF\n")
        self.assertFalse(package_mod.is_vr_build(self.build))

    def test_zero_and_invalid_vr_values(self):
        for value in ("0", "-0.0", "0e2", "0x0", "NO", "FALSE", "2junk", ""):
            with self.subTest(value=value):
                (self.build / "CMakeCache.txt").write_text(f"SNAN_VR:BOOL={value}\n")
                self.assertFalse(package_mod.is_vr_build(self.build))

    def test_universal_all_runtime_package(self):
        (self.build / "CMakeCache.txt").write_text("SNAN_VR:BOOL=ON\n")
        name = package_mod.NAME
        with ZipFile(package_mod.package(self.build, self.root / "out")) as archive:
            self.assertEqual(Path(archive.filename).name, name + ".zip")
            names = archive.namelist()
            folder = "SKSE/Plugins/SkyrimNanite/"
            dlls = [n for n in names if n.lower().endswith(".dll")]
            self.assertEqual(dlls, ["SKSE/Plugins/SkyrimNanite.dll"])
            self.assertFalse([n for n in names if "fomod" in n.lower()])
            note = archive.read(folder + "SOURCE.txt").decode()
            self.assertIn(name, note)
            self.assertIn("experimental and has not yet been validated on a VR headset", note)
            self.assertEqual(archive.read(folder + "SKYRIM_VR.md"), (package_mod.ROOT / "docs/SKYRIM_VR.md").read_bytes())
            self.assertEqual(archive.read(folder + "RUNTIME_SUPPORT.md"),
                             (package_mod.ROOT / "docs/RUNTIME_SUPPORT.md").read_bytes())
            self.assertIn(folder + "Shaders/StereoCommon.hlsli", names)
            self.assertIn(folder + "Shaders/NaniteDecodedCacheCS.hlsl", names)
            # Single shared desktop-default INI (stereo safety is enforced at runtime via RestrictToStereoSurfaces).
            expected_ini = (package_mod.ROOT / "package/SKSE/Plugins/SkyrimNanite.ini").read_bytes()
            self.assertEqual(archive.read("SKSE/Plugins/SkyrimNanite.ini"), expected_ini)
            ini = expected_ini.decode().splitlines()
            self.assertIn("DoubleTriangleCapacity=auto", ini)
            self.assertIn("WorldMap=auto", ini)
        custom = package_mod.package(self.build, self.root / "out2", name="SkyrimNanite-0.5.0-Universal-Proof")
        self.assertEqual(custom.name, "SkyrimNanite-0.5.0-Universal-Proof.zip")

    def test_two_sided_canopy_snow(self):
        shaders = package_mod.ROOT / "src/viewer/Shaders"
        draw = (shaders / "NaniteDraw.hlsl").read_text(encoding="utf-8")
        lighting = (shaders / "CommunityLighting.hlsl").read_text(encoding="utf-8")
        self.assertRegex(draw, r"if\s*\(!frontFace && !treeLeaf\)\s*\{\s*n = -n;")
        foliage = lighting.split("if (grass || treeLeaf)", 1)[1].split("else if (solidSnowFactor", 1)[0]
        self.assertIn("baseVis = grass ? 0.55f : 1.0f", foliage)
        self.assertIn("normalize(n + float3(0.0f, 0.0f, 0.5f))", foliage)
        self.assertIn("grass ? 1.0f : SnowCover::GetObjectFade(viewDist)", foliage)
        self.assertIn("distMult * skylight * saturate(mult + weatherMult)", foliage)

    def test_release_versions_match_the_plugin_and_builder(self):
        root = package_mod.ROOT
        diagnostics = (root / "src/skse/SessionDiagnostics.h").read_text(encoding="utf-8")
        parts = re.search(r"major\s*=\s*(\d+),\s*minor\s*=\s*(\d+),\s*patch\s*=\s*(\d+)", diagnostics)
        self.assertIsNotNone(parts)
        version = ".".join(parts.groups())
        self.assertEqual(package_mod.NAME, f"SkyrimNanite-{version}")
        for name in ("CMakeLists.txt", "src/skse/CMakeLists.txt"):
            self.assertIn(f"VERSION {version}", (root / name).read_text(encoding="utf-8"))
        self.assertIn(f'"build": "{version}"', (root / "src/skse/PhotoCapture.cpp").read_text(encoding="utf-8"))

    def test_private_path_is_refused(self):
        (self.stage / package_mod.cache.PLUGIN / "SkyrimNanite.dll").write_bytes(b"MZ C:\\Users\\someone\\a.h")
        with self.assertRaisesRegex(ValueError, "user's folder"):
            package_mod.files(self.build)

    def test_stale_tool_is_refused(self):
        (self.tools / "snan_cook_world.exe").write_bytes(b"older")
        with self.assertRaisesRegex(ValueError, "snan_cook_world"):
            package_mod.files(self.build)


if __name__ == "__main__":
    unittest.main()
