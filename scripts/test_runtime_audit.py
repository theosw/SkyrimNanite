import contextlib
import io
import os
import re
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import runtime_audit as ra

ROOT = Path(__file__).resolve().parents[1]


def encode_v2(entries, version=(1, 6, 640, 0), psize=8):
    """Address Library format 2, with the delta encodings the real files use."""
    out = bytearray(struct.pack("<i4i", 2, *version))
    name = b"SkyrimSE.exe"
    out += struct.pack("<i", len(name)) + name + struct.pack("<ii", psize, len(entries))
    pid = poff = 0
    for i, o in entries:
        if i == pid + 1:
            lo, idata = 1, b""
        elif 0 < i - pid < 256:
            lo, idata = 2, struct.pack("<B", i - pid)
        else:
            lo, idata = 7, struct.pack("<I", i)
        if o % psize == 0 and poff % psize == 0 and 0 < o // psize - poff // psize < 256:
            hi, odata = 8 | 2, struct.pack("<B", o // psize - poff // psize)
        elif 0 < o - poff < 65536:
            hi, odata = 4, struct.pack("<H", o - poff)
        else:
            hi, odata = 0, struct.pack("<Q", o)
        out += struct.pack("<B", lo | hi << 4) + idata + odata
        pid, poff = i, o
    return bytes(out)


def encode_v5(entries, version=(1, 7, 104, 0)):
    count = max(i for i, _ in entries) + 1
    dense = [0] * count
    for i, o in entries:
        dense[i] = o
    name = b"SkyrimSE.exe".ljust(64, b"\0")
    return struct.pack("<i4I", 5, *version) + name + struct.pack("<3i", 8, 0, count) + struct.pack(f"<{count}I", *dense)


def version_resource(version):
    text = (".".join(map(str, version)) + "\0").encode("utf-16-le")
    fixed = struct.pack("<II", 0xFEEF04BD, 0x10000) + struct.pack("<II", 0x10000, 0)  # 1.0.0.0, as SE 1.5.97 has
    return "VS_VERSION_INFO\0".encode("utf-16-le") + b"\0\0" + fixed + bytes(40) + \
        "ProductVersion\0".encode("utf-16-le") + b"\0\0" + text


def build_pe(text: bytes, text_rva=0x1000, data=b"", version=(1, 6, 659, 0), bind=False):
    """A PE32+ image with .text, .rdata (holding the version resource) and optionally SteamStub's .bind."""
    image_base = 0x140000000
    sections = [(".text", text_rva, text, 0x60000020), (".rdata", text_rva + 0x100000, data + version_resource(version), 0x40000040)]
    if bind:
        sections.append((".bind", text_rva + 0x200000, b"\xCC" * 16, 0xE0000020))
    pe = 0x80
    opt_size = 0xF0
    headers = pe + 24 + opt_size + 40 * len(sections)
    raw = (headers + 0x1FF) & ~0x1FF
    out = bytearray(raw)
    out[0:2] = b"MZ"
    struct.pack_into("<I", out, 0x3C, pe)
    out[pe:pe + 4] = b"PE\0\0"
    struct.pack_into("<HH", out, pe + 4, 0x8664, len(sections))
    struct.pack_into("<H", out, pe + 20, opt_size)
    struct.pack_into("<H", out, pe + 24, 0x20B)
    struct.pack_into("<Q", out, pe + 24 + 24, image_base)
    for n, (name, rva, body, flags) in enumerate(sections):
        o = pe + 24 + opt_size + 40 * n
        out[o:o + 8] = name.encode().ljust(8, b"\0")
        struct.pack_into("<IIII", out, o + 8, len(body), rva, len(body), len(out))
        struct.pack_into("<I", out, o + 36, flags)
        out += body
    return bytes(out), image_base


def call(at, target):
    return b"\xE8" + struct.pack("<i", target - (at + 5))


class TableTest(unittest.TestCase):
    def write(self, d, name, body):
        p = Path(d) / name
        p.write_bytes(body)
        return p

    def test_format2_round_trip(self):
        entries = [(10, 0x1000), (11, 0x1010), (14, 0x1018), (106583, 0x14B0380), (403521, 0x31874F8)]
        with tempfile.TemporaryDirectory() as d:
            t = ra.load_table(self.write(d, "versionlib-1-6-640-0.bin", encode_v2(entries)))
        self.assertEqual((t.format, t.version, t.name), (2, (1, 6, 640, 0), "SkyrimSE.exe"))
        self.assertEqual(t.offsets, dict(entries))
        self.assertEqual(t.rva(12), 0)

    def test_format5_is_dense_and_zero_means_missing(self):
        with tempfile.TemporaryDirectory() as d:
            t = ra.load_table(self.write(d, "versionlib-1-7-104-0.bin", encode_v5([(3, 0x2000), (7, 0x3000)])))
        self.assertEqual((t.format, t.version), (5, (1, 7, 104, 0)))
        self.assertEqual(t.offsets, {3: 0x2000, 7: 0x3000})

    def test_truncated_format5_and_unknown_formats_fail(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                ra.load_table(self.write(d, "a.bin", encode_v5([(3, 0x2000)])[:-2]))
            with self.assertRaises(ValueError):
                ra.load_table(self.write(d, "b.bin", struct.pack("<i", 9) + bytes(64)))

    def test_find_tables_takes_se_and_ae_names(self):
        with tempfile.TemporaryDirectory() as d:
            self.write(d, "version-1-5-97-0.bin", encode_v2([(1, 0x10)], version=(1, 5, 97, 0)))
            self.write(d, "versionlib-1-6-659-0.bin", encode_v2([(1, 0x10)], version=(1, 6, 659, 0)))
            self.write(d, "versionlib-notes.bin", b"")
            found = ra.find_tables([Path(d)])
        self.assertEqual(sorted(t.version_string for t in found), ["1.5.97.0", "1.6.659.0"])

    def test_only_canonical_table_is_selected_even_when_an_alternate_sorts_first(self):
        version = (1, 6, 1170, 0)
        with tempfile.TemporaryDirectory() as d:
            alt = self.write(d, "versionlib-1-6-1170-0-1.bin", encode_v2([(1, 0x1110)], version))
            normal = self.write(d, "versionlib-1-6-1170-0.bin", encode_v2([(1, 0x2220)], version))
            tables = ra.find_tables([Path(d)])
            self.assertEqual([t.path for t in tables], [normal])
            self.assertEqual(tables[0].rva(1), 0x2220)
            with self.assertRaises(ValueError):
                ra.find_tables([alt])

    def test_rejects_misnamed_and_conflicting_tables_but_deduplicates_copies(self):
        with tempfile.TemporaryDirectory() as d:
            name = "versionlib-1-6-640-0.bin"
            sub = Path(d) / "backup"
            sub.mkdir()
            original = self.write(d, name, encode_v2([(1, 0x1234)]))
            other = self.write(sub, name, original.read_bytes())
            self.assertEqual(len(ra.find_tables([Path(d)])), 1)
            other.write_bytes(encode_v2([(1, 0x1111)]))
            with self.assertRaisesRegex(ValueError, "conflicting"):
                ra.find_tables([Path(d)])
            other.write_bytes(encode_v2([(1, 0x1234)], (1, 6, 659, 0)))
            with self.assertRaisesRegex(ValueError, "header"):
                ra.find_tables([other])

    def test_table_coverage_includes_expected_targets(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.write(d, "versionlib-1-6-640-0.bin", encode_v2([(106583, 0x1000)]))
            row = next(r for r in ra.coverage(ra.load_table(path)) if r["expected_id"] == 106587)
            self.assertFalse(row["ok"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertNotEqual(ra.main(["--addrlib", d]), 0)

    def test_site_ids_follow_the_runtime(self):
        subseg = next(s for s in ra.INVENTORY if s.name.endswith("UpdateActiveGridObjectSubsegments"))
        self.assertEqual(subseg.ident((1, 5, 97, 0)), 31060)
        self.assertEqual(subseg.ident((1, 6, 640, 0)), 31847)
        self.assertEqual(subseg.ident((1, 6, 659, 0)), 31847)
        self.assertEqual(subseg.ident((1, 6, 1130, 0)), 31847)
        self.assertEqual(subseg.expected((1, 6, 1130, 0)), subseg.expected((1, 6, 1170, 0)))
        self.assertEqual(subseg.ident((1, 7, 104, 0)), 523589)
        self.assertEqual(len(subseg.expected((1, 7, 104, 0))), 21)


class PrologueTest(unittest.TestCase):
    def test_guard_bytes_match_the_cpp_arrays(self):
        source = (ROOT / "src/skse/TerrainNodeGuards.h").read_text(encoding="utf-8")
        source = re.sub(r"//[^\n]*", "", source)
        arrays = {name: bytes(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", body))
                  for name, body in re.findall(r"\b(k(?:Ae|Se)\w+)\s*\{([^{}]*)\};", source)}
        se, ae, latest = (1, 5, 97, 0), (1, 6, 640, 0), (1, 7, 104, 0)
        # Shared SE/AE arrays have Ae names in the plugin. Compare each site's actual selection.
        guards = {
            "Finish": ("kSeFinishPrologue", "kAeFinishPrologue"),
            "UpdateObjects null branch": ("kAeUpdateObjectsNullBranch",) * 2,
            "UpdateActiveGridObjectSubsegments": ("kSeSubsegPrologue", "kAeSubsegProloguePre1799",
                                                  "kAeSubsegPrologue1799Plus"),
            "DetachAll": ("kAeDetachAllPrologue",) * 2,
            "DetachAll release": ("kSeDetachAllReleasePrefix", "kAeDetachAllReleaseSite"),
            "EnterMapMode": ("kAeEnterMapPrologue",) * 2,
            "ExitMapMode": ("kAeExitMapPrologue",) * 2,
            "SetVisible": ("kAeSetVisiblePrologue",) * 2,
        }
        sites = {s.name.split("::")[-1]: s for s in ra.INVENTORY if s.expect is not None}
        self.assertEqual(set(sites), set(guards))
        for name, (old, current, *new) in guards.items():
            for version, key in ((se, old), (ae, current), (latest, new[0] if new else current)):
                with self.subTest(site=name, version=version):
                    self.assertEqual(sites[name].expected(version), arrays[key])

    def test_guard_prologues_are_copyable(self):
        # Every prologue the plugin requires must also be copyable by Detours.
        for site in ra.INVENTORY:
            if site.kind != "prologue":
                continue
            for version in ((1, 5, 97, 0), (1, 6, 1170, 0), (1, 7, 104, 0)):
                expect = site.expected(version)
                if expect:
                    self.assertGreaterEqual(ra.safe_prologue_length(expect), 5, (site.name, version))

    def test_refuses_rip_relative_and_branches(self):
        self.assertEqual(ra.safe_prologue_length(bytes([0x48, 0x8B, 0x05, 1, 2, 3, 4, 0x90])), 0)  # mov rax,[rip+x]
        self.assertEqual(ra.safe_prologue_length(bytes([0xE9, 0, 0, 0, 0, 0x90])), 0)
        self.assertEqual(ra.safe_prologue_length(bytes([0x40, 0x53, 0x48, 0x83, 0xEC, 0x20])), 6)
        self.assertEqual(ra.safe_prologue_length(b"\x48\xB8\x01"), 0)  # truncated immediate

    def test_vr_member_offsets(self):
        hooks = (ROOT / "src/skse/SkyrimHookLayer.cpp").read_text(encoding="utf-8")
        self.assertIn("kFlagsOffsetVR = 0x150", hooks)
        self.assertIn("RelocateMember<Accumulator::RUNTIME_FLAGS>(&accumulator, 0x128, kFlagsOffsetVR)", hooks)
        self.assertNotIn("GetRuntimeFlags()", hooks)
        self.assertIn("RelocateMember<std::uint32_t>(main, 0x28, 0x20)", hooks)

    def test_inventory_matches_the_cpp_sources(self):
        # The IDs in the Python inventory must be the ones the plugin uses.
        sources = "".join((ROOT / "src/skse" / n).read_text(encoding="utf-8")
                          for n in ("SkyrimHookLayer.cpp", "TerrainNodeGuards.h", "RuntimeProfiles.h"))
        for site in ra.INVENTORY:
            if site.kind in ("data", "function", "vtable"):
                continue
            for ident in (site.se, site.ae, site.ae1799, site.targets[1]):
                if ident is not None:
                    self.assertRegex(sources, rf"\b{ident}u?\b", site.name)
        for se, ae in ((99938, 106583), (75461, 77246)):
            self.assertIn(f"{se}, {ae}", sources)
        offsets = re.findall(r"Relocate\((0x[0-9A-F]+), (0x[0-9A-F]+)(?:, 0x[0-9A-F]+)?\)", sources)  # A third one is for VR.
        self.assertIn(("0x319", "0x308"), offsets)
        self.assertIn(("0x8E", "0x84"), offsets)
        self.assertIn("end.address() + 9", sources)
        for site in ra.INVENTORY:
            if site.kind in ("release", "window"):
                argument = "detachAll" if site.kind == "release" else "updateObjects"
                for size in site.window:
                    self.assertIn(f"{argument}.address(), 0x{size:X}u", sources)


class ImageTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def image(self, text, **kw):
        body, base = build_pe(text, **kw)
        p = Path(self.dir.name) / "SkyrimSE.exe"
        p.write_bytes(body)
        return ra.load_image(p), base

    def table(self, entries, version=(1, 6, 659, 0)):
        prefix = "version" if version[1] == 5 else "versionlib"
        p = Path(self.dir.name) / f"{prefix}-{'-'.join(map(str, version))}.bin"
        p.write_bytes(encode_v2(sorted(entries), version=version))
        return ra.load_table(p)

    def test_reads_the_product_version_string(self):
        img, _ = self.image(b"\xC3")
        self.assertEqual(img.file_version, (1, 6, 659, 0))  # not the 1.0.0.0 fixed block

    def test_reads_a_single_zipped_executable_without_extracting_it(self):
        body, _ = build_pe(b"\xC3", version=(1, 6, 1179, 0))
        path = Path(self.dir.name) / "Skyrim.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("game/SkyrimSE.exe", body)
        self.assertEqual(ra.load_image(path).file_version, (1, 6, 1179, 0))
        self.assertEqual(list(path.parent.iterdir()), [path])
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("other/SkyrimSE.exe", body)
        with self.assertRaisesRegex(ValueError, "one SkyrimSE.exe"):
            ra.load_image(path)

    def test_call_site_names_its_callee(self):
        render_world, callee = 0x1000, 0x1800
        text = bytearray(b"\x90" * 0x2000)
        text[0x308:0x30D] = call(render_world + 0x308, callee)
        img, _ = self.image(bytes(text), text_rva=0x1000)
        table = self.table([(106583, render_world), (106587, callee)])
        site = next(s for s in ra.INVENTORY if s.name == "Main::RenderWorld deferred call")
        row = ra.check_site(site, table, img, {v: k for k, v in table.offsets.items()})
        self.assertEqual((row["status"], row["callee_id"], row["rva"]), ("ok", 106587, "0x1308"))
        # One byte off and it is no longer a call.
        anchor = next(s for s in ra.INVENTORY if s.name == "Main::RenderWorld anchor call")
        self.assertEqual(ra.check_site(anchor, table, img, {})["status"], "not-a-call")

    def test_wrong_executable_target_is_refused_and_aliases_are_harmless(self):
        text = bytearray(b"\x90" * 0x1000)
        text[0x308:0x30D] = call(0x1308, 0x1800)
        img, _ = self.image(bytes(text))
        site = next(s for s in ra.INVENTORY if s.targets[1] == 106587)
        table = self.table([(106583, 0x1000), (106587, 0x1900), (106609, 0x1800)])
        row = ra.check_site(site, table, img, {0x1800: 106609})
        self.assertEqual((row["status"], row["expected_id"], row["callee_id"]), ("wrong-callee", 106587, 106609))
        del table.offsets[106587]
        self.assertEqual(ra.check_site(site, table, img, {})["status"], "missing-target-id")
        table.offsets[106587] = 0x1800
        self.assertEqual(ra.check_site(site, table, img, {0x1800: 106609})["status"], "ok")

    def test_detach_all_requires_an_exact_release_call_after_the_unique_match(self):
        site = next(s for s in ra.INVENTORY if s.kind == "release")
        table = self.table([(31839, 0x1000), (31633, 0x1800)])
        text = bytearray(b"\x90" * 0x1000)
        text[:len(ra.AE_DETACH_ALL_RELEASE)] = ra.AE_DETACH_ALL_RELEASE
        at = len(ra.AE_DETACH_ALL_RELEASE)
        for target, status in [(None, "not-a-call"), (0x1810, "wrong-callee"), (0x1800, "ok")]:
            if target:
                text[at:at + 5] = call(0x1000 + at, target)
            img, _ = self.image(bytes(text))
            self.assertEqual(ra.check_site(site, table, img, {})["status"], status)

    def test_window_needs_a_unique_match(self):
        text = bytearray(b"\x90" * 0x1000)
        text[0x2A5:0x2A5 + len(ra.AE_UPDATE_OBJECTS_NULL_BRANCH)] = ra.AE_UPDATE_OBJECTS_NULL_BRANCH
        img, _ = self.image(bytes(text))
        table = self.table([(31837, 0x1000)])
        site = next(s for s in ra.INVENTORY if s.name.startswith("BGSTerrainNode::UpdateObjects"))
        self.assertEqual(ra.check_site(site, table, img, {})["match"], "+0x2A5")
        text[0x10:0x10 + len(ra.AE_UPDATE_OBJECTS_NULL_BRANCH)] = ra.AE_UPDATE_OBJECTS_NULL_BRANCH
        img, _ = self.image(bytes(text))
        self.assertEqual(ra.check_site(site, table, img, {})["status"], "pattern-missing")

    def test_se_release_requires_inline_manager_and_pool_sequence(self):
        version = (1, 5, 97, 0)
        table = self.table([(31052, 0x1000)], version)
        site = next(s for s in ra.INVENTORY if s.kind == "release")
        head = ra.SE_DETACH_ALL_RELEASE + b"\x48\x8b\x0d"
        for slot, offset, status in ((0x101000, 0xD0, "ok"), (0x101000, 0xD8, "bad-release-sequence"),
                                     (0x1800, 0xD0, "bad-manager-slot")):
            disp = slot - (0x1000 + len(head) + 4)
            code = head + struct.pack("<i", disp) + b"\x48\x81\xc1" + struct.pack("<I", offset)
            code += call(0x1000 + len(code), 0x1800)
            img, _ = self.image(code.ljust(0x1000, b"\x90"), data=bytes(8), version=version)
            self.assertEqual(ra.check_site(site, table, img, {})["status"], status)

    def test_data_and_getter_ids_cannot_trade_sections(self):
        img, _ = self.image(b"\x90" * 32, data=bytes(8))
        getter = next(s for s in ra.INVENTORY if s.kind == "function")
        data = next(s for s in ra.INVENTORY if s.kind == "data")
        table = self.table([(data.ae, 0x1000), (getter.ae, 0x101000)])
        self.assertEqual(ra.check_site(getter, table, img, {})["status"], "expected-code")
        self.assertEqual(ra.check_site(data, table, img, {})["status"], "expected-data")

    def test_vtable_slot_points_into_code(self):
        rdata = bytearray(0x200)
        base, vt = 0x140000000, 0x101000  # .rdata starts 0x100000 after .text
        struct.pack_into("<Q", rdata, 0x2A * 8, base + 0x1010)
        img, base = self.image(b"\x90" * 0x100, data=bytes(rdata))
        table = self.table([(254680, vt), (106581, 0x1010)])
        site = next(s for s in ra.INVENTORY if s.name.startswith("BSShaderAccumulator"))
        row = ra.check_site(site, table, img, {0x1010: 106581})
        self.assertEqual((row["status"], row["target_id"]), ("ok", 106581))
        table.offsets[106581] = 0x1020
        self.assertEqual(ra.check_site(site, table, img, {})["status"], "wrong-slot")

    def test_bind_does_not_hide_missing_ids_or_erase_passing_checks(self):
        img, _ = self.image(b"\x90" * 0x200, bind=True)
        table = self.table([(77245, 0x1000), (77246, 0x1040)])
        res = ra.audit_image(img, [table])
        self.assertEqual(res["status"], "mismatch")
        rows = {r["site"]: r["status"] for r in res["sites"]}
        self.assertEqual(rows["Renderer::Begin"], "ok")
        self.assertEqual(rows["Renderer::End present call"], "not-a-call")
        self.assertEqual(rows["SetupAndDrawPass"], "missing-id")
        self.assertIn("SetupAndDrawPass", res["failures"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertNotEqual(ra.main(["--addrlib", str(table.path), "--exe", str(img.path)]), 0)

    def test_no_table_for_the_version(self):
        img, _ = self.image(b"\xC3", version=(1, 6, 640, 0))
        self.assertEqual(ra.audit_image(img, [self.table([(1, 0x1000)])])["status"], "no-table")


@unittest.skipUnless(os.environ.get("SNAN_ADDRLIB_DIR"), "set SNAN_ADDRLIB_DIR to a folder of real versionlib-*.bin files")
class RealTablesTest(unittest.TestCase):
    """Every admitted runtime's real table resolves every site. Needs the Address Library files, not the game."""

    def test_admitted_runtimes_resolve_every_site(self):
        tables = {t.version: t for t in ra.find_tables([Path(os.environ["SNAN_ADDRLIB_DIR"])])}
        for version in ((1, 6, 640, 0), (1, 6, 659, 0), (1, 6, 1130, 0),
                        (1, 6, 1170, 0), (1, 6, 1179, 0), (1, 7, 104, 0)):
            self.assertIn(version, tables)
            rows = ra.coverage(tables[version])
            self.assertEqual([r["site"] for r in rows if not r["ok"]], [], version)
            self.assertIn(tables[version].sha256, (ROOT / "src/skse/RuntimeProfiles.h").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
