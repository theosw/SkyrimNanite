#pragma once
#include "pipeline/BinaryFile.h"
#include "pipeline/WorldCooker.h"

namespace snan::test
{
inline void WriteTestWorldManifest(const std::filesystem::path& path, const snan::pipeline::WorldCookManifest& manifest)
{
    snan::pipeline::io::Writer w(path);
    w.number(0x4E414D53u); // SMAN
    w.number(1u);
    w.number(static_cast<std::uint32_t>(manifest.meshes.size()));
    auto writePaths = [&](const std::vector<std::string>& paths) {
        w.number(static_cast<std::uint32_t>(paths.size()));
        for (const auto& p : paths) w.string(p);
    };
    for (const auto& m : manifest.meshes) {
        w.number(static_cast<std::uint32_t>(m.status));
        w.number(m.sourceHash);
        w.number(m.recipe);
        w.number(m.totalTris);
        w.number(m.diskBytes);
        w.number(m.submeshCount);
        w.number(m.clusterCount);
        w.string(m.snanRelPath);
        w.string(m.error);
        writePaths(m.diffusePaths);
        writePaths(m.normalPaths);
    }
    w.finish();
}
}
