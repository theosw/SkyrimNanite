#include "Config.h"
#include "EnbExterior.h"
#include "viewer/ExclusionRules.h"
#include <SimpleIni.h>
#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace snan::skse {
EnbFrame EnbFrame::Read(GetParameter parameter, GetState time) {
    static_assert(sizeof(Parameter) == 24);
    constexpr std::uint32_t enbBool = 4;
    Parameter effect{};
    if (!parameter || !parameter("enbseries.ini", "GLOBAL", "UseEffect", &effect) ||
        effect.type != enbBool || effect.size != sizeof(effect.data[0]) || !effect.data[0])
        return {};
    EnbFrame frame;
    frame.active = true;
    if (time) {
        for (unsigned i = 0; i < frame.weights.size(); ++i)
            frame.weights[i] = std::bit_cast<float>(time(12 + i)); // Dawn through night.
    }
    return frame;
}

float Config::DebugPosition(double seconds) const noexcept {
    if (!debugMode) return 0.f;
    if (!debugSplitSweep) return debugSplit;
    // One seven-second round trip, independent of frame rate and the number of passes.
    return static_cast<float>(0.5 - 0.42 * std::cos(std::fmod(seconds, 7.0) * (6.283185307179586 / 7.0)));
}

float NativeGrassSettings::Limit(float maxDistance, unsigned gridLength) const noexcept {
    if (!gridLength || !std::isfinite(start) || !std::isfinite(range) || start < 0.f || range < 0.f)
        return 0.f;
    // A player at the corner of the centre cell can see one extra half-cell on
    // each axis. If even the start of the fade is beyond that corner, stay strict.
    // iGrassCellRadius controls placement, not a circular cutoff in the shader.
    const float corner = std::sqrt(2.f) * (static_cast<float>(gridLength) + 1.f) * 2048.f;
    const float end = start + range;
    return start < corner && end > 0.f && end < maxDistance ? end : 0.f;
}

double NativeGrassSettings::FadeInSeconds() const noexcept {
    return enableFade == 0 || !std::isfinite(fadeInTime) ? 0. : std::clamp<double>(fadeInTime, 0., 3.);
}

void Config::ResolveNativeGrass(const NativeGrassSettings& live, unsigned gridLength) noexcept {
    if (!autoNativeGrassLimit) return;
    nativeGrassLimit = live.Limit(grassMaxDistance, gridLength);
    nativeGrassFadeRange = nativeGrassLimit > 0.f ? live.range : 0.f;
}

std::uint64_t Config::BenchmarkPreset() const noexcept {
    // Explicit, versioned field order. Avoid hashing padding or string pointers.
    const std::uint32_t words[]{
        1u, suppressVanillaObjectLOD, suppressVanillaTreeLOD, suppressObjectLODViaDrawFilter,
        preserveTerrainLOD, trackEnableParents, preserveNativeDepthTies,
        std::bit_cast<std::uint32_t>(errorThresholdPx), std::bit_cast<std::uint32_t>(distantRenderScale),
        enableHiZ, sceneDepthHiZ, repairWaterHorizon, matchImageFog, enableReverseZ, enableWaterReflections,
        debugMode, forceVanillaLODSuppression, geometryPoolMB, streamBudgetMBPerFrame, diskBackedStreaming,
        enableDistantGrass, enableGrassLod, enbLighting, terrainShadows, enableDistantNormals, opaqueDetail,
        enableDirectionalSnow, std::bit_cast<std::uint32_t>(grassMaxDistance), std::bit_cast<std::uint32_t>(nativeGrassLimit),
        enableShadowCascadeBatching, enablePointSpotShadowBatching, shadowBatchIncludeTrees, shadowBatchIncludeAlphaTest,
        syncMainCopies, static_cast<std::uint32_t>(ribbonProbe), captureFrame, captureSceneColor,
        static_cast<std::uint32_t>(captureImageStages), enableDistantFx
    };
    std::uint64_t hash = 14695981039346656037ull;
    for (auto word : words)
        for (unsigned i = 0; i < 4; ++i)
            hash = (hash ^ ((word >> (8 * i)) & 255u)) * 1099511628211ull;
    // Include the upload policy so timing pairs cannot silently mix load paths.
    hash = (hash ^ std::uint64_t(backgroundUpload)) * 1099511628211ull;
    if (prewarmBeforeSuppression) hash = (hash ^ 1u) * 1099511628211ull;
    // Preserve the RC2 preset id for unchanged configurations.
    const unsigned nearFeatures = unsigned(nativeDetail) | (unsigned(landSurface) << 1) |
        (unsigned(distantSunShadows) << 2) | (unsigned(smoothCellHandoff) << 3) |
        (unsigned(wideDetail) << 4) | (unsigned(predictiveStreaming) << 5) | (unsigned(objectHandoff) << 6) |
        (unsigned(shadowOverlap) << 7) | (unsigned(staticLights) << 8) | (unsigned(surfaceMasks) << 9) |
        (unsigned(compactWorkBuffers) << 10) | (unsigned(walkTrace) << 11) |
        (unsigned(doubleTriangleCapacity) << 12) | (unsigned(nativeLighting) << 13) |
        (unsigned(enbShading) << 14) | (unsigned(reuseDistantGrass) << 15) |
        (unsigned(groundShadows) << 16) | (unsigned(softwareRaster) << 17) |
        (unsigned(shadowRangeHandoff) << 18);
    if (softwareRaster && forceSm5Raster) hash = (hash ^ 0x534D3500u) * 1099511628211ull;
    if (softwareRaster && softwareRasterMasked) hash = (hash ^ 0x53574D00u) * 1099511628211ull;
    if (unifiedVisBuffer) hash = (hash ^ 0x55564231u) * 1099511628211ull;
    if (streamedMaterials) {
        hash = (hash ^ 0x534D4154u) * 1099511628211ull;
        hash = (hash ^ materialStreamPoolMB) * 1099511628211ull;
        hash = (hash ^ materialStreamBudgetMBPerFrame) * 1099511628211ull;
    }
    if (gpuBvhCull) {
        hash = (hash ^ 0x42564831u) * 1099511628211ull;
        hash = (hash ^ (0x42564D00u ^ gpuBvhMinClusters)) * 1099511628211ull;
    }
    if (compactStreamingPool) hash = (hash ^ 0x43535031u) * 1099511628211ull;
    if (naniteBitstreamCompression) hash = (hash ^ 0x4E424331u) * 1099511628211ull;
    if (snanV2Format) hash = (hash ^ 0x534E5632u) * 1099511628211ull;
    if (compressedVramPool) {
        hash = (hash ^ 0x4356524Du) * 1099511628211ull;
        hash = (hash ^ decodedCacheMB) * 1099511628211ull;
    }
    if (activeCellWhitelist) {
        hash = (hash ^ 0x4143574Cu) * 1099511628211ull;
        hash = (hash ^ activeCellWhitelistScope) * 1099511628211ull;
        hash = (hash ^ static_cast<std::uint32_t>(activeCellWhitelistAllowEnvMap)) * 1099511628211ull;
        hash = (hash ^ activeCellWhitelistMinRing) * 1099511628211ull;
        if (activeCellWhitelistAllowTwoSided) hash = (hash ^ 0x32534944u) * 1099511628211ull;
        if (activeCellEarlySuppress) hash = (hash ^ 0x4541524Cu) * 1099511628211ull;
        if (activeCellNearShadows) hash = (hash ^ 0x4E454152u) * 1099511628211ull;
    }
    if (naniteShadowLod) hash = (hash ^ 0x4E534C31u) * 1099511628211ull;
    if (naniteShadowSwRaster) hash = (hash ^ 0x4E535732u) * 1099511628211ull;
    if (naniteVsmPageCache) hash = (hash ^ 0x4E565332u) * 1099511628211ull;
    if (multiViewCull) hash = (hash ^ 0x4E4D5633u) * 1099511628211ull;
    if (tightCityExteriorFootprint) hash = (hash ^ 0x54434546u) * 1099511628211ull;
    if (naniteShadowLod || naniteShadowSwRaster || naniteVsmPageCache || multiViewCull)
        hash = (hash ^ std::bit_cast<std::uint32_t>(naniteShadowErrorTexels)) * 1099511628211ull;
    if (nearFeatures) hash = (hash ^ (0x4E440000u | nearFeatures)) * 1099511628211ull;
    if (virtualTerrain) hash = (hash ^ 0x53565432u) * 1099511628211ull;
    if (grassFullDistance != 0.f) hash = (hash ^ std::bit_cast<std::uint32_t>(grassFullDistance)) * 1099511628211ull;
    if (grassBrightness != 1.f) hash = (hash ^ std::bit_cast<std::uint32_t>(grassBrightness)) * 1099511628211ull;
    if (grassSaturation != 1.f || treeBrightness != 1.f || treeSaturation != 1.f) {
        for (float v : {grassSaturation, treeBrightness, treeSaturation})
            hash = (hash ^ std::bit_cast<std::uint32_t>(v)) * 1099511628211ull;
    }
    if (objectBrightness != 1.f || objectSaturation != 1.f) {
        hash = (hash ^ 0x4F424A43u) * 1099511628211ull;
        for (float v : {objectBrightness, objectSaturation})
            hash = (hash ^ std::bit_cast<std::uint32_t>(v)) * 1099511628211ull;
    }
    if (autoNativeGrassLimit)
        hash = (hash ^ 0x47524153u ^ std::bit_cast<std::uint32_t>(nativeGrassFadeRange)) * 1099511628211ull;
    // Legacy presets have full projected snow and no canopy fade.
    if (directionalSnowStrength != 1.f || treeCanopyFadeDistance != 0.f) {
        hash = (hash ^ std::bit_cast<std::uint32_t>(directionalSnowStrength)) * 1099511628211ull;
        hash = (hash ^ std::bit_cast<std::uint32_t>(treeCanopyFadeDistance)) * 1099511628211ull;
    }
    if (halfTextures != HalfTextures::SmallCards) hash = (hash ^ (0x48540000u | std::uint32_t(halfTextures))) * 1099511628211ull;
    if (!treeSway || treeSwayStrength != 1.f || !csSnowCover) {
        const std::uint32_t swayBits = (std::uint32_t(treeSway) | (std::uint32_t(csSnowCover) << 1));
        hash = (hash ^ (0x53574100u | swayBits)) * 1099511628211ull;
        hash = (hash ^ std::bit_cast<std::uint32_t>(treeSwayStrength)) * 1099511628211ull;
    }
    if (treeSwayDisableDistance != 0.f) {
        hash = (hash ^ 0x57504F44u) * 1099511628211ull;
        hash = (hash ^ std::bit_cast<std::uint32_t>(treeSwayDisableDistance)) * 1099511628211ull;
    }
    if (!worldMap) hash = (hash ^ 0x574D4150u) * 1099511628211ull;
    if (debugMode && (debugSplit > 0.f || debugSplitSweep)) {
        for (auto value : {std::bit_cast<std::uint32_t>(debugSplit), std::bit_cast<std::uint32_t>(debugSplitFeatherPx),
                           std::uint32_t(debugSplitSweep)})
            hash = (hash ^ value) * 1099511628211ull;
    }
    return hash;
}

std::optional<ExteriorPreset> ExteriorPreset::Load(const std::filesystem::path& file) {
    CSimpleIniA ini;
    if (ini.LoadFile(file.c_str()) < 0 || !ini.GetBoolValue("GLOBAL", "UseEffect", false))
        return {};
    const bool globalEnv = ini.GetBoolValue("ENVIRONMENT", "IgnoreWeatherSystem", false);
    const bool multiWeather = ini.GetBoolValue("WEATHER", "EnableMultipleWeathers", false);
    if (!globalEnv && !multiWeather)
        return {};

    ExteriorPreset::Shading shading;
    shading.shadows = ini.GetBoolValue("EFFECT", "EnableDetailedShadow", false) ||
                      ini.GetBoolValue("EFFECT", "EnableDistantShadow", false);
    if (ini.GetBoolValue("EFFECT", "EnableAmbientOcclusion", false)) {
        const double amount = ini.GetDoubleValue("SSAO_SSIL", "AOAmount", 1.0) * ini.GetDoubleValue("SSAO_SSIL", "AOIntensity", 1.0);
        shading.occlusion = std::isfinite(amount) ? static_cast<float>(std::clamp(amount, 0.0, 2.0)) : 0.f;
    }
    if (ini.GetBoolValue("EFFECT", "EnableSkylighting", false)) {
        const double least = ini.GetDoubleValue("SKYLIGHTING", "AmbientMinLevelDay", 1.0);
        shading.skyCover = std::isfinite(least) ? static_cast<float>(std::clamp(1.0 - least, 0.0, 0.8)) : 0.f;
    }

    constexpr const char* suffixes[]{"Dawn", "Sunrise", "Day", "Sunset", "Dusk", "Night"};
    const bool directColor = !ini.GetBoolValue("ENVIRONMENT", "DirectLightingColorFilterHDRWeighting", true);
    // ENB applies [ENVIRONMENT] distance fog grading regardless of IBL or Skylighting;
    // only the pre-fog IBL sky fill depends on EnableImageBasedLighting. When
    // FogColorFilterHDRWeighting=true, only FogColorFilterAmount==0 slots are calibrated
    // (non-zero amounts fall back to preserving ENB's native ISSAOCompositeFog pass).
    const bool fogFilterHdrWeight = ini.GetBoolValue("ENVIRONMENT", "FogColorFilterHDRWeighting", true);
    const bool enableIBL = ini.GetBoolValue("EFFECT", "EnableImageBasedLighting", false);
    const bool globalWin = ini.GetBoolValue("WINDOWLIGHT", "IgnoreWeatherSystem", false);

    // Require exactly three finite, normalized comma-separated color components.
    const auto rgb = [](const char* text, std::array<float, 3>& out) {
        if (!text) return false;
        std::string_view s{text};
        auto trim = [&] { while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1); };
        for (std::size_t j = 0; j < out.size(); ++j) {
            trim();
            const auto result = std::from_chars(s.data(), s.data() + s.size(), out[j]);
            if (result.ec != std::errc{} || !(out[j] >= 0.f && out[j] <= 1.f)) return false;
            s.remove_prefix(static_cast<std::size_t>(result.ptr - s.data()));
            trim();
            if (j + 1 < out.size()) {
                if (s.empty() || s.front() != ',') return false;
                s.remove_prefix(1);
            }
        }
        return s.empty();
    };

    const auto readFloat = [](const CSimpleIniA& src, const CSimpleIniA& fallback, const char* section, const char* key) {
        if (const char* v = src.GetValue(section, key))
            return static_cast<float>(src.GetDoubleValue(section, key, -1));
        return static_cast<float>(fallback.GetDoubleValue(section, key, -1));
    };
    const auto readStr = [](const CSimpleIniA& src, const CSimpleIniA& fallback, const char* section, const char* key) {
        if (const char* v = src.GetValue(section, key))
            return v;
        return fallback.GetValue(section, key);
    };

    const auto parseSlots = [&](const CSimpleIniA& envIni, const CSimpleIniA& winIni,
                                bool readWinLight, std::array<ExteriorLighting, 6>& out) -> bool {
        out = {};
        for (std::size_t i = 0; i < out.size(); ++i) {
            const auto readEnv = [&](std::string key) {
                key += suffixes[i];
                return readFloat(envIni, ini, "ENVIRONMENT", key.c_str());
            };
            out[i] = {readEnv("AmbientLightingIntensity"), readEnv("DirectLightingIntensity"),
                      readEnv("FogColorMultiplier"), readEnv("FogCurveMultiplier")};
            auto& light = out[i];
            if (!light.Valid()) return false;
            const auto directFilter = std::string("DirectLightingColorFilter") + suffixes[i];
            if (directColor && readEnv("DirectLightingColorFilterAmount") == 0.f &&
                rgb(readStr(envIni, ini, "ENVIRONMENT", directFilter.c_str()), light.directFilter)) {
                const auto curve = readEnv("DirectLightingCurve");
                const auto desaturate = readEnv("DirectLightingDesaturation");
                if (curve >= .05f && curve <= 4.f && desaturate >= 0.f && desaturate <= 1.f) {
                    // Nonlinear slots keep scalar lighting. Blend to that neutral result
                    // continuously through the transition to avoid a change at the boundary.
                    light.desaturation = curve == 1.f ? desaturate : 0.f;
                    if (curve != 1.f) light.directFilter = {1.f, 1.f, 1.f};
                }
            }
            const auto filter = std::string("FogColorFilter") + suffixes[i];
            if (rgb(readStr(envIni, ini, "ENVIRONMENT", filter.c_str()), light.filter)) {
                const float filterAmt = readEnv("FogColorFilterAmount");
                if (!fogFilterHdrWeight || filterAmt == 0.f) {
                    light.fogAmount = readEnv("FogAmountMultiplier");
                    light.colorCurve = readEnv("FogColorCurve");
                    light.filterAmount = filterAmt;
                    light.enableIBL = enableIBL;
                }
            }
        }
        if (readWinLight) {
            std::array<float, 6> win{};
            bool winValid = true;
            for (std::size_t i = 0; i < out.size(); ++i) {
                const auto key = std::string("Intensity") + suffixes[i];
                win[i] = readFloat(winIni, ini, "WINDOWLIGHT", key.c_str());
                if (!(win[i] >= 0.f && win[i] <= 16.f))
                    winValid = false;
            }
            if (winValid)
                for (std::size_t i = 0; i < out.size(); ++i)
                    out[i].windowLightIntensity = win[i];
        }
        return true;
    };

    ExteriorPreset preset{};
    preset.shading = shading;
    if (!parseSlots(ini, ini, globalWin, preset.slots))
        return {};
    if (globalEnv)
        return preset;

    // Per-weather mode: load enbseries/_weatherlist.ini and its referenced weather presets.
    const auto enbDir = file.parent_path() / L"enbseries";
    CSimpleIniA weatherList;
    if (weatherList.LoadFile((enbDir / L"_weatherlist.ini").c_str()) < 0)
        return {};

    auto trimView = [](std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
            s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
            s.remove_suffix(1);
        return s;
    };
    auto isWeatherSection = [](const char* name) {
        if (!name) return false;
        std::string_view s{name};
        constexpr std::string_view prefix = "weather";
        if (s.size() < prefix.size()) return false;
        for (std::size_t i = 0; i < prefix.size(); ++i)
            if (std::tolower(static_cast<unsigned char>(s[i])) != prefix[i]) return false;
        return true;
    };

    CSimpleIniA::TNamesDepend sections;
    weatherList.GetAllSections(sections);
    std::unordered_map<std::string, std::size_t> fileCache;
    for (const auto& sec : sections) {
        if (!isWeatherSection(sec.pItem)) continue;
        const auto relRaw = trimView(weatherList.GetValue(sec.pItem, "FileName", ""));
        const auto idsRaw = trimView(weatherList.GetValue(sec.pItem, "WeatherIDs", ""));
        if (relRaw.empty() || idsRaw.empty()) continue;

        std::vector<std::uint32_t> ids;
        std::string_view rem = idsRaw;
        while (!rem.empty()) {
            const auto comma = rem.find(',');
            auto tok = trimView(comma == std::string_view::npos ? rem : rem.substr(0, comma));
            rem = comma == std::string_view::npos ? std::string_view{} : rem.substr(comma + 1);
            if (tok.size() >= 2 && tok[0] == '0' && (tok[1] == 'x' || tok[1] == 'X'))
                tok.remove_prefix(2);
            if (tok.empty()) continue;
            std::uint32_t id = 0;
            const auto res = std::from_chars(tok.data(), tok.data() + tok.size(), id, 16);
            if (res.ec == std::errc{} && res.ptr == tok.data() + tok.size() && id != 0)
                ids.push_back(id);
        }
        if (ids.empty()) continue;

        std::string key{relRaw};
        std::replace(key.begin(), key.end(), '\\', '/');
        for (char& ch : key) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

        std::size_t slotIdx = 0;
        if (const auto it = fileCache.find(key); it != fileCache.end()) {
            slotIdx = it->second;
        } else {
            const auto wPath = (enbDir / std::filesystem::path(relRaw)).lexically_normal();
            CSimpleIniA wIni;
            if (wIni.LoadFile(wPath.c_str()) < 0)
                continue;
            std::array<ExteriorLighting, 6> wSlots{};
            if (!parseSlots(wIni, globalWin ? ini : wIni, true, wSlots))
                continue;
            slotIdx = preset.weatherSlots.size();
            preset.weatherSlots.push_back(wSlots);
            fileCache.emplace(std::move(key), slotIdx);
        }
        for (const auto id : ids)
            preset.weatherIndex.try_emplace(id, slotIdx);
    }

    if (preset.weatherIndex.empty())
        return {};
    return preset;
}

std::optional<Hotkey> Hotkey::Parse(std::string_view text) {
    Hotkey h;
    while (!text.empty()) {
        const auto plus = text.find('+');
        std::string part;
        auto token = text.substr(0, plus);
        while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front()))) token.remove_prefix(1);
        while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back()))) token.remove_suffix(1);
        for (const unsigned char c : token) part += static_cast<char>(std::tolower(c));
        text.remove_prefix(plus == text.npos ? text.size() : plus + 1);
        if (plus != text.npos && text.empty()) return {};
        int n = 0;
        if (part == "ctrl" && !h.ctrl) h.ctrl = true;
        else if (part == "shift" && !h.shift) h.shift = true;
        else if (part == "alt" && !h.alt) h.alt = true;
        else if (h.key) return {};
        else if (part.size() == 1 && std::isalnum(static_cast<unsigned char>(part[0])))
            h.key = std::toupper(static_cast<unsigned char>(part[0]));
        else if (part.size() > 1 && part[0] == 'f' &&
                 std::from_chars(part.data() + 1, part.data() + part.size(), n).ptr == part.data() + part.size() && n >= 1 && n <= 24)
            h.key = 0x6F + n; // VK_F1 is 0x70
        else if (part == "home") h.key = 0x24;
        else if (part == "end") h.key = 0x23;
        else if (part == "insert") h.key = 0x2D;
        else if (part == "none" && !h.ctrl && !h.shift && !h.alt && text.empty()) return Hotkey{};
        else return {};
    }
    if (!Supported(h.key)) return {};
    return h;
}
std::string Hotkey::Text() const {
    if (!Supported(key)) return "none";
    std::string s;
    if (ctrl) s += "Ctrl+";
    if (shift) s += "Shift+";
    if (alt) s += "Alt+";
    if (key >= 0x70 && key <= 0x87) return s + "F" + std::to_string(key - 0x6F);
    if (key == 0x24) return s + "Home";
    if (key == 0x23) return s + "End";
    if (key == 0x2D) return s + "Insert";
    return s + static_cast<char>(key);
}

std::string Config::MenuKeys() const {
    std::string text;
    for (const auto& key : {menuKey, compactMenuKey})
        if (key.key) text += (text.empty() ? "" : " or ") + key.Text();
    return text;
}

bool Config::Save(const std::filesystem::path& own, std::span<const Change> changes, bool reset) {
    CSimpleIniA ini;
    if (!reset) (void)ini.LoadFile(own.c_str());
    for (const auto& change : changes)
        if (change.value.empty()) ini.Delete(change.section, change.key);
        else ini.SetValue(change.section, change.key, change.value.c_str());
    std::error_code ec;
    std::filesystem::create_directories(own.parent_path(), ec);
    return ini.SaveFile(own.c_str()) >= 0;
}

static std::shared_ptr<const viewer::ExclusionRules> LoadExclusions(const std::filesystem::path& file,
                                                                 const std::filesystem::path& own) {
    // Only this section is additive. Keep multi-key mode out of the normal last-value-wins settings.
    CSimpleIniA lists(true, true);
    (void)lists.LoadFile(file.c_str());
    (void)lists.LoadFile(CustomIni(file).c_str());
    const auto separate = file.parent_path() / (file.stem().wstring() + L"_Exclude" + file.extension().wstring());
    (void)lists.LoadFile(separate.c_str());
    if (!own.empty()) (void)lists.LoadFile(own.c_str());
    using Rules = viewer::ExclusionRules;
    Rules rules;
    const auto read = [&](const char* key, Rules::Kind kind) {
        CSimpleIniA::TNamesDepend values;
        lists.GetAllValues("Exclusions", key, values);
        for (const auto& value : values) rules.Add(kind, value.pItem);
    };
    read("ExcludeNif", Rules::Kind::Nif);
    read("ExcludeBaseFormID", Rules::Kind::Base);
    read("ExcludeRefFormID", Rules::Kind::Ref);
    read("ExcludeBase", Rules::Kind::Base);
    read("ExcludeRef", Rules::Kind::Ref);
    {
        CSimpleIniA::TNamesDepend treeFlags;
        lists.GetAllValues("Exclusions", "ExcludeTrees", treeFlags);
        treeFlags.sort(CSimpleIniA::Entry::LoadOrder());
        bool excludeTrees = false;
        for (const auto& entry : treeFlags) {
            std::string_view v = entry.pItem ? entry.pItem : "";
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
            v = v.substr(0, v.find_first_of(" \t\r\n;#"));
            std::string low(v);
            for (char& ch : low) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            if (low == "true" || low == "1" || low == "yes" || low == "on") excludeTrees = true;
            else if (low == "false" || low == "0" || low == "no" || low == "off") excludeTrees = false;
        }
        rules.SetExcludeTrees(excludeTrees);
    }
    return rules.Size() ? std::make_shared<const Rules>(std::move(rules)) : nullptr;
}

std::optional<Config> Config::Load(const std::filesystem::path& file, const std::filesystem::path& own,
                                   const Environment& environment) {
    CSimpleIniA ini;
    if (ini.LoadFile(file.c_str()) < 0)
        return {};
    // Later values replace earlier ones.
    (void)ini.LoadFile(CustomIni(file).c_str());
    if (!own.empty()) (void)ini.LoadFile(own.c_str());
    constexpr auto section = "SkyrimNanite";
    const auto on = [](bool yes) { return yes ? "true" : "false"; };
    // The settings of the profiles that were compared with the game at close range.
    const std::pair<const char*, const char*> automatic[]{
        {"DoubleTriangleCapacity", "true"}, {"SceneDepthHiZ", "true"}, {"TerrainShadows", "true"},
        {"PreserveNativeDepthTies", "true"}, {"MatchImageFog", "true"}, {"OpaqueDetail", "2"},
        {"GrassMaxDistance", "47000"}, {"EnableGrassLOD", on(environment.balanced)},
        {"GrassFullDistance", environment.balanced ? "0" : "20000"},
        {"NativeLighting", on(environment.communityShaders && !environment.enb)},
        {"ENBLighting", on(environment.enb)}, {"ENBShading", on(environment.enb)}, {"GroundShadows", on(environment.enb)},
        {"WorldMap", on(!environment.flatWorldMap)},
    };
    for (const auto& [key, value] : automatic) {
        std::string_view written = ini.GetValue(section, key, "");
        std::string text;
        for (const unsigned char ch : written.substr(0, written.find_first_of(" \t;"))) text += static_cast<char>(std::tolower(ch));
        if (text == "auto") ini.SetValue(section, key, value);
    }
    Config c;
    c.exclusions = LoadExclusions(file, own);
    if (const auto key = Hotkey::Parse(ini.GetValue(section, "MenuKey", ""))) c.menuKey = *key;
    if (const auto key = Hotkey::Parse(ini.GetValue(section, "CompactMenuKey", ""))) c.compactMenuKey = *key;
    if (const auto key = Hotkey::Parse(ini.GetValue(section, "ToggleKey", ""))) c.toggleKey = *key;
    // One press must not do two things. The second key for the settings gives way to a key that was there before it.
    if (c.toggleKey == c.menuKey) c.toggleKey = {};
    if (c.compactMenuKey == c.menuKey || c.compactMenuKey == c.toggleKey) c.compactMenuKey = {};
    c.evenGroundNoise = ini.GetBoolValue(section, "EvenGroundNoise", c.evenGroundNoise);
    c.enabled = ini.GetBoolValue(section, "Enabled", c.enabled);
    c.suppressVanillaObjectLOD = ini.GetBoolValue(section, "SuppressVanillaObjectLOD", c.suppressVanillaObjectLOD);
    // An older INI may explicitly suppress tree LOD. Never hide both sources.
    c.suppressVanillaTreeLOD = !c.ExcludesTrees() && ini.GetBoolValue(section, "SuppressVanillaTreeLOD", true);
    c.guardNullObjectLodBlocks = ini.GetBoolValue(section, "GuardNullObjectLodBlocks", c.guardNullObjectLodBlocks);
    c.suppressObjectLODViaDrawFilter =
        ini.GetBoolValue(section, "SuppressObjectLODViaDrawFilter", c.suppressObjectLODViaDrawFilter);
    c.preserveTerrainLOD = ini.GetBoolValue(section, "PreserveTerrainLOD", c.preserveTerrainLOD);
    c.trackEnableParents = ini.GetBoolValue(section, "TrackEnableParents", c.trackEnableParents);
    c.preserveNativeDepthTies = ini.GetBoolValue(section, "PreserveNativeDepthTies", c.preserveNativeDepthTies);
    c.softwareRaster = ini.GetBoolValue(section, "SoftwareRaster", c.softwareRaster);
    c.softwareRasterMasked = ini.GetBoolValue(section, "SoftwareRasterMasked", c.softwareRasterMasked);
    c.forceSm5Raster = ini.GetBoolValue(section, "ForceSM5Raster", c.forceSm5Raster);
    c.unifiedVisBuffer = ini.GetBoolValue(section, "UnifiedVisBuffer", c.unifiedVisBuffer);
    c.streamedMaterials = ini.GetBoolValue(section, "StreamedMaterials", c.streamedMaterials);
    const auto matPoolMB = ini.GetLongValue(section, "MaterialStreamPoolMB", static_cast<long>(c.materialStreamPoolMB));
    if (matPoolMB >= 1 && matPoolMB <= 8192)
        c.materialStreamPoolMB = static_cast<std::uint32_t>(matPoolMB);
    const auto matBudgetMB = ini.GetLongValue(section, "MaterialStreamBudgetMBPerFrame", static_cast<long>(c.materialStreamBudgetMBPerFrame));
    if (matBudgetMB >= 1 && matBudgetMB <= 512)
        c.materialStreamBudgetMBPerFrame = static_cast<std::uint32_t>(matBudgetMB);
    c.gpuBvhCull = ini.GetBoolValue(section, "GpuBvhCull", c.gpuBvhCull);
    const auto bvhMinClusters = ini.GetLongValue(section, "GpuBvhMinClusters", static_cast<long>(c.gpuBvhMinClusters));
    c.gpuBvhMinClusters = static_cast<std::uint32_t>(std::clamp<long>(bvhMinClusters, 0l, 4096l));
    c.compactStreamingPool = ini.GetBoolValue(section, "CompactStreamingPool", c.compactStreamingPool);
    c.naniteBitstreamCompression = ini.GetBoolValue(section, "NaniteBitstreamCompression", c.naniteBitstreamCompression);
    c.snanV2Format = ini.GetBoolValue(section, "SnanV2Format", c.snanV2Format);
    c.compressedVramPool = ini.GetBoolValue(section, "CompressedVramPool", c.compressedVramPool);
    const auto decodedCacheMB = ini.GetLongValue(section, "DecodedCacheMB", static_cast<long>(c.decodedCacheMB));
    c.decodedCacheMB = static_cast<std::uint32_t>(std::clamp<long>(decodedCacheMB, 8, 256));
    c.enableHiZ = ini.GetBoolValue(section, "EnableHiZ", c.enableHiZ);
    c.sceneDepthHiZ = ini.GetBoolValue(section, "SceneDepthHiZ", c.sceneDepthHiZ);
    c.repairWaterHorizon = ini.GetBoolValue(section, "RepairWaterHorizon", c.repairWaterHorizon);
    c.matchImageFog = ini.GetBoolValue(section, "MatchImageFog", c.matchImageFog);
    c.enableReverseZ = ini.GetBoolValue(section, "EnableReverseZ", c.enableReverseZ);
    c.enableWaterReflections = ini.GetBoolValue(section, "EnableWaterReflections", c.enableWaterReflections);
    // Missing key behaves identically to WorldMap=auto so older full INIs still auto-skip FWMF/Paper maps.
    c.worldMap = !environment.flatWorldMap;
    c.worldMap = ini.GetBoolValue(section, "WorldMap", c.worldMap);
    c.hotkeysRequireCtrlShift = ini.GetBoolValue(section, "HotkeysRequireCtrlShift", c.hotkeysRequireCtrlShift);
    c.freezeHandoffOnLoad = ini.GetBoolValue(section, "FreezeHandoffOnLoad", c.freezeHandoffOnLoad);
    c.forceVanillaLODSuppression =
        ini.GetBoolValue(section, "ForceVanillaLODSuppression", c.forceVanillaLODSuppression);
    c.prewarmBeforeSuppression =
        ini.GetBoolValue(section, "PrewarmBeforeSuppression", c.prewarmBeforeSuppression);
    const auto threshold = ini.GetDoubleValue(section, "ErrorThresholdPx", c.errorThresholdPx);
    if (threshold >= std::numeric_limits<float>::min() && threshold <= std::numeric_limits<float>::max())
        c.errorThresholdPx = static_cast<float>(threshold);
    const auto scale = ini.GetDoubleValue(section, "DistantRenderScale", c.distantRenderScale);
    if (scale >= 0.5 && scale <= 1.0)
        c.distantRenderScale = static_cast<float>(scale);
    const auto run = ini.GetLongValue(section, "BenchmarkRun", 0);
    c.benchmarkReferenceOnly = ini.GetBoolValue(section, "BenchmarkReferenceOnly", false);
    c.activeCellStaticNanite = ini.GetBoolValue(section, "ActiveCellStaticNanite", false);
    c.activeCellWhitelistCensus = ini.GetBoolValue(section, "ActiveCellWhitelistCensus", false);
    c.activeCellWhitelist = ini.GetBoolValue(section, "ActiveCellWhitelist", false);
    c.activeCellEarlySuppress = ini.GetBoolValue(section, "ActiveCellEarlySuppress", false);
    c.activeCellNearShadows = ini.GetBoolValue(section, "ActiveCellNearShadows", false);
    const auto wlScope = ini.GetLongValue(section, "ActiveCellWhitelistScope", static_cast<long>(c.activeCellWhitelistScope));
    if (wlScope >= 1 && wlScope <= 2)
        c.activeCellWhitelistScope = static_cast<std::uint32_t>(wlScope);
    c.activeCellWhitelistAllowEnvMap = ini.GetBoolValue(section, "ActiveCellWhitelistAllowEnvMap", c.activeCellWhitelistAllowEnvMap);
    c.activeCellWhitelistAllowTwoSided = ini.GetBoolValue(section, "ActiveCellWhitelistAllowTwoSided", c.activeCellWhitelistAllowTwoSided);
    const auto wlRing = ini.GetLongValue(section, "ActiveCellWhitelistMinRing", static_cast<long>(c.activeCellWhitelistMinRing));
    if (wlRing >= 0 && wlRing <= 2)
        c.activeCellWhitelistMinRing = static_cast<std::uint32_t>(wlRing);
    const auto traversal = ini.GetLongValue(section, "TraversalRun", 0);
    if (traversal > 0 && run <= 0) c.traversalRun = static_cast<std::uint32_t>(traversal);
    const auto capture = ini.GetLongValue(section, "CaptureFrame", 0);
    c.captureSceneColor = ini.GetBoolValue(section, "CaptureSceneColor", c.captureSceneColor);
    const auto trace = ini.GetLongValue(section, "CaptureImageStages", 0);
    if (trace == 1 || trace == 2)
        c.captureImageStages = static_cast<ImageTraceMode>(trace);
    if (capture > 0)
        c.captureFrame = static_cast<std::uint32_t>(capture);
    if (run > 0)
        c.benchmarkRun = static_cast<std::uint32_t>(run);
    const auto poolMB = ini.GetLongValue(section, "GeometryPoolMB", static_cast<long>(c.geometryPoolMB));
    if (poolMB >= 0 && poolMB <= 16384)
        c.geometryPoolMB = static_cast<std::uint32_t>(poolMB);
    const auto streamMB = ini.GetLongValue(section, "StreamBudgetMBPerFrame", static_cast<long>(c.streamBudgetMBPerFrame));
    if (streamMB >= 1 && streamMB <= 1024)
        c.streamBudgetMBPerFrame = static_cast<std::uint32_t>(streamMB);
    c.diskBackedStreaming = ini.GetBoolValue(section, "DiskBackedStreaming", c.diskBackedStreaming);
    c.backgroundUpload = ini.GetBoolValue(section, "BackgroundUpload", c.backgroundUpload);
    c.enableDistantNormals = ini.GetBoolValue(section, "EnableDistantNormals", c.enableDistantNormals);
    c.enableDistantFx = ini.GetBoolValue(section, "EnableDistantFX", c.enableDistantFx);
    const auto detail = ini.GetLongValue(section, "OpaqueDetail", 0);
    if (detail >= 0 && detail <= 2)
        c.opaqueDetail = static_cast<std::uint32_t>(detail);
    const auto half = ini.GetLongValue(section, "HalfSizeTextures", 0);
    if (half >= 0 && half <= 2)
        c.halfTextures = static_cast<Config::HalfTextures>(half);
    c.enableDirectionalSnow = ini.GetBoolValue(section, "EnableDirectionalSnow", c.enableDirectionalSnow);
    const auto snowStrength = ini.GetDoubleValue(section, "DirectionalSnowStrength", c.directionalSnowStrength);
    if (snowStrength >= 0.0 && snowStrength <= 1.0)
        c.directionalSnowStrength = static_cast<float>(snowStrength);
    const auto fadeDistance = ini.GetDoubleValue(section, "TreeCanopyFadeDistance", c.treeCanopyFadeDistance);
    if (fadeDistance >= 1.0 && fadeDistance <= 200000.0)
        c.treeCanopyFadeDistance = static_cast<float>(fadeDistance);
    c.treeSway = ini.GetBoolValue(section, "TreeSway", c.treeSway);
    const auto swayStrength = ini.GetDoubleValue(section, "TreeSwayStrength", c.treeSwayStrength);
    if (std::isfinite(swayStrength) && swayStrength >= 0.0 && swayStrength <= 3.0)
        c.treeSwayStrength = static_cast<float>(swayStrength);
    const auto swayDisableDist = ini.GetDoubleValue(section, "TreeSwayDisableDistance", c.treeSwayDisableDistance);
    if (std::isfinite(swayDisableDist) && swayDisableDist >= 0.0 && swayDisableDist <= 200000.0)
        c.treeSwayDisableDistance = static_cast<float>(swayDisableDist);
    c.csSnowCover = ini.GetBoolValue(section, "CSSnowCover", c.csSnowCover);
    c.enableDistantGrass = ini.GetBoolValue(section, "EnableDistantGrass", c.enableDistantGrass);
    c.enableGrassLod = ini.GetBoolValue(section, "EnableGrassLOD", c.enableGrassLod);
    c.enbLighting = ini.GetBoolValue(section, "ENBLighting", c.enbLighting);
    c.enbShading = ini.GetBoolValue(section, "ENBShading", c.enbShading);
    c.nativeDetail = ini.GetBoolValue(section, "NativeDetail", c.nativeDetail);
    c.wideDetail = ini.GetBoolValue(section, "WideDetail", c.wideDetail);
    c.predictiveStreaming = ini.GetBoolValue(section, "PredictiveStreaming", c.predictiveStreaming);
    c.landSurface = ini.GetBoolValue(section, "LandSurface", c.landSurface);
    c.virtualTerrain = ini.GetBoolValue(section, "VirtualTerrain", c.virtualTerrain);
    c.distantSunShadows = ini.GetBoolValue(section, "DistantSunShadows", c.distantSunShadows);
    c.groundShadows = ini.GetBoolValue(section, "GroundShadows", c.groundShadows);
    // A saved per-player override can outlive the renderer that exposed it.
    c.ApplyEnbAvailability(environment.enb);
    c.smoothCellHandoff = ini.GetBoolValue(section, "SmoothCellHandoff", c.smoothCellHandoff);
    c.nativeLighting = ini.GetBoolValue(section, "NativeLighting", c.nativeLighting);
    c.shadowOverlap = ini.GetBoolValue(section, "ShadowOverlap", c.shadowOverlap);
    c.staticLights = ini.GetBoolValue(section, "StaticLights", c.staticLights);
    c.surfaceMasks = ini.GetBoolValue(section, "SurfaceMasks", c.surfaceMasks);
    c.doubleTriangleCapacity = ini.GetBoolValue(section, "DoubleTriangleCapacity", c.doubleTriangleCapacity);
    c.compactWorkBuffers = c.doubleTriangleCapacity || ini.GetBoolValue(section, "CompactWorkBuffers", c.compactWorkBuffers);
    c.walkTrace = ini.GetBoolValue(section, "WalkTrace", c.walkTrace);
    c.objectHandoff = ini.GetBoolValue(section, "ObjectHandoff", c.objectHandoff);
    c.shadowRangeHandoff = ini.GetBoolValue(section, "ShadowRangeHandoff", c.shadowRangeHandoff);
    c.seasons = ini.GetBoolValue(section, "Seasons", c.seasons);
    c.terrainShadows = ini.GetBoolValue(section, "TerrainShadows", c.terrainShadows);
    c.reuseDistantGrass = ini.GetBoolValue(section, "ReuseDistantGrass", c.reuseDistantGrass);
    c.enableShadowCascadeBatching =
        ini.GetBoolValue(section, "EnableShadowCascadeBatching", c.enableShadowCascadeBatching);
    c.enablePointSpotShadowBatching =
        ini.GetBoolValue(section, "EnablePointSpotShadowBatching", c.enablePointSpotShadowBatching);
    c.shadowBatchIncludeTrees = ini.GetBoolValue(section, "ShadowBatchIncludeTrees", c.shadowBatchIncludeTrees);
    c.shadowBatchIncludeAlphaTest =
        ini.GetBoolValue(section, "ShadowBatchIncludeAlphaTest", c.shadowBatchIncludeAlphaTest);
    c.naniteShadowLod = ini.GetBoolValue(section, "NaniteShadowLod", c.naniteShadowLod);
    const auto shadowErr = ini.GetDoubleValue(section, "NaniteShadowErrorTexels", c.naniteShadowErrorTexels);
    if (std::isfinite(shadowErr))
        c.naniteShadowErrorTexels = static_cast<float>(std::clamp(shadowErr, 0.25, 8.0));
    c.naniteShadowSwRaster = ini.GetBoolValue(section, "NaniteShadowSwRaster", c.naniteShadowSwRaster);
    c.naniteVsmPageCache = ini.GetBoolValue(section, "NaniteVsmPageCache", c.naniteVsmPageCache);
    c.multiViewCull = ini.GetBoolValue(section, "MultiViewCull", c.multiViewCull);
    c.tightCityExteriorFootprint =
        ini.GetBoolValue(section, "TightCityExteriorFootprint", c.tightCityExteriorFootprint);
    c.syncMainCopies = ini.GetBoolValue(section, "SyncMainCopies", c.syncMainCopies);
    const auto probe = ini.GetLongValue(section, "RibbonProbe", 0);
    if (probe > 0 && probe <= static_cast<long>(RibbonProbe::HideNamed)) {
        c.ribbonProbe = static_cast<RibbonProbe>(probe);
        if (c.ribbonProbe == RibbonProbe::HideNamed) {
            c.ribbonProbeGeometry = ini.GetValue(section, "RibbonProbeGeometry", "");
            if (c.ribbonProbeGeometry.empty())
                c.ribbonProbe = RibbonProbe::Off;
        }
    }
    const auto grassDistance = ini.GetDoubleValue(section, "GrassMaxDistance", c.grassMaxDistance);
    if (std::isfinite(grassDistance) && grassDistance >= 1024.0 && grassDistance <= 200000.0)
        c.grassMaxDistance = static_cast<float>(grassDistance);
    const auto brightness = ini.GetDoubleValue(section, "GrassBrightness", c.grassBrightness);
    if (std::isfinite(brightness) && brightness >= 0.25 && brightness <= 2.0)
        c.grassBrightness = static_cast<float>(brightness);
    const auto grassSat = ini.GetDoubleValue(section, "GrassSaturation", c.grassSaturation);
    if (std::isfinite(grassSat) && grassSat >= 0.0 && grassSat <= 2.0)
        c.grassSaturation = static_cast<float>(grassSat);
    const auto treeBright = ini.GetDoubleValue(section, "TreeBrightness", c.treeBrightness);
    if (std::isfinite(treeBright) && treeBright >= 0.25 && treeBright <= 2.0)
        c.treeBrightness = static_cast<float>(treeBright);
    const auto treeSat = ini.GetDoubleValue(section, "TreeSaturation", c.treeSaturation);
    if (std::isfinite(treeSat) && treeSat >= 0.0 && treeSat <= 2.0)
        c.treeSaturation = static_cast<float>(treeSat);
    const auto objectBright = ini.GetDoubleValue(section, "ObjectBrightness", c.objectBrightness);
    if (std::isfinite(objectBright) && objectBright >= 0.25 && objectBright <= 2.0)
        c.objectBrightness = static_cast<float>(objectBright);
    const auto objectSat = ini.GetDoubleValue(section, "ObjectSaturation", c.objectSaturation);
    if (std::isfinite(objectSat) && objectSat >= 0.0 && objectSat <= 2.0)
        c.objectSaturation = static_cast<float>(objectSat);
    // Resolve "auto" on the frame thread, after grass plugins have applied their overrides.
    // Invalid explicit entries retain the old, strict behaviour.
    std::string_view limit = ini.GetValue(section, "NativeGrassLimit", "auto");
    limit = limit.substr(0, limit.find(';'));
    while (!limit.empty() && (limit.back() == ' ' || limit.back() == '\t')) limit.remove_suffix(1);
    c.autoNativeGrassLimit = std::ranges::equal(limit, std::string_view{"auto"},
        [](unsigned char a, char b) { return std::tolower(a) == b; });
    if (!c.autoNativeGrassLimit) {
        float value{};
        const auto end = limit.data() + limit.size();
        const auto parsed = std::from_chars(limit.data(), end, value);
        if (parsed.ec == std::errc{} && parsed.ptr == end && value > 0.f && value < c.grassMaxDistance)
            c.nativeGrassLimit = value;
    }
    const auto groundFade = ini.GetDoubleValue(section, "GroundFadeSeconds", c.groundFadeSeconds);
    if (std::isfinite(groundFade)) c.groundFadeSeconds = static_cast<float>(std::clamp(groundFade, 0.0, 30.0));
    const auto fullDistance = ini.GetDoubleValue(section, "GrassFullDistance", 0.0);
    if (std::isfinite(fullDistance) && fullDistance >= 1024.0 && fullDistance <= 200000.0)
        c.grassFullDistance = static_cast<float>(fullDistance);
    const auto mode = ini.GetLongValue(section, "DebugMode", c.debugMode);
    if (mode >= 0 && static_cast<unsigned long>(mode) < debugModeCount)
        c.debugMode = static_cast<std::uint32_t>(mode);
    const auto bounded = [&](const char* key, double maximum) {
        const double value = ini.GetDoubleValue(section, key, 0.0);
        return std::isfinite(value) ? static_cast<float>(std::clamp(value, 0.0, maximum)) : 0.f;
    };
    c.debugSplit = bounded("DebugSplit", 1.0);
    c.debugSplitFeatherPx = bounded("DebugSplitFeatherPx", 400.0);
    c.debugSplitSweep = ini.GetBoolValue(section, "DebugSplitSweep", false);
    return c;
}

bool Config::ExcludesTrees() const noexcept {
    return exclusions && exclusions->ExcludeTrees();
}

std::uint32_t Config::LodFilter(bool active, std::uint32_t objectsBit, std::uint32_t treesBit) const noexcept {
    if (!active) return 0;
    return (suppressVanillaObjectLOD ? objectsBit : 0u) | (suppressVanillaTreeLOD && !ExcludesTrees() ? treesBit : 0u);
}

bool Config::DrawFilterReady(std::uint32_t filter, std::uint32_t objectsBit, std::uint32_t treesBit) const noexcept {
    return ExcludesTrees() ? (filter & objectsBit) != 0 : filter == (objectsBit | treesBit);
}

static std::string NgioOverlapWarning(int dyndolodMode, bool extendDistance) {
    if (dyndolodMode == 2)
        return "NGIO DynDOLOD-Grass-Mode=2 draws grass past active cells and can overlap SkyrimNanite. "
               "Set DynDOLOD-Grass-Mode=1 in NGIO, or turn Distant grass off.";
    if (dyndolodMode == 0 && extendDistance)
        return "NGIO Extend-grass-distance=true draws grass past active cells and can overlap SkyrimNanite. "
               "Set DynDOLOD-Grass-Mode=1 in NGIO, or turn Distant grass off.";
    return {};
}

// NGIO-NG uses SimpleIni on GrassControl.ini. Keep the older sectionless format separate.
std::string DetectNgioNgOverlap(std::string_view text) {
    CSimpleIniA ini;
    ini.SetUnicode();
    ini.SetMultiLine();
    if (text.empty() || text.contains('\0') || ini.LoadData(text.data(), text.size()) < 0) return {};
    const auto mode = static_cast<int>(ini.GetLongValue("GrassConfig", "DynDOLOD-Grass-Mode", 0));
    const bool extend = ini.GetBoolValue("GrassConfig", "Extend-grass-distance", false);
    return NgioOverlapWarning(mode == 1 || mode == 2 ? mode : 0, extend);
}

std::string DetectNgioExtendedGrassOverlap(std::string_view text) {
    auto trim = [](std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
            s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
            s.remove_suffix(1);
        return s;
    };
    auto normalizeKey = [](std::string_view k) {
        std::string out;
        out.reserve(k.size());
        for (unsigned char c : k) {
            if (c == '-' || c == '_' || c == ' ' || c == '\t') continue;
            out.push_back(static_cast<char>(std::tolower(c)));
        }
        return out;
    };
    auto parseBool = [](std::string_view v) -> std::optional<bool> {
        std::string s;
        for (unsigned char c : v) {
            if (c == '"' || c == '\'' || c == ' ' || c == '\t') continue;
            s.push_back(static_cast<char>(std::tolower(c)));
        }
        if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
        if (s == "false" || s == "0" || s == "no" || s == "off") return false;
        return std::nullopt;
    };
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF)
        text.remove_prefix(3);

    int dyndolodMode = 0;
    bool extendDistance = false;
    while (!text.empty()) {
        const auto nl = text.find('\n');
        auto line = trim(nl == text.npos ? text : text.substr(0, nl));
        text = nl == text.npos ? std::string_view{} : text.substr(nl + 1);
        if (line.empty() || line.front() == ';' || line.front() == '#' || line.front() == '[') continue;
        if (const auto comment = line.find_first_of(";#"); comment != line.npos) line = trim(line.substr(0, comment));
        const auto eq = line.find('=');
        if (eq == line.npos) continue;
        const auto key = normalizeKey(trim(line.substr(0, eq)));
        const auto val = trim(line.substr(eq + 1));
        if (key == "dyndolodgrassmode") {
            int parsed = 0;
            const auto res = std::from_chars(val.data(), val.data() + val.size(), parsed);
            if (res.ec == std::errc{}) dyndolodMode = parsed;
        } else if (key == "extendgrassdistance") {
            if (const auto b = parseBool(val)) extendDistance = *b;
        }
    }
    return NgioOverlapWarning(dyndolodMode, extendDistance);
}
} // namespace snan::skse
