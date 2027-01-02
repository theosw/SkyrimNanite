#include "viewer/D3D11NaniteRenderer.h"

#include "viewer/CommunityLightingSettings.h"
#include <winrt/Windows.Data.Json.h>
#include <winrt/Windows.Foundation.Collections.h>
#pragma comment(lib, "windowsapp.lib")

#include <algorithm>
#include <cmath>
#include <d3dcompiler.h>
#include <d3d11shader.h>
#include <charconv>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <utility>

namespace snan::viewer
{
    using namespace DirectX;

    void DeferredPassOwnership::ObservePostPostLoad(HMODULE renderer, HMODULE owner)
    {
        confirmedRenderer_ = renderer == owner ? renderer : nullptr;
    }

    bool DeferredPassOwnership::OwnsCall(const DeferredCalls& c) const
    {
        if (!c.renderer || !c.site) return false;
        if (c.site == c.renderer) return true;
        if (c.site == c.game || c.site == c.self) return false;
        // Another mod is in front. The anchor still shows that the renderer is behind it.
        return c.anchor == c.renderer || (c.sitePlugin && c.renderer == confirmedRenderer_);
    }

    bool DeferredPassOwnership::Dormant(const DeferredCalls& c)
    {
        return c.renderer && c.game && c.site == c.game && c.anchor == c.game;
    }

    namespace
    {
        std::optional<std::vector<char>> ReadFile(const std::filesystem::path& path)
        {
            std::ifstream in(path, std::ios::binary);
            if (!in) return {};
            return std::vector<char>{std::istreambuf_iterator<char>(in), {}};
        }

        using namespace winrt::Windows::Data::Json;

        JsonObject ParseSettings(std::string_view text)
        {
            JsonObject result{nullptr};
            if (text.starts_with("\xEF\xBB\xBF")) text.remove_prefix(3);
            // Do not cache a factory across RoUninitialize on a short-lived worker.
            const auto parser = winrt::get_activation_factory<IJsonObjectStatics>(winrt::name_of<JsonObject>());
            if (!text.empty() && parser.TryParse(winrt::to_hstring(text), result)) return result;
            return nullptr;
        }

        std::optional<bool> AcesFlag(const JsonObject& object)
        {
            if (!object) return {};
            const auto value = object.TryLookup(L"enableACEScg");
            if (!value) return {};
            if (value.ValueType() == JsonValueType::Boolean) return value.GetBoolean();
            if (value.ValueType() == JsonValueType::Number) {
                const auto number = value.GetNumber();
                if (number == 0 || number == 1) return number == 1;
            }
            return {};
        }

        void ApplyBaseline(const std::filesystem::path& directory, bool& resolved)
        {
            namespace fs = std::filesystem;
            std::vector<fs::path> files;
            std::error_code ec;
            for (fs::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
                const auto name = it->path().filename().wstring();
                constexpr std::wstring_view suffix = L"LinearLighting.json";
                if (name.size() < suffix.size()) continue;
                const auto offset = name.size() - suffix.size();
                if ((offset == 0 || name[offset - 1] == L'_') &&
                    _wcsicmp(name.c_str() + offset, suffix.data()) == 0 && it->is_regular_file(ec))
                    files.push_back(it->path());
            }
            std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
                return _wcsicmp(a.c_str(), b.c_str()) < 0;
            });
            for (const auto& file : files) {
                try {
                    const auto bytes = ReadFile(file);
                    if (!bytes || bytes->empty()) continue;
                    const auto root = ParseSettings({bytes->data(), bytes->size()});
                    if (!root) continue;
                    const auto metadata = root.GetNamedObject(L"_metadata", nullptr);
                    if (metadata && !metadata.GetNamedBoolean(L"enabled", true)) continue;
                    const auto lighting = root.GetNamedObject(L"Linear Lighting", root);
                    if (const auto flag = AcesFlag(lighting)) resolved = *flag;
                } catch (const winrt::hresult_error&) {
                    // A bad preset must not suppress later files or the user override.
                } catch (const std::ios_base::failure&) {}
            }
        }

        // CS addresses all nested includes from Data/Shaders. Only our own surface
        // description comes from the plugin. Keep the source buffers alive until
        // D3DCompile returns, including across nested includes.
        class CommunityIncludes final : public ID3DInclude
        {
        public:
            std::filesystem::path host, plugin;
            std::vector<std::vector<char>> files;

            HRESULT STDMETHODCALLTYPE Open(D3D_INCLUDE_TYPE, LPCSTR name, LPCVOID, LPCVOID* data, UINT* size) override
            {
                try {
                    const std::filesystem::path path(name);
                    if (path.has_root_path() || std::find(path.begin(), path.end(), std::filesystem::path("..")) != path.end()) return E_INVALIDARG;
                    auto file = ReadFile((path == "NativeSurface.hlsli" ? plugin : host) / path);
                    if (!file || file->size() > UINT_MAX) return E_FAIL;
                    // FXC reports X4000 on the forced early return in Bottled 2.0.1's
                    // SampleAtmosphereLightTr. Let FXC select the branch strategy
                    // for just that guard in our private copy of the include.
                    if (path == "PhysicalSky/Common.hlsli") {
                        constexpr std::string_view guard =
                            "[branch] if (visibility <= 0.0 || radius < SharedData::physSkyData.rPlanet) return 0.0;";
                        const auto pos = std::string_view(file->data(), file->size()).find(guard);
                        if (pos != std::string_view::npos) std::fill_n(file->data() + pos, 8, ' ');
                    }
                    const auto& bytes = files.emplace_back(std::move(*file));
                    *data = bytes.data();
                    *size = static_cast<UINT>(bytes.size());
                    return S_OK;
                } catch (...) { return E_FAIL; }
            }

            HRESULT STDMETHODCALLTYPE Close(LPCVOID) override { return S_OK; }
        };
    }

    bool ResolveACEScg(std::string_view settings, const std::filesystem::path& communityShaders)
    {
        // Both the render thread and the diagnostics worker can call this with or without COM initialized.
        struct Apartment {
            HRESULT result = RoInitialize(RO_INIT_MULTITHREADED);
            ~Apartment() { if (SUCCEEDED(result)) RoUninitialize(); }
        } apartment;
        bool resolved = false;
        try {
            const auto user = ParseSettings(settings);
            if (!user) return false;
            // An explicit false is just as authoritative as true.
            if (const auto flag = AcesFlag(user.GetNamedObject(L"Linear Lighting", nullptr))) return *flag;
            const auto presets = user.GetNamedObject(L"Presets", nullptr);
            if (!presets || communityShaders.empty()) return false;
            const auto packs = presets.GetNamedArray(L"baselinePackIds", nullptr);
            if (!packs) return false;
            for (const auto& pack : packs) {
                if (pack.ValueType() != JsonValueType::String) continue;
                const auto id = pack.GetString();
                const std::wstring_view name(id);
                if (name.empty() || name == L"." || name == L".." || name.find_first_of(L"/\\:") != name.npos ||
                    name.contains(L'\0')) continue;
                ApplyBaseline(communityShaders / "Presets" / name / "Baseline", resolved);
            }
        } catch (const winrt::hresult_error&) {}
        return resolved;
    }

    std::optional<std::vector<char>> CompileCommunityLighting(const std::filesystem::path& directory,
        const std::filesystem::path& host, UINT& mipBiasIndex, std::string* error, std::string* warnings,
        bool* outSnowCover, bool virtualTerrain, bool* usesPages, bool stereo)
    {
        if (outSnowCover) *outSnowCover = false;
        if (usesPages) *usesPages = false;
        auto fail = [&](std::string message) -> std::optional<std::vector<char>> {
            if (error) *error = std::move(message);
            return {};
        };
        CommunityIncludes includes;
        includes.host = host;
        includes.plugin = directory / "Shaders";
        const auto source = ReadFile(includes.plugin / "CommunityLighting.hlsl");
        const auto shared = ReadFile(host / "Common/SharedData.hlsli");
        if (!source || !shared) return fail("missing CommunityLighting.hlsl or installed SharedData.hlsli");

        const auto communityShaders = directory.parent_path() / "CommunityShaders";
        const auto settings = ReadFile(communityShaders / "SettingsUser.json");
        const std::string_view json = settings ? std::string_view(settings->data(), settings->size()) : std::string_view{};
        auto flag = [&](std::string_view section, std::string_view name) {
            const auto start = json.find(section);
            if (start == json.npos) return false;
            const auto object = json.substr(start, json.find('}', start) - start);
            const auto key = object.find(std::format("\"{}\"", name));
            if (key == object.npos) return false;
            const auto colon = object.find(':', key);
            if (colon == object.npos) return false;
            const auto value = object.find_first_not_of(" \t\r\n", colon + 1);
            return value != object.npos && (object.substr(value).starts_with("true") || object[value] == '1');
        };
        auto enabled = [&](const char* name) { return !flag("\"Disable at Boot\"", name); };
        std::vector<D3D_SHADER_MACRO> macros{{"PSHADER", "1"}, {"DEFERRED", "1"}};
        if (stereo) macros.push_back({"VR", "1"});
        auto feature = [&](const char* key, const char* define, const char* file) -> bool {
            std::error_code ec;
            if ((!*key || enabled(key)) && std::filesystem::is_regular_file(host / file, ec)) {
                macros.push_back({define, "1"});
                return true;
            }
            return false;
        };
        const bool ibl = feature("ImageBasedLighting", "IBL", "IBL/IBL.hlsli");
        const bool terrainShadows = feature("TerrainShadows", "TERRAIN_SHADOWS", "TerrainShadows/TerrainShadows.hlsli");
        const bool cloudShadows = feature("CloudShadows", "CLOUD_SHADOWS", "CloudShadows/CloudShadows.hlsli");
        feature("PhysicalSky", "PHYSICAL_SKY", "PhysicalSky/Common.hlsli");
        feature("ExponentialHeightFog", "EXP_HEIGHT_FOG", "ExponentialHeightFog/ExponentialHeightFog.hlsli");
        // Older CS evaluates linear lighting dynamically in Color.hlsli.
        // CS 2.x can change its post-processing pipeline after startup. Compile
        // the available conversions and let b5 select the active one per frame.
        const std::string_view layout(shared->data(), shared->size());
        if (virtualTerrain) {
            macros.push_back({"SNAN_VIRTUAL_TERRAIN", "1"});
            // The landscape channel was introduced after 1.9. Probe the installed interface
            // independently of the color pipeline so backports keep their own layout.
            if (const auto gbuffer = ReadFile(host / "Common/GBuffer.hlsli");
                gbuffer && std::string_view(gbuffer->data(), gbuffer->size()).contains("float LandscapeMask ="))
                macros.push_back({"SNAN_LANDSCAPE_MASK", "1"});
            if (layout.contains("float LODTerrainGamma;") && layout.contains("float LODTerrainBrightness;") &&
                layout.contains("LODBlendingSettings lodBlendingSettings;"))
                feature("LODBlending", "SNAN_TERRAIN_LOD_BLEND", "Features/LODBlending.ini");
        }
        // Open Shaders has a ColorManagement.hlsli too, but only as a thin adapter. Its Color.hlsli holds the
        // conversions and defines ENABLE_LL itself, as a host setting that can change at any time.
        const auto color = ReadFile(host / "Common/Color.hlsli");
        const std::string_view colorApi = color ? std::string_view(color->data(), color->size()) : std::string_view{};
        const auto colorMgmt = ReadFile(host / "Common/ColorManagement.hlsli");
        const std::string_view colorMgmtApi =
            colorMgmt ? std::string_view(colorMgmt->data(), colorMgmt->size()) : std::string_view{};
        const auto shadow = ReadFile(host / "Common/ShadowSampling.hlsli");
        const std::string_view shadowApi = shadow ? std::string_view(shadow->data(), shadow->size()) : std::string_view{};
        const auto isIdent = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        };
        const auto hasCall = [&](std::string_view text, std::string_view name) {
            for (std::size_t pos = text.find(name); pos != text.npos; pos = text.find(name, pos + 1)) {
                const auto after = pos + name.size();
                if ((pos == 0 || !isIdent(text[pos - 1])) && after < text.size() && text[after] == '(')
                    return true;
            }
            return false;
        };
        const auto hasColorSymbol = [&](std::string_view sym) {
            return hasCall(colorApi, sym) || hasCall(colorMgmtApi, sym) || hasCall(layout, sym);
        };
        const auto hasShadowSymbol = [&](std::string_view sym) { return hasCall(shadowApi, sym) || hasCall(layout, sym); };
        const auto hasFourArgWorldShadow = [](std::string_view text) {
            for (std::size_t pos = text.find("GetWorldShadow("); pos != text.npos;
                 pos = text.find("GetWorldShadow(", pos + 15)) {
                const auto open = pos + 14;
                const auto close = text.find(')', open);
                if (close == text.npos) break;
                const auto params = text.substr(open + 1, close - open - 1);
                if (std::count(params.begin(), params.end(), ',') != 3) continue;
                // CS 1.0.0 signature: GetWorldShadow(float3 positionWS, float depth, float3 offset, uint eyeIndex).
                // Require a scalar float second parameter so future vector/out overloads cannot falsely match.
                const auto firstComma = params.find(',');
                const auto secondComma = params.find(',', firstComma + 1);
                const auto secondParam = params.substr(firstComma + 1, secondComma - firstComma - 1);
                if (secondParam.contains("float") && !secondParam.contains("float2") &&
                    !secondParam.contains("float3") && !secondParam.contains("float4"))
                    return true;
            }
            return false;
        };
        const bool dynamicLinear = colorApi.contains("float3 DiffuseToWorking(");
        if (dynamicLinear) macros.push_back({"SNAN_DYNAMIC_LL", "1"});
        // Open Shaders' TREE_ANIM can flip the ambient normal independently of sunlight.
        // Some CS forks also declare this setting, and older host layouts may omit it.
        if (dynamicLinear && layout.contains("FoliageLightingSettings foliageLightingSettings;") &&
            layout.contains("uint EnableFoliageAmbientFlip;"))
            macros.push_back({"SNAN_FOLIAGE_AMBIENT_FLIP", "1"});
        if (layout.contains("TonemapOwnerPostProcessingFallback")) {
            macros.push_back({"SNAN_TONEMAP_OWNER", "1"});
            feature("Effects11", "EFFECTS11", "Features/Effects11.ini");
            if (layout.contains("float ClumpShading;") && layout.contains("bool DisableTerrainVertexColors;"))
                feature("GrassLighting", "GRASS_LIGHTING", "GrassLighting/GrassLighting.hlsli");
            if (!dynamicLinear && enabled("LinearLighting") && enabled("PostProcessing")) {
                feature("", "ENABLE_LL", "Common/ColorManagement.hlsli");
                if (ResolveACEScg(json, communityShaders)) macros.push_back({"ENABLE_ACESCG", "1"});
            }
        } else {
            if (!dynamicLinear) feature("LinearLighting", "ENABLE_LL", "Common/ColorManagement.hlsli");
            // RunGrass on 1.x separates baked occlusion from tint even
            // without the newer clump lighting helpers.
            if (layout.contains("bool DisableTerrainVertexColors;") && colorApi.contains("float3 ColorToLinear("))
                macros.push_back({"SNAN_LEGACY_GRASS_TINT", "1"});
        }
        feature("", "SNAN_COLOR_MANAGEMENT", "Common/ColorManagement.hlsli");
        feature("", "SNAN_PREEXPOSURE", "Common/PreExposure.hlsli");
        // Community Shaders 1.0.0–1.4.x predate Color::Diffuse/VanillaNormalization/Ambient/RGBToYCoCg,
        // SharedData::GetAmbient, ShadowSampling::GetDirectionalLighting, and self-including shadow headers.
        if (!dynamicLinear && !hasColorSymbol("Diffuse"))
            macros.push_back({"SNAN_LEGACY_CS_DIFFUSE", "1"});
        if (!dynamicLinear && !hasColorSymbol("VanillaNormalization"))
            macros.push_back({"SNAN_LEGACY_CS_NORM", "1"});
        if (!hasColorSymbol("Ambient"))
            macros.push_back({"SNAN_LEGACY_CS_AMBIENT_COLOR", "1"});
        if (!hasColorSymbol("RGBToYCoCg"))
            macros.push_back({"SNAN_NO_YCOCG", "1"});
        if (!hasCall(layout, "GetAmbient"))
            macros.push_back({"SNAN_LEGACY_CS_AMBIENT", "1"});
        if (!hasShadowSymbol("GetDirectionalLighting"))
            macros.push_back({"SNAN_LEGACY_CS_DIR_LIGHT", "1"});
        if (hasFourArgWorldShadow(shadowApi) || hasFourArgWorldShadow(layout))
            macros.push_back({"SNAN_WORLD_SHADOW_4ARG", "1"});
        // CS 1.3.0–1.4.11 IBL uses EnableDiffuseIBL + 1-arg GetDiffuseIBL/GetIBLColor and isn't included by ShadowSampling:
        //   1 = CS 1.3.x (GetDiffuseIBL, no gamma encode)
        //   2 = CS 1.4.0–1.4.6 (GetIBLColor + Color::LinearToGamma)
        //   3 = CS 1.4.7–1.4.11 (GetIBLColor + Color::IrradianceToGamma)
        if (ibl && layout.contains("EnableDiffuseIBL;")) {
            const auto iblFile = ReadFile(host / "IBL/IBL.hlsli");
            const std::string_view iblApi = iblFile ? std::string_view(iblFile->data(), iblFile->size()) : std::string_view{};
            const char* level = !iblApi.contains("GetIBLColor(") ? "1"
                              : hasColorSymbol("IrradianceToGamma") ? "3" : "2";
            macros.push_back({"SNAN_LEGACY_IBL", level});
        }
        // CS 1.0.0–1.4.11 ShadowSampling.hlsli calls TerrainShadows/CloudShadows without including them,
        // and those legacy headers lack include guards; include them only when ShadowSampling.hlsli does not.
        if (terrainShadows && !shadowApi.contains("TerrainShadows/TerrainShadows.hlsli"))
            macros.push_back({"SNAN_INCLUDE_TERRAIN_SHADOWS", "1"});
        if (cloudShadows && !shadowApi.contains("CloudShadows/CloudShadows.hlsli"))
            macros.push_back({"SNAN_INCLUDE_CLOUD_SHADOWS", "1"});
        // The same user settings that the installed Lighting.hlsl applies to the game's own distant objects.
        if (layout.contains("float LODObjectBrightness;") && layout.contains("float LODObjectGamma;"))
            feature("LODBlending", "SNAN_LOD_OBJECT", "Features/LODBlending.ini");
        if (layout.contains("SSGISettings ssgiSettings")) {
            macros.push_back({"SNAN_SSGI", "1"});
        } else {
            // CS 1.0.0-1.3.6 runs AmbientCompositeCS.hlsl whenever ScreenSpaceGI is loaded and strips
            // ambient from opaque surfaces under defined(SSGI) (no ssgiSettings.ReplaceAmbient flag yet).
            // CS 1.4.0+ removed AmbientCompositeCS.hlsl and that Lighting.hlsl strip, and CS 2.x also
            // removed SSGISettings from SharedData.hlsli; guard against a leftover AmbientCompositeCS.hlsl.
            std::error_code ec;
            if (!dynamicLinear && !layout.contains("TonemapOwnerPostProcessingFallback") &&
                enabled("ScreenSpaceGI") &&
                std::filesystem::is_regular_file(host / "AmbientCompositeCS.hlsl", ec) &&
                std::filesystem::is_regular_file(host / "Features/ScreenSpaceGI.ini", ec)) {
                const auto lighting = ReadFile(host / "Lighting.hlsl");
                if (lighting && std::string_view(lighting->data(), lighting->size()).contains("defined(SSGI)"))
                    macros.push_back({"SNAN_LEGACY_SSGI", "1"});
            }
        }
        if (const auto frame = ReadFile(host / "Common/FrameBuffer.hlsli");
            frame && std::string_view(frame->data(), frame->size()).contains(stereo ? "CameraView[2]" : "CameraView[1]"))
            macros.push_back({"SNAN_EYE_ARRAY", "1"});
        const auto snowCover = ReadFile(host / "SnowCover/SnowCover.hlsli");
        const std::string_view snowApi = snowCover ? std::string_view(snowCover->data(), snowCover->size()) : std::string_view{};
        const bool snowCoverCandidate = enabled("SnowCover") && !snowApi.empty() &&
            layout.contains("SnowCoverSettings snowCoverSettings") &&
            snowApi.contains("ApplySnowBase(") && snowApi.contains("ApplySnowFoliage(");
        if (snowCoverCandidate) {
            macros.push_back({"SNAN_SNOW_COVER", "1"});
            if (snowApi.contains("GetFireMelt(")) macros.push_back({"SNAN_SNOW_FIRE_MELT", "1"});
            else if (snowApi.contains("GetFireAttenuation(")) macros.push_back({"SNAN_SNOW_FIRE_ATTEN", "1"});
            const auto base = snowApi.substr(snowApi.find("ApplySnowBase("));
            const auto parameters = base.substr(0, base.find(')'));
            if (snowApi.contains("out float2 uvDdx, out float2 uvDdy, out bool alt"))
                macros.push_back({"SNAN_SNOW_BASE_STYLE", "2"});
            else if (snowApi.contains("out bool alt, out float2 uvDdx, out float2 uvDdy")) {
                // Some Bottled builds added cover before moving alt after the gradients.
                const bool cover = parameters.contains("float cover");
                macros.push_back({"SNAN_SNOW_BASE_STYLE", cover ? "3" : "1"});
            } else if (dynamicLinear && parameters.ends_with("float viewDist, float lift")) {
                // Open Shaders 2.25 takes a final lift but no explicit gradients.
                macros.push_back({"SNAN_SNOW_BASE_STYLE", "4"});
            } else
                macros.push_back({"SNAN_SNOW_BASE_STYLE", "0"});
            if (snowApi.contains("TransferFunctions::LinearToGamma22(")) macros.push_back({"SNAN_SNOW_GAMMA22", "1"});
            if (snowApi.contains("SurfaceSnowAlbedo(")) macros.push_back({"SNAN_SNOW_SURFACE_ALBEDO", "1"});
            if (colorApi.contains("LinearToSrgb(")) macros.push_back({"SNAN_SNOW_LINEAR_SRGB", "1"});
            if (layout.contains("GetWaterData(")) macros.push_back({"SNAN_SNOW_WATER", "1"});
        }
        // The CS page layout is optional, even on newer color pipelines. Only include a
        // compatible host header. A future change to a helper must leave our LAND resolve usable.
        bool terrainPagesAttempted = false;
        if (virtualTerrain && !dynamicLinear && enabled("ExtendedMaterials") && layout.contains("TonemapOwnerPostProcessingFallback")) {
            if (const auto header = ReadFile(host / "ExtendedMaterials/ExtendedMaterialsTerrainVT.hlsli")) {
                const std::string_view vt(header->data(), header->size());
                if (vt.contains("TerrainVTPageTable : register(t23)") && vt.contains("TerrainVTPool : register(t105)") &&
                    vt.contains("TerrainVTSampler : register(s7)") && vt.contains("EM_VT_MIPS 12") &&
                    vt.contains("EM_VT_POOL_SIZE 9216") && vt.contains("float PbrShare(")) {
                    macros.push_back({"SNAN_TERRAIN_PAGES", "1"});
                    terrainPagesAttempted = true;
                }
            }
        }
        macros.push_back({});
        ComPtr<ID3DBlob> code, errors;
        auto compile = [&] {
            code.Reset();
            errors.Reset();
            return D3DCompile(source->data(), source->size(), "CommunityLighting.hlsl", macros.data(), &includes,
                "Resolve", "ps_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
        };
        auto dropMacro = [&](std::string_view name) {
            const auto it = std::find_if(macros.begin(), macros.end(), [name](const D3D_SHADER_MACRO& m) {
                return m.Name && std::string_view(m.Name) == name;
            });
            if (it == macros.end()) return false;
            macros.erase(it);
            return true;
        };
        bool snowCoverIncluded = snowCoverCandidate;
        bool terrainPagesIncluded = terrainPagesAttempted;
        if (FAILED(compile())) {
            const std::string firstError = errors ? static_cast<const char*>(errors->GetBufferPointer())
                                                  : "Community lighting compile failed";
            std::string skipped;
            bool ok = false;
            if (terrainPagesIncluded) {
                dropMacro("SNAN_TERRAIN_PAGES");
                terrainPagesIncluded = false;
                skipped = "TerrainPages";
                ok = SUCCEEDED(compile());
            }
            if (!ok && snowCoverIncluded) {
                dropMacro("SNAN_SNOW_COVER");
                dropMacro("SNAN_SNOW_FIRE_MELT");
                dropMacro("SNAN_SNOW_FIRE_ATTEN");
                dropMacro("SNAN_SNOW_BASE_STYLE");
                dropMacro("SNAN_SNOW_GAMMA22");
                dropMacro("SNAN_SNOW_SURFACE_ALBEDO");
                dropMacro("SNAN_SNOW_LINEAR_SRGB");
                dropMacro("SNAN_SNOW_WATER");
                dropMacro("SNAN_FOLIAGE_AMBIENT_FLIP");
                snowCoverIncluded = false;
                skipped = skipped.empty() ? "SnowCover" : (skipped + "+SnowCover");
                ok = SUCCEEDED(compile());
            }
            if (!ok && dropMacro("PHYSICAL_SKY")) {
                skipped = skipped.empty() ? "PhysicalSky" : (skipped + "+PhysicalSky");
                ok = SUCCEEDED(compile());
            }
            if (!ok) return fail(firstError);
            if (error) *error = skipped + " skipped after shader compile error: " + firstError;
        }
        if (outSnowCover) *outSnowCover = snowCoverIncluded;
        if (warnings) *warnings = errors ? static_cast<const char*>(errors->GetBufferPointer()) : "";

        // Locate MipBias in the installed b5. Its place differs across CS releases and forks.
        ComPtr<ID3D11ShaderReflection> reflection;
        if (FAILED(D3DReflect(code->GetBufferPointer(), code->GetBufferSize(), IID_PPV_ARGS(&reflection))))
            return fail("cannot reflect installed shader layout");
        D3D11_SHADER_DESC desc{};
        reflection->GetDesc(&desc);
        if (usesPages) {
            D3D11_SHADER_INPUT_BIND_DESC table{}, pool{};
            *usesPages = terrainPagesIncluded &&
                SUCCEEDED(reflection->GetResourceBindingDescByName("TerrainVTPageTable", &table)) &&
                table.BindPoint == 23 &&
                SUCCEEDED(reflection->GetResourceBindingDescByName("TerrainVTPool", &pool)) &&
                pool.BindPoint == 105;
        }
        bool matched = false;
        bool hasDirectionalAmbient = false;
        for (UINT i = 0; i < desc.ConstantBuffers; ++i) {
            auto* cb = reflection->GetConstantBufferByIndex(i);
            D3D11_SHADER_BUFFER_DESC bd{};
            cb->GetDesc(&bd);
            D3D11_SHADER_INPUT_BIND_DESC binding{};
            if (FAILED(reflection->GetResourceBindingDescByName(bd.Name, &binding)) || binding.BindPoint != 5) continue;
            for (UINT j = 0; j < bd.Variables; ++j) {
                D3D11_SHADER_VARIABLE_DESC v{};
                cb->GetVariableByIndex(j)->GetDesc(&v);
                const std::string_view varName(v.Name);
                if (varName.ends_with("MipBias") && v.Size == 4 && v.StartOffset < 37 * 16) {
                    mipBiasIndex = v.StartOffset / 4;
                    matched = true;
                } else if (varName.ends_with("DirectionalAmbient")) {
                    hasDirectionalAmbient = true;
                }
            }
        }
        if (!matched) {
            if (!hasDirectionalAmbient) return fail("unrecognized SharedData layout for grass");
            mipBiasIndex = UINT_MAX; // Older CS (e.g. 1.0.0) has no MipBias in b5; sample grass at 1.0x.
        }
        const auto* first = static_cast<const char*>(code->GetBufferPointer());
        return std::vector<char>(first, first + code->GetBufferSize());
    }

    namespace community
    {
        std::optional<std::vector<char>> CompileLighting(const std::filesystem::path& directory,
            const std::filesystem::path& host, bool virtualTerrain, UINT& mipBiasIndex, std::string* error,
            bool* usesPages)
        {
            return CompileCommunityLighting(directory, host, mipBiasIndex, error, nullptr, nullptr, virtualTerrain, usesPages);
        }
    }
    namespace
    {
        std::uint64_t Fnv1a(const std::vector<char>& bytes)
        {
            std::uint64_t h = 14695981039346656037ull;
            for (const char b : bytes) h = (h ^ static_cast<std::uint8_t>(b)) * 1099511628211ull;
            return h;
        }
    }

    // Terrain pages are only sampled when both views belong to the expected CS layout.
    // Opaque draws can otherwise leave unrelated resources in the same slots.
    bool NativeLightingInputs::HasTerrainPages() const noexcept
    {
        auto matches = [&](UINT slot, DXGI_FORMAT format, UINT side, UINT slices) {
            if (!textures[slot]) return false;
            D3D11_SHADER_RESOURCE_VIEW_DESC view{};
            textures[slot]->GetDesc(&view);
            if (view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2DARRAY || view.Format != format ||
                view.Texture2DArray.FirstArraySlice || view.Texture2DArray.ArraySize != slices ||
                view.Texture2DArray.MostDetailedMip || view.Texture2DArray.MipLevels != 1) return false;
            ComPtr<ID3D11Resource> resource;
            textures[slot]->GetResource(&resource);
            ComPtr<ID3D11Texture2D> array;
            if (!resource || FAILED(resource.As(&array))) return false;
            D3D11_TEXTURE2D_DESC desc{};
            array->GetDesc(&desc);
            return desc.Width == side && desc.Height == side && desc.ArraySize == slices;
        };
        return matches(23, DXGI_FORMAT_R32_UINT, 64, 12) && matches(105, DXGI_FORMAT_BC3_UNORM, 9216, 4);
    }

    void NativeLightingInputs::Capture(ID3D11DeviceContext& context)
    {
        // Both calls return new references. Attach takes them over.
        ID3D11ShaderResourceView* views[128]{};
        ID3D11Buffer* buffers[14]{};
        context.PSGetShaderResources(0, 128, views);
        context.PSGetConstantBuffers(0, 14, buffers);
        for (std::size_t i = 0; i < textures.size(); ++i) textures[i].Attach(views[i]);
        for (std::size_t i = 0; i < constants.size(); ++i) constants[i].Attach(buffers[i]);
    }

    bool D3D11NaniteRenderer::LoadNativeLighting(const std::filesystem::path& directory,
                                                 const std::filesystem::path& hostShaders, std::string* outError,
                                                 bool virtualTerrain, bool stereo)
    {
        if (outError) outError->clear();
        auto fail = [&](std::string why) {
            if (outError) *outError = std::move(why);
            return false;
        };
        m_native.resolve.Reset();
        m_native.grassResolve.Reset();
        m_native.snowCoverCompiled = false;
        m_native.snowCoverActive = false;
        if (!m_device) return fail("no device");
        auto code = ReadFile(directory / "NativeLighting.cso");
        if (stereo && code) return fail("NativeLighting.cso is built for one eye");
        m_native.combined = !code;
        m_native.mipBiasIndex = 36 * 4 + 3;
        m_native.terrainPages = false;
        if (m_native.combined) {
            code = CompileCommunityLighting(directory, hostShaders, m_native.mipBiasIndex, outError, nullptr,
                                            &m_native.snowCoverCompiled, virtualTerrain, &m_native.terrainPages, stereo);
            if (!code) return false;
        } else {
            std::ifstream manifest(directory / "NativeLighting.txt");
            if (code->empty() || !manifest) return fail("NativeLighting.cso or its manifest is missing");
            // A renderer update changes its constant layouts. Never run a stale copy against it.
            std::size_t files = 0;
            for (std::string line; std::getline(manifest, line);) {
                if (line.empty()) continue;
                std::uint64_t hash{};
                if (line.size() < 18 || std::from_chars(line.data(), line.data() + 16, hash, 16).ptr != line.data() + 16)
                    return fail("unreadable manifest");
                const auto name = line.substr(17);
                const auto source = ReadFile(hostShaders / name);
                if (!source) return fail(std::format("installed shader {} is missing", name));
                if (Fnv1a(*source) != hash) return fail(std::format("installed shader {} changed, rebuild NativeLighting.cso", name));
                ++files;
            }
            if (!files) return fail("empty manifest");
        }

        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = sizeof(NativeResolveConstants);
        bd.Usage = D3D11_USAGE_DYNAMIC;
        bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        // Large enough for the renderer's per-draw light list and skin constants, both empty here.
        const std::vector<char> zeros(16384);
        const D3D11_SUBRESOURCE_DATA empty{zeros.data(), 0, 0};
        const D3D11_BUFFER_DESC zd{static_cast<UINT>(zeros.size()), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        HRESULT hr = m_device->CreateBuffer(&bd, nullptr, m_native.constants.ReleaseAndGetAddressOf());
        if (SUCCEEDED(hr)) hr = m_device->CreateBuffer(&zd, &empty, m_native.zeros.ReleaseAndGetAddressOf());
        if (SUCCEEDED(hr)) hr = m_device->CreatePixelShader(code->data(), code->size(), nullptr, m_native.resolve.ReleaseAndGetAddressOf());
        // Optional. Without it distant grass keeps the built-in lighting.
        if (const auto grass = ReadFile(directory / "NativeGrass.cso"); !m_native.combined && SUCCEEDED(hr) && grass && !grass->empty())
            hr = m_device->CreatePixelShader(grass->data(), grass->size(), nullptr, m_native.grassResolve.ReleaseAndGetAddressOf());
        if (FAILED(hr)) m_native.resolve.Reset();
        if (FAILED(hr)) return fail(std::format("shader or buffer creation failed 0x{:08X}", static_cast<unsigned>(hr)));
        return true;
    }

    bool D3D11NaniteRenderer::EnsureNativeTargets()
    {
        if (!m_native.resolve || !m_native.material[0] || !m_native.material[1]) return false;
        if (m_native.width == m_width && m_native.height == m_height) return m_native.targets[4].rtv != nullptr;
        m_native.targets = {};
        m_native.width = m_width;
        m_native.height = m_height;
        constexpr DXGI_FORMAT formats[]{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_SNORM,
                                        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16_FLOAT};
        D3D11_TEXTURE2D_DESC d{};
        d.Width = m_width;
        d.Height = m_height;
        d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        for (std::size_t i = 0; i < m_native.targets.size(); ++i) {
            auto& t = m_native.targets[i];
            d.Format = formats[i];
            ComPtr<ID3D11Texture2D> texture;
            if (FAILED(m_device->CreateTexture2D(&d, nullptr, &texture)) ||
                FAILED(m_device->CreateRenderTargetView(texture.Get(), nullptr, &t.rtv)) ||
                FAILED(m_device->CreateShaderResourceView(texture.Get(), nullptr, &t.srv))) {
                m_native.targets = {};
                return false;
            }
        }
        return true;
    }

    void D3D11NaniteRenderer::ResolveNativeLighting(const ExternalRenderParams& p, const XMFLOAT4X4& viewProjRelRevZ, bool grass)
    {
        const auto& in = *p.nativeLighting;
        NativeResolveConstants c{};
        XMVECTOR det;
        XMStoreFloat4x4(&c.invViewProjRel, XMMatrixInverse(&det, XMLoadFloat4x4(&viewProjRelRevZ)));
        c.skyViewProjRel = p.viewProj;
        if (p.ambientMatrix) {
            c.ambient = *p.ambientMatrix;
        } else {
            const float up[]{p.skyAmbient.x, p.skyAmbient.y, p.skyAmbient.z};
            const float down[]{p.groundAmbient.x, p.groundAmbient.y, p.groundAmbient.z};
            for (std::size_t i = 0; i < 3; ++i) c.ambient[i] = {0, 0, (up[i] - down[i]) * .5f, (up[i] + down[i]) * .5f};
        }
        c.viewportOrigin[0] = p.viewport.TopLeftX;
        c.viewportOrigin[1] = p.viewport.TopLeftY;
        c.viewportSize[0] = p.viewport.Width;
        c.viewportSize[1] = p.viewport.Height;
        c.sourceScale[0] = c.sourceScale[1] = 1.f;
        const bool reversed = p.ReversedSceneDepth();
        c.minDepth = reversed ? kSkyDepthMargin : 0.f;
        c.maxDepth = reversed ? 1.f : 1.f - kSkyDepthMargin;
        c.sunDirection = m_frame.sunDir;
        c.sunColor = p.sunColor;
        c.emissionScale = c.specularScale = 1.f;
        c.grassBrightnessScale = m_grassBrightness;
        c.grassSaturationScale = m_grassSaturation;
        c.treeBrightnessScale = m_treeBrightness;
        c.treeSaturationScale = m_treeSaturation;
        c.objectBrightnessScale = m_objectBrightness;
        c.objectSaturationScale = m_objectSaturation;
        const bool snowReady = m_native.snowCoverCompiled && p.csSnowCover && in.textures[38] && in.textures[44];
        c.snowCoverFlags = snowReady ? 1u : 0u;
        m_native.snowCoverActive = snowReady;
        const bool nearShadowsReady = m_native.combined && p.nativeNearShadows && p.nativeNearShadows->active &&
                                      p.nativeNearShadows->primarySrv && p.nativeNearShadows->cascadeCount > 0u &&
                                      m_nearShadowCb && m_samplerShadowCmp;
        bool nearShadowsBound = false;
        if (nearShadowsReady) {
            NativeNearShadowCB ncb{};
            FillNativeNearShadowCB(*p.nativeNearShadows, 1.0f, ncb);
            D3D11_MAPPED_SUBRESOURCE nm{};
            if (ncb.cascadeCount > 0u &&
                SUCCEEDED(m_context->Map(m_nearShadowCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &nm))) {
                std::memcpy(nm.pData, &ncb, sizeof(ncb));
                m_context->Unmap(m_nearShadowCb.Get(), 0);
                c.nearShadowFlags = 4u | ncb.flags;
                nearShadowsBound = true;
            }
        }
        c.eyeIndex = p.eyeIndex;
        // The full range, so nothing from the geometry pass aliases a slot the installed shader reads.
        ID3D11ShaderResourceView* views[128]{};
        for (std::size_t i = 17; i < in.textures.size(); ++i) views[i] = in.textures[i].Get();
        for (std::size_t i = 0; i < m_native.targets.size(); ++i) views[i] = m_native.targets[i].srv.Get();
        views[5] = m_depthSrv.Get();
        if (nearShadowsBound) {
            const auto& ns = *p.nativeNearShadows;
            views[ns.isTextureArray ? 7u : 6u] = ns.primarySrv;
        }
        if (m_native.terrainPages) {
            if (p.virtualTerrainGrid && in.HasTerrainPages()) c.terrainPages = 1;
            else views[23] = views[105] = nullptr;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_native.constants.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return;
        std::memcpy(mapped.pData, &c, sizeof(c));
        m_context->Unmap(m_native.constants.Get(), 0);
        ID3D11Buffer* buffers[14]{};
        for (std::size_t i = 0; i < in.constants.size(); ++i) buffers[i] = in.constants[i].Get();
        buffers[0] = m_native.constants.Get();
        buffers[3] = m_native.zeros.Get();
        buffers[7] = nearShadowsBound ? m_nearShadowCb.Get() : m_native.zeros.Get();

        // Outputs first. Binding the depth SRV while its DSV is attached would silently unbind it.
        m_context->OMSetRenderTargets(8, in.targets.data(), p.skyrimDSV);
        m_context->OMSetDepthStencilState(reversed && !p.hostRemapsDepthTest ? m_dsReverseEqual.Get() : m_dsStandardLessEqual.Get(), 0);
        const float blendFactor[4]{};
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->RSSetViewports(1, &p.viewport);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        m_context->PSSetShader(m_native.resolve.Get(), nullptr, 0);
        m_context->PSSetShaderResources(0, 128, views);
        m_context->PSSetConstantBuffers(0, 14, buffers);
        ID3D11SamplerState* linear = m_native.combined ? m_samplerLinearClamp.Get() : m_samplerLinearWrap.Get();
        for (const UINT slot : {0u, 1u, 7u, 14u}) m_context->PSSetSamplers(slot, 1, &linear);
        if (nearShadowsBound) {
            ID3D11SamplerState* cmp = m_samplerShadowCmp.Get();
            m_context->PSSetSamplers(15u, 1, &cmp);
        }
        m_context->Draw(3, 0);
        // The developer shaders split grass out into a second resolve.
        if (grass && !m_native.combined) {
            m_context->PSSetShader(m_native.grassResolve.Get(), nullptr, 0);
            m_context->Draw(3, 0);
        }

        ID3D11ShaderResourceView* noViews[128]{};
        ID3D11Buffer* noBuffers[14]{};
        m_context->PSSetShaderResources(0, 128, noViews);
        m_context->PSSetConstantBuffers(0, 14, noBuffers);
        if (nearShadowsBound) {
            ID3D11SamplerState* noCmp = nullptr;
            m_context->PSSetSamplers(15u, 1, &noCmp);
        }
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->VSSetShader(nullptr, nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
        UpdateHostDepthCopy(p);
        m_native.views[m_native.eye].viewProjRel = viewProjRelRevZ;
        m_native.views[m_native.eye].resolved = true;
    }

    void D3D11NaniteRenderer::UpdateHostDepthCopy(const ExternalRenderParams& p)
    {
        // Upstream Standard-Z Community Shaders with Terrain Blending binds its R16_UNORM blendedDepthTexture16 to
        // t17 while leaving its R32_FLOAT blendedDepthTexture on kPOST_ZPREPASS_COPY (and on kMAIN in CS 1.2+).
        // Reverse-Z / Bottled builds bind the R32_FLOAT texture directly to t17 without an R16 partner.
        ComPtr<ID3D11Resource> resource;
        ComPtr<ID3D11Texture2D> scene, copy32, copy16;
        auto* shader = m_csNativeDepth[p.ReversedSceneDepth() ? 1 : 0].Get();
        if (!shader || !p.skyrimDSV) return;
        p.skyrimDSV->GetResource(&resource);
        if (FAILED(resource.As(&scene))) return;

        D3D11_TEXTURE2D_DESC sd{};
        scene->GetDesc(&sd);
        const auto sceneFormat = sd.Format == DXGI_FORMAT_R32G8X24_TYPELESS ? DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
                               : sd.Format == DXGI_FORMAT_R24G8_TYPELESS    ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS
                               : sd.Format == DXGI_FORMAT_R32_TYPELESS      ? DXGI_FORMAT_R32_FLOAT
                                                                            : DXGI_FORMAT_UNKNOWN;
        if (!(sd.BindFlags & D3D11_BIND_SHADER_RESOURCE) || sceneFormat == DXGI_FORMAT_UNKNOWN || sd.SampleDesc.Count != 1)
            return;

        const auto inspectCandidate = [&](const ComPtr<ID3D11ShaderResourceView>& srv) {
            if (!srv) return;
            ComPtr<ID3D11Resource> candRes;
            ComPtr<ID3D11Texture2D> cand;
            srv->GetResource(&candRes);
            if (FAILED(candRes.As(&cand)) || cand == scene) return;
            D3D11_TEXTURE2D_DESC cd{};
            cand->GetDesc(&cd);
            if (!(cd.BindFlags & D3D11_BIND_UNORDERED_ACCESS) || cd.Width != sd.Width || cd.Height != sd.Height ||
                cd.SampleDesc.Count != 1 || cd.ArraySize != 1)
                return;
            if (!copy32 && cd.Format == DXGI_FORMAT_R32_FLOAT)
                copy32 = std::move(cand);
            else if (!copy16 && cd.Format == DXGI_FORMAT_R16_UNORM && cand != copy32)
                copy16 = std::move(cand);
        };
        inspectCandidate(p.nativeLighting->textures[17]);
        inspectCandidate(p.nativeLighting->hostDepthPostZ);
        inspectCandidate(p.nativeLighting->hostDepthMain);
        // A plain depth copy has no UAV bind flag; the host refreshes that kind itself via CopyResource.
        // Require the R32_FLOAT texture because D3D11 FL11_0 guarantees typed UAV load only on 32-bit float;
        // the optional R16_UNORM partner is written write-only alongside it.
        if (!copy32) return;

        if (copy32 != m_native.hostCopy || copy16 != m_native.hostCopy16 || scene != m_native.sceneDepth) {
            m_native.hostCopy = copy32;
            m_native.hostCopy16 = copy16;
            m_native.sceneDepth = scene;
            m_native.hostCopyUav.Reset();
            m_native.hostCopy16Uav.Reset();
            m_native.sceneDepthSrv.Reset();
            const CD3D11_SHADER_RESOURCE_VIEW_DESC view(D3D11_SRV_DIMENSION_TEXTURE2D, sceneFormat, 0, 1);
            const CD3D11_UNORDERED_ACCESS_VIEW_DESC uav32(D3D11_UAV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_FLOAT, 0);
            if (SUCCEEDED(m_device->CreateShaderResourceView(scene.Get(), &view, &m_native.sceneDepthSrv)) &&
                SUCCEEDED(m_device->CreateUnorderedAccessView(copy32.Get(), &uav32, &m_native.hostCopyUav)) && copy16) {
                const CD3D11_UNORDERED_ACCESS_VIEW_DESC uav16(D3D11_UAV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R16_UNORM, 0);
                m_device->CreateUnorderedAccessView(copy16.Get(), &uav16, &m_native.hostCopy16Uav);
            }
        }
        if (!m_native.hostCopyUav || !m_native.sceneDepthSrv) return;
        ID3D11ShaderResourceView* views[]{m_depthSrv.Get(), m_native.sceneDepthSrv.Get()};
        ID3D11UnorderedAccessView* uavs[]{m_native.hostCopyUav.Get(), m_native.hostCopy16Uav.Get()};
        m_context->CSSetShaderResources(0, 2, views);
        m_context->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
        m_context->CSSetShader(shader, nullptr, 0);
        // Thread ids are pixels of the whole target. Outside this view the private depth is empty.
        const auto groups = [](float origin, float size) { return (static_cast<UINT>(std::ceil(origin + size)) + 7) / 8; };
        m_context->Dispatch(groups(p.viewport.TopLeftX, p.viewport.Width), groups(p.viewport.TopLeftY, p.viewport.Height), 1);
        ID3D11ShaderResourceView* noViews[2]{};
        ID3D11UnorderedAccessView* noUavs[2]{};
        m_context->CSSetShaderResources(0, 2, noViews);
        m_context->CSSetUnorderedAccessViews(0, 2, noUavs, nullptr);
        m_context->CSSetShader(nullptr, nullptr, 0);
    }

    bool D3D11NaniteRenderer::RenderOverlays(const ExternalRenderParams& later)
    {
        auto& drawn = m_native.views[later.eyeIndex];
        if (!std::exchange(drawn.resolved, false) || !later.mainRTV || !later.skyrimDSV) return false;
        // This stage can find no viewport bound and work one out from the render scale instead. The depth it tests
        // against comes from the native pass, and one row of difference would stretch grass and effects against it.
        auto p = later;
        p.viewport.TopLeftX = drawn.viewport.TopLeftX;
        p.viewport.TopLeftY = drawn.viewport.TopLeftY;
        p.viewport.Width = drawn.viewport.Width;
        p.viewport.Height = drawn.viewport.Height;
        // Reflections reuse the frame constants, so restore the ones this depth buffer was drawn with.
        m_frame = drawn.frame;
        m_viewW = drawn.width;
        m_viewH = drawn.height;
        SetFrameFog(p);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_frameCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
        std::memcpy(mapped.pData, &m_frame, sizeof(m_frame));
        m_context->Unmap(m_frameCb.Get(), 0);

        PassTargets t;
        t.viewport = p.viewport;
        t.rtvs[0] = m_distantColorRtv.Get();
        t.rtvs[1] = m_distantNormalRtv.Get();
        t.rtvCount = 2;
        t.dsv = m_depthDsv.Get();
        t.depthSrv = m_depthSrv.Get();
        t.depthState = m_dsReverse.Get();
        t.gbuffer = true;
        t.frontCCW = drawn.frontCCW;
        t.composite = &p;
        t.compositeViewProj = drawn.viewProjRel;
        // The private depth only holds the last eye. In VR the combined resolve has drawn the grass already.
        if (drawn.grass && p.enableGrass && !m_native.eye) {
            const float lit[4]{0, 0, 0, 1}, zero[4]{};
            m_context->ClearRenderTargetView(t.rtvs[0], lit);
            m_context->ClearRenderTargetView(t.rtvs[1], zero);
            ID3D11ShaderResourceView* lightMap = m_frame.hasDistantSun ? m_distantSun.srv.Get() : nullptr;
            m_context->PSSetShaderResources(7, 1, &lightMap);
            DrawGrassPass(t, Hiz().valid);
            lightMap = nullptr;
            m_context->PSSetShaderResources(7, 1, &lightMap);
            m_native.overlays = true; // grass is the only surface with zero alpha
            CompositeIntoSkyrim(p, t.compositeViewProj);
            m_native.overlays = false;
        }
        if (p.enableDistantFx && m_fx.ready)
            DrawFxPass(p.mainRTV, p.skyrimDSV, p.viewport, p.viewProj, p.posAdjust, true,
                       !p.hostRemapsDepthTest && p.ReversedSceneDepth(), t.frontCCW, &p);
        return true;
    }

    void D3D11NaniteRenderer::SetFrameFog(const ExternalRenderParams& p)
    {
        auto& f = m_frame;
        if (p.fogFar > p.fogNear) {
            f.fogMode = 1u;
            f.fogColor = p.fogNearColor;
            f.fogFarColor = p.fogFarColor;
            f.fogNear = p.fogNear;
            f.fogFar = p.fogFar;
            f.fogPower = p.fogPower;
            f.fogClamp = p.fogClamp;
        } else {
            f.fogMode = 0u;
            f.fogDensity = 0.0f;
            f.fogClamp = 1.0f;
        }
    }
}
