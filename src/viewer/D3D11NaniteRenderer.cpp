#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/DistantReuse.h"
#include "viewer/ThinGrass.h"
#include "viewer/MaterialDetail.h"
#include "viewer/ParentVisibility.h"
#include "viewer/PhotoTextures.h"
#include "viewer/StandaloneD3D11.h"
#include "viewer/TreeSupport.h"
#include "world/EnableParents.h"
#include "world/EmittanceCatalog.h"
#include "world/FxCatalog.h"

#include <DirectXPackedVector.h>
#include <DDSTextureLoader.h>
#include <spdlog/spdlog.h>

#include <d3dcompiler.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cfloat>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <tuple>
#include <utility>

using namespace DirectX;

namespace snan::viewer
{
    namespace
    {
        void SetError(std::string* outError, const std::string& msg)
        {
            if (outError) {
                *outError = msg;
            }
        }

        using ShaderBytecodePtr = std::shared_ptr<const std::vector<std::uint8_t>>;

        bool HashShaderFile(const std::filesystem::path& p, std::uint64_t& outHash, std::uint64_t& outSize)
        {
            std::ifstream in(p, std::ios::binary);
            if (!in) return false;
            std::uint64_t h = 14695981039346656037ull;
            std::uint64_t total = 0;
            char buf[8192];
            while (in.good()) {
                in.read(buf, sizeof(buf));
                const auto n = in.gcount();
                total += static_cast<std::uint64_t>(n);
                for (std::streamsize i = 0; i < n; ++i) {
                    h ^= static_cast<std::uint8_t>(buf[i]);
                    h *= 1099511628211ull;
                }
            }
            outHash = h;
            outSize = total;
            return !in.bad();
        }

        // Hash all shader/header files in a flat shader directory. Returns false only if reading
        // a shader file fails. Leaves outFingerprint empty when caching should be bypassed
        // (e.g., if subdirectories exist or the directory cannot be iterated).
        bool ScanShaderDirectory(const std::filesystem::path& dir, bool includeTerrain,
                                 std::unordered_map<std::wstring, std::uint64_t>& outHashes,
                                 std::string& outFingerprint, std::string* outError)
        {
            outHashes.clear();
            outFingerprint.clear();
            struct Entry {
                std::wstring name;
                std::uint64_t hash{};
                std::uint64_t size{};
            };
            std::vector<Entry> manifest;
            std::error_code ec;
            bool flat = true;
            std::filesystem::directory_iterator it(dir, ec);
            if (ec) {
                flat = false;
            } else {
                for (; it != std::filesystem::directory_iterator(); it.increment(ec)) {
                    if (ec) {
                        flat = false;
                        break;
                    }
                    const bool isDir = it->is_directory(ec);
                    if (ec) {
                        flat = false;
                        ec.clear();
                        continue;
                    }
                    if (isDir) {
                        flat = false;
                        continue;
                    }
                    const bool isFile = it->is_regular_file(ec);
                    if (ec) {
                        flat = false;
                        ec.clear();
                        continue;
                    }
                    if (!isFile) continue;
                    const auto ext = it->path().extension().wstring();
                    if (ext != L".hlsl" && ext != L".hlsli") continue;
                    const std::wstring name = it->path().filename().wstring();
                    const bool terrainShader = name == L"VirtualTerrain.hlsl" || name == L"VirtualTerrainMaterial.hlsli";
                    if (terrainShader && !includeTerrain) continue;
                    std::uint64_t h = 0;
                    std::uint64_t sz = 0;
                    if (!HashShaderFile(it->path(), h, sz)) {
                        const auto u8 = it->path().u8string();
                        SetError(outError, "Failed to read shader file: " + std::string(reinterpret_cast<const char*>(u8.data()), u8.size()));
                        return false;
                    }
                    outHashes.emplace(name, h);
                    if (!terrainShader) manifest.push_back({name, h, sz});
                }
            }
            if (flat && !manifest.empty()) {
                std::sort(manifest.begin(), manifest.end(),
                          [](const Entry& a, const Entry& b) { return a.name < b.name; });
                for (const auto& e : manifest) {
                    const auto nameBytes = e.name.size() * sizeof(wchar_t);
                    outFingerprint.append(reinterpret_cast<const char*>(e.name.data()), nameBytes);
                    outFingerprint.push_back('\0');
                    outFingerprint.append(reinterpret_cast<const char*>(&e.hash), sizeof(e.hash));
                    outFingerprint.append(reinterpret_cast<const char*>(&e.size), sizeof(e.size));
                }
            }
            return true;
        }

        struct ShaderBytecodeKey {
            std::string dirFingerprint;
            std::wstring file;
            std::string source;
            std::string entry;
            std::string target;
            std::vector<std::pair<std::string, std::string>> macros;
            UINT flags{};
            bool operator==(const ShaderBytecodeKey&) const = default;
        };

        struct ShaderBytecodeKeyHash {
            std::size_t operator()(const ShaderBytecodeKey& k) const noexcept
            {
                auto mix = [](std::size_t& h, std::size_t v) noexcept {
                    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
                };
                std::size_t h = std::hash<std::string>{}(k.dirFingerprint);
                mix(h, std::hash<std::wstring>{}(k.file));
                mix(h, std::hash<std::string>{}(k.source));
                mix(h, std::hash<std::string>{}(k.entry));
                mix(h, std::hash<std::string>{}(k.target));
                mix(h, std::hash<UINT>{}(k.flags));
                for (const auto& [name, val] : k.macros) {
                    mix(h, std::hash<std::string>{}(name));
                    mix(h, std::hash<std::string>{}(val));
                }
                return h;
            }
        };

        // Process-local in-memory DXBC cache keyed on exact shader directory content hashes.
        // Stores plain byte vectors (no COM pointers) so DLL unload has zero D3D lifetime hazards.
        class ShaderBytecodeCache {
        public:
            ShaderBytecodePtr Find(const ShaderBytecodeKey& key)
            {
                std::lock_guard lock(m_mutex);
                const auto it = m_entries.find(key);
                return it != m_entries.end() ? it->second : nullptr;
            }

            void Store(ShaderBytecodeKey key, ShaderBytecodePtr bytes)
            {
                if (!bytes || bytes->empty()) return;
                std::lock_guard lock(m_mutex);
                constexpr std::size_t kMaxEntries = 1024u;
                if (m_entries.size() >= kMaxEntries && !m_entries.contains(key))
                    m_entries.clear();
                m_entries.emplace(std::move(key), std::move(bytes));
            }

        private:
            std::mutex m_mutex;
            std::unordered_map<ShaderBytecodeKey, ShaderBytecodePtr, ShaderBytecodeKeyHash> m_entries;
        };

        ShaderBytecodeCache& GetShaderBytecodeCache()
        {
            static ShaderBytecodeCache cache;
            return cache;
        }

        ShaderBytecodeKey MakeShaderCacheKey(const std::string& dirFingerprint, const wchar_t* file,
                                             std::string_view source, const char* entry, const char* target,
                                             const std::vector<std::pair<const char*, const char*>>& macros,
                                             UINT flags)
        {
            ShaderBytecodeKey k;
            if (source.empty()) {
                k.dirFingerprint = dirFingerprint;
                k.file = file ? file : L"";
            } else {
                k.source.assign(source);
            }
            k.entry = entry ? entry : "";
            k.target = target ? target : "";
            k.macros.reserve(macros.size());
            for (const auto& [name, val] : macros)
                k.macros.emplace_back(name ? name : "", val ? val : "");
            k.flags = flags;
            return k;
        }

        using NvapiSetLocalSlotFn = int (__cdecl*)(IUnknown*, unsigned);

        bool QueryNvapiUint64AtomicSupported(ID3D11Device* device, NvapiSetLocalSlotFn* outSetLocalSlot)
        {
            if (outSetLocalSlot) *outSetLocalSlot = nullptr;
            if (!device) return false;
            ComPtr<IDXGIDevice> dxgi;
            ComPtr<IDXGIAdapter> adapter;
            DXGI_ADAPTER_DESC desc{};
            if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dxgi))) || FAILED(dxgi->GetAdapter(&adapter)) ||
                FAILED(adapter->GetDesc(&desc)) || desc.VendorId != 0x10de) return false;

            using Query = void* (__cdecl*)(unsigned);
            using Status = int (__cdecl*)();
            using Supported = int (__cdecl*)(IUnknown*, unsigned, bool*);

            // D3D11 retains driver callbacks even after the extension shader
            // has been released. A borrowed device can outlive every renderer.
            // Hold one process-lifetime reference, never one per device/reload.
            static const Query query = []() -> Query {
                const auto library = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
                if (!library) return nullptr;
                const auto get = std::bit_cast<Query>(GetProcAddress(library, "nvapi_QueryInterface"));
                const auto init = get ? std::bit_cast<Status>(get(0x0150e828)) : nullptr;
                if (init && init() == 0) return get;
                FreeLibrary(library);
                return nullptr;
            }();
            if (!query) return false;
            const auto supported = std::bit_cast<Supported>(query(0x5f68da40));
            const auto setLocalSlot = std::bit_cast<NvapiSetLocalSlotFn>(query(0x0e6482a0));
            bool available = false;
            if (!supported || !setLocalSlot || supported(device, 20, &available) != 0 || !available) return false;
            if (outSetLocalSlot) *outSetLocalSlot = setLocalSlot;
            return true;
        }

        // Public interface IDs from NVIDIA/nvapi nvapi_interface.h. Keep the
        // extension local to this thread and this one CreateComputeShader.
        // No global slot changes on a game device shared with other plugins.
        ComPtr<ID3D11ComputeShader> CreateNvapiComputeShader(ID3D11Device* device, std::span<const std::uint8_t> bytecode)
        {
            NvapiSetLocalSlotFn setLocalSlot = nullptr;
            if (bytecode.empty() || !QueryNvapiUint64AtomicSupported(device, &setLocalSlot)) return {};
            if (setLocalSlot(device, 7) != 0) return {};
            ComPtr<ID3D11ComputeShader> shader;
            const HRESULT hr = device->CreateComputeShader(bytecode.data(), bytecode.size(), nullptr, &shader);
            if (setLocalSlot(device, ~0u) != 0 || FAILED(hr)) return {};
            return shader;
        }

        ComPtr<ID3D11ComputeShader> TryCreatePackedRaster(ID3D11Device* device, const std::filesystem::path& dir,
                                                          bool masked = false, bool wpoCutoff = false)
        {
            if (!QueryNvapiUint64AtomicSupported(device, nullptr)) return {};

            // Compile lazily through the content-hashed DXBC cache so missing extensions
            // or a failed optional permutation cannot invalidate the portable shader set.
            std::vector<D3D_SHADER_MACRO> macros;
            macros.push_back({"SW_ATOMIC64", "1"});
            if (masked) macros.push_back({"SW_MASKED", "1"});
            if (wpoCutoff) macros.push_back({"NANITE_WPO_CUTOFF", "1"});
            macros.push_back({nullptr, nullptr});
            std::vector<std::uint8_t> bytecode;
            if (!D3D11NaniteRenderer::CompileCachedShaderFile(
                    dir, L"NaniteSwRasterCS.hlsl", "SwRasterCS", "cs_5_0",
                    macros.data(), bytecode, nullptr)) {
                return {};
            }
            return CreateNvapiComputeShader(device, bytecode);
        }

        std::string HrToString(HRESULT hr)
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(hr));
            return buf;
        }

        std::string WideToUtf8(const wchar_t* w)
        {
            if (!w || !*w) {
                return {};
            }
            const int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
            std::string out(static_cast<std::size_t>(std::max(len - 1, 0)), '\0');
            if (len > 1) {
                WideCharToMultiByte(CP_UTF8, 0, w, -1, out.data(), len, nullptr, nullptr);
            }
            return out;
        }

        // The first stored level is half-size. Once every possible
        // full-resolution pixel coordinate maps into a 4x4 footprint,
        // HiddenByHiZ has no need for a coarser level.
        std::uint32_t HiZLevelCount(std::uint32_t w, std::uint32_t h)
        {
            return std::bit_width(std::max({5u, w, h}) - 1u) - 2u;
        }

        XMFLOAT4 NormalizePlane(float a, float b, float c, float d)
        {
            const float len = std::sqrt(a * a + b * b + c * c);
            const float inv = len > 0.0f ? 1.0f / len : 0.0f;
            return { a * inv, b * inv, c * inv, d * inv };
        }

        void ExtractFrustumPlanes(const XMFLOAT4X4& M, XMFLOAT4 planes[6])
        {
            auto col = [&](int j) { return XMFLOAT4(M.m[0][j], M.m[1][j], M.m[2][j], M.m[3][j]); };
            const XMFLOAT4 c0 = col(0), c1 = col(1), c2 = col(2), c3 = col(3);
            planes[0] = NormalizePlane(c3.x + c0.x, c3.y + c0.y, c3.z + c0.z, c3.w + c0.w);   // left
            planes[1] = NormalizePlane(c3.x - c0.x, c3.y - c0.y, c3.z - c0.z, c3.w - c0.w);   // right
            planes[2] = NormalizePlane(c3.x + c1.x, c3.y + c1.y, c3.z + c1.z, c3.w + c1.w);   // bottom
            planes[3] = NormalizePlane(c3.x - c1.x, c3.y - c1.y, c3.z - c1.z, c3.w - c1.w);   // top
            planes[4] = NormalizePlane(c2.x, c2.y, c2.z, c2.w);                               // z >= 0
            planes[5] = NormalizePlane(c3.x - c2.x, c3.y - c2.y, c3.z - c2.z, c3.w - c2.w);   // z <= w
        }

        // Row-vector translation by t followed by M.
        XMFLOAT4X4 PreTranslate(const XMFLOAT4X4& M, const XMFLOAT3& t)
        {
            XMFLOAT4X4 out;
            XMStoreFloat4x4(&out, XMMatrixMultiply(XMMatrixTranslation(t.x, t.y, t.z), XMLoadFloat4x4(&M)));
            return out;
        }

        // Replaces the depth column of a standard perspective row-vector matrix with Reverse-Z [near -> 1, far -> 0]:
        // w is the linear view depth, z' = n / (n - f) * (w - f).
        XMFLOAT4X4 ToReverseZ(const XMFLOAT4X4& M, float zNear, float zFar)
        {
            XMFLOAT4X4 out = M;
            const float fr = zNear / (zNear - zFar);
            for (int i = 0; i < 3; ++i) {
                out.m[i][2] = fr * M.m[i][3];
            }
            out.m[3][2] = fr * M.m[3][3] - fr * zFar;
            return out;
        }

        // Scene Hi-Z and winner tracking must sample the very same plane the
        // composite tests. CS uses the depth plane of a D32_FLOAT_S8X24 view.
        bool SceneDepthViews(const ExternalRenderParams& p, ComPtr<ID3D11Resource>& src, bool requireD24)
        {
            if (!p.skyrimDepthSRV || !p.skyrimDSV || p.viewport.MinDepth != 0.f || p.viewport.MaxDepth != 1.f)
                return false;
            D3D11_SHADER_RESOURCE_VIEW_DESC view{};
            D3D11_DEPTH_STENCIL_VIEW_DESC dsv{};
            p.skyrimDepthSRV->GetDesc(&view);
            p.skyrimDSV->GetDesc(&dsv);
            ComPtr<ID3D11Resource> dst;
            p.skyrimDepthSRV->GetResource(&src);
            p.skyrimDSV->GetResource(&dst);
            if (!src || src != dst || view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D ||
                view.Texture2D.MostDetailedMip || dsv.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D ||
                dsv.Texture2D.MipSlice)
                return false;
            if (view.Format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
                return dsv.Format == DXGI_FORMAT_D24_UNORM_S8_UINT;
            return !requireD24 &&
                ((view.Format == DXGI_FORMAT_R32_FLOAT && dsv.Format == DXGI_FORMAT_D32_FLOAT) ||
                 (view.Format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS && dsv.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT));
        }

        // For either perspective convention zScene = a + b / clipW.
        // Reject oblique planes, where z also varies with screen position.
        bool PerspectiveDepth(const XMFLOAT4X4& m, double& a, double& b)
        {
            int axis = 0;
            for (int i = 1; i < 3; ++i)
                if (std::abs(m.m[i][3]) > std::abs(m.m[axis][3])) axis = i;
            if (!(std::abs(m.m[axis][3]) > 0.5f))
                return false;
            a = double(m.m[axis][2]) / m.m[axis][3];
            b = m._43 - a * m._44;
            if (!std::isfinite(b) || !((a >= 0.99999 && a < 1.1 && b < -0.01) ||
                                       (a <= 0.00001 && a > -0.1 && b > 0.01)))
                return false;
            for (int i = 0; i < 3; ++i)
                if (!(std::abs(m.m[i][2] - a * m.m[i][3]) < 2e-7)) return false;
            return true;
        }

        bool SceneDepthProjection(const ExternalRenderParams& p, double& a, double& b, bool requireD24)
        {
            ComPtr<ID3D11Resource> src;
            return SceneDepthViews(p, src, requireD24) && PerspectiveDepth(p.viewProj, a, b) &&
                   (!requireD24 || b < 0);
        }

        bool IsZeroMatrix(const XMFLOAT4X4& M)
        {
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    if (M.m[r][c] != 0.0f) {
                        return false;
                    }
                }
            }
            return true;
        }

        std::uint32_t PackHalf2(float a, float b)
        {
            return static_cast<std::uint32_t>(PackedVector::XMConvertFloatToHalf(a)) |
                   (static_cast<std::uint32_t>(PackedVector::XMConvertFloatToHalf(b)) << 16u);
        }

        constexpr std::uint32_t kZeroWord = 0u;
        constexpr std::uint8_t kBucketDoubleSided = 1u;
        constexpr std::uint8_t kBucketAlphaTest = 2u;

        constexpr float kSkyColor[4] = { 0.62f, 0.69f, 0.78f, 1.0f };
        constexpr float kOverdrawClear[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

        struct MergedSphere
        {
            float c[3] = { 0.0f, 0.0f, 0.0f };
            float r = 0.0f;
        };

        // Strictly conservative upward sphere radius inflation for snapped bitstream geometry (spec §2.4).
        inline float InflateSnappedRadiusUp(float r, std::int8_t posExp) noexcept
        {
            if (!std::isfinite(r)) return r;
            const double step = static_cast<double>(BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(posExp)));
            const double exact = static_cast<double>(r) + 0.8660254037844387 * step;
            float f = static_cast<float>(exact);
            if (static_cast<double>(f) < exact) {
                f = std::nextafter(f, std::numeric_limits<float>::infinity());
            }
            return f;
        }
    }

    // =========================================================================================
    // DiskPageLoader: one background std::jthread reading exact {offset, length} ranges of .snan files with
    // positional ReadFile (OVERLAPPED offsets on synchronous FILE_FLAG_RANDOM_ACCESS handles: no shared file pointer,
    // no SetFilePointer races) through a bounded LRU cache of open read-only handles. The render thread only queues
    // requests and drains completed payloads; it never performs disk I/O.
    // =========================================================================================
    class DiskPageLoader
    {
    public:
        struct Request
        {
            std::uint32_t group = 0;
            DiskGroupPayloadRef ref{};
            TreeCanopy canopy{};
            std::uint32_t vertexBegin = 0;
            std::uint32_t triangleBegin = 0;
            bool encodeBitstream = false;
            std::int8_t posExp = 0;
            // Per cluster: payload-relative first vertex, vertex count, payload-relative first triangle, triangle count.
            std::vector<std::uint32_t> clusterSpans;
            // Per cluster LOD level (populated when encodeBitstream == true).
            std::vector<std::uint8_t> clusterLods;
            // Opt-in .snan v2 pre-encoded SNBC group read (zero worker re-encode!).
            bool isSnanV2Snbc = false;
            std::uint64_t snbcGroupFileOffset = 0;
            std::uint32_t snbcGroupWordCount = 0;
            std::vector<std::uint32_t> snbcClusterWordCounts;
            std::vector<std::uint32_t> snbcClusterPackedCounts;
        };

        struct Result
        {
            std::uint32_t group = 0;
            bool ok = false;
            bool bitstream = false;
            bool encodeRejected = false;
            std::vector<std::uint32_t> words;     // raw V+T words, or packed SNBC v1 cluster records
            std::vector<std::uint32_t> clusterOffsets; // [clusterCount + 1] word offsets (bitstream mode)
            std::uint32_t vertexBegin = 0;
            std::uint32_t vertexWords = 0;
            std::uint32_t triangleBegin = 0;
            std::uint64_t bytes = 0;              // requested raw size (matches diskInFlightBytes)
            double ms = 0.0;
            std::string error;
        };

        // workers: parallel positional reads keep an NVMe queue busy; each worker owns an LRU of maxHandles / workers
        // open handles (64 in total by default).
        DiskPageLoader(std::shared_ptr<const DiskBackingStore> store, std::uint32_t maxHandles, std::uint32_t workers)
            : m_store(std::move(store))
        {
            workers = std::clamp(workers, 1u, 16u);
            m_handlesPerWorker = std::max(maxHandles / workers, 1u);
            for (std::uint32_t w = 0; w < workers; ++w) {
                m_workers.emplace_back([this](std::stop_token stop) { Run(stop); });
            }
        }

        ~DiskPageLoader()
        {
            Stop();
            for (auto& w : m_workers) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }

        // A page reader owns its backing store and never references the
        // renderer or context. A slow filesystem must not hold up cell travel.
        static void Retire(std::unique_ptr<DiskPageLoader> loader)
        {
            loader->Stop();
            auto* raw = loader.release();
            if (!TrySubmitThreadpoolCallback(Destroy, raw, nullptr))
                delete raw; // Resource exhaustion: preserve ownership and join.
        }

        DiskPageLoader(const DiskPageLoader&) = delete;
        DiskPageLoader& operator=(const DiskPageLoader&) = delete;

        void Submit(Request&& request)
        {
            {
                std::scoped_lock lock(m_mutex);
                m_queue.push_back(std::move(request));
            }
            m_cv.notify_one();
        }

        void Drain(std::vector<Result>& out)
        {
            std::scoped_lock lock(m_mutex);
            for (auto& r : m_ready) {
                out.push_back(std::move(r));
            }
            m_ready.clear();
        }

        void WaitIdle()
        {
            std::unique_lock lock(m_mutex);
            m_idleCv.wait(lock, [&] { return m_queue.empty() && m_busy == 0; });
        }

        [[nodiscard]] std::uint32_t OpenHandles() const noexcept { return m_openHandles.load(std::memory_order_relaxed); }

    private:
        static void CALLBACK Destroy(PTP_CALLBACK_INSTANCE, void* raw) noexcept
        {
            delete static_cast<DiskPageLoader*>(raw);
        }

        void Stop()
        {
            for (auto& w : m_workers)
                if (w.request_stop()) CancelSynchronousIo(w.native_handle());
        }

        struct OpenFile
        {
            HANDLE handle = INVALID_HANDLE_VALUE;
            std::uint64_t lastUse = 0;
        };

        struct HandleCache
        {
            std::unordered_map<std::uint32_t, OpenFile> handles;
            std::uint64_t clock = 0;
        };

        void Run(std::stop_token stop)
        {
            HandleCache cache;   // worker-local: no locking, no shared file pointer
            while (!stop.stop_requested()) {
                Request req;
                {
                    std::unique_lock lock(m_mutex);
                    if (!m_cv.wait(lock, stop, [&] { return !m_queue.empty(); }) || stop.stop_requested()) {
                        break;   // stop requested
                    }
                    req = std::move(m_queue.front());
                    m_queue.pop_front();
                    ++m_busy;
                }
                Result res;
                try {
                    res = Execute(req, cache);
                } catch (const std::exception& error) {
                    res.group = req.group;
                    res.bytes = req.isSnanV2Snbc
                        ? (std::uint64_t(req.snbcGroupWordCount) * 4ull)
                        : (std::uint64_t(req.ref.vertexCount) * sizeof(SnanGpuVertex) +
                           std::uint64_t(req.ref.triangleCount) * 4u);
                    res.error = error.what();
                }
                {
                    std::scoped_lock lock(m_mutex);
                    m_ready.push_back(std::move(res));
                    --m_busy;
                }
                m_idleCv.notify_all();
            }
            for (auto& [file, h] : cache.handles) {
                CloseHandle(h.handle);
                m_openHandles.fetch_sub(1, std::memory_order_relaxed);
            }
            {
                std::scoped_lock lock(m_mutex);
                m_queue.clear();
            }
            m_idleCv.notify_all();
        }

        HANDLE Acquire(HandleCache& cache, std::uint32_t file, std::string& error)
        {
            ++cache.clock;
            if (const auto it = cache.handles.find(file); it != cache.handles.end()) {
                it->second.lastUse = cache.clock;
                return it->second.handle;
            }
            if (!m_store || file >= m_store->files.size()) {
                error = "disk file index " + std::to_string(file) + " out of range";
                return INVALID_HANDLE_VALUE;
            }
            if (cache.handles.size() >= m_handlesPerWorker) {
                auto victim = cache.handles.begin();
                for (auto it = cache.handles.begin(); it != cache.handles.end(); ++it) {
                    if (it->second.lastUse < victim->second.lastUse) {
                        victim = it;
                    }
                }
                CloseHandle(victim->second.handle);
                cache.handles.erase(victim);
                m_openHandles.fetch_sub(1, std::memory_order_relaxed);
            }
            const HANDLE h = CreateFileW(m_store->files[file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                error = "CreateFileW failed (" + std::to_string(GetLastError()) + ") for " + m_store->files[file].string();
                return INVALID_HANDLE_VALUE;
            }
            cache.handles.emplace(file, OpenFile{ h, cache.clock });
            m_openHandles.fetch_add(1, std::memory_order_relaxed);
            return h;
        }

        static bool ReadAt(HANDLE h, std::uint64_t offset, void* dst, std::uint32_t bytes, std::string& error)
        {
            auto* out = static_cast<std::uint8_t*>(dst);
            while (bytes > 0) {
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(offset & 0xFFFFFFFFull);
                ov.OffsetHigh = static_cast<DWORD>(offset >> 32u);
                DWORD got = 0;
                if (!ReadFile(h, out, bytes, &got, &ov) || got == 0) {
                    error = "ReadFile failed (" + std::to_string(GetLastError()) + ") at offset " + std::to_string(offset);
                    return false;
                }
                out += got;
                offset += got;
                bytes -= got;
            }
            return true;
        }

        Result Execute(const Request& req, HandleCache& cache)
        {
            const auto t0 = std::chrono::steady_clock::now();
            Result res;
            res.group = req.group;
            res.vertexBegin = req.vertexBegin;
            res.triangleBegin = req.triangleBegin;

            // Fast zero-reencode .snan v2 path: ONE contiguous read of the group's SNBC words + Layer-1 validation!
            if (req.isSnanV2Snbc) {
                const std::uint64_t snbcBytes = static_cast<std::uint64_t>(req.snbcGroupWordCount) * 4ull;
                res.bytes = snbcBytes;
                if (snbcBytes == 0ull || snbcBytes > (256ull << 20u)) {
                    res.error = "invalid .snan v2 SNBC group size";
                    return res;
                }
                const HANDLE h = Acquire(cache, req.ref.snanFileIndex, res.error);
                if (h == INVALID_HANDLE_VALUE) {
                    return res;
                }
                std::vector<std::uint32_t> snbcWords(req.snbcGroupWordCount);
                if (!ReadAt(h, req.snbcGroupFileOffset, snbcWords.data(), static_cast<std::uint32_t>(snbcBytes), res.error)) {
                    return res;
                }
                const std::size_t cc = req.snbcClusterWordCounts.size();
                if (cc == 0u || cc != req.snbcClusterPackedCounts.size()) {
                    res.error = "mismatched .snan v2 cluster metadata in disk request";
                    return res;
                }
                std::vector<std::uint32_t> offsets;
                offsets.reserve(cc + 1u);
                std::uint32_t cursor = 0u;
                for (std::size_t ci = 0; ci < cc; ++ci) {
                    const std::uint32_t wc = req.snbcClusterWordCounts[ci];
                    if (wc < kBitstreamFixedClusterHeaderWords || cursor > snbcWords.size() || wc > snbcWords.size() - cursor) {
                        res.encodeRejected = true;
                        res.error = ".snan v2 cluster span out of bounds";
                        return res;
                    }
                    const auto rec = std::span<const std::uint32_t>(snbcWords).subspan(cursor, wc);
                    std::uint32_t vc = 0u, tc = 0u, cw = 0u;
                    const std::uint32_t expVc = UnpackClusterVertexCount(req.snbcClusterPackedCounts[ci]);
                    const std::uint32_t expTc = UnpackClusterTriangleCount(req.snbcClusterPackedCounts[ci]);
                    if (!ValidateClusterBitstream(rec, &vc, &tc, &cw, &res.error) ||
                        cw != wc || vc != expVc || tc != expTc ||
                        static_cast<std::int8_t>((rec[0] >> 16u) & 0xFFu) != req.posExp) {
                        if (res.error.empty()) res.error = ".snan v2 cluster failed Layer-1 validation";
                        res.encodeRejected = true;
                        return res;
                    }
                    offsets.push_back(cursor);
                    cursor += wc;
                }
                if (cursor != snbcWords.size()) {
                    res.encodeRejected = true;
                    res.error = ".snan v2 group word count disagrees with cluster sum";
                    return res;
                }
                offsets.push_back(cursor);
                if (req.encodeBitstream) {
                    // Direct GPU bitstream / Tier-1 path: ZERO worker re-encode and ZERO CPU decode!
                    res.words = std::move(snbcWords);
                    res.clusterOffsets = std::move(offsets);
                    res.bitstream = true;
                } else {
                    // CPU-decode fallback for default-OFF uncompressed pool reading .snan v2.
                    BitstreamCanopyParams cpParams{};
                    const BitstreamCanopyParams* cpPtr = nullptr;
                    if (req.canopy.density > 0.f) {
                        std::copy_n(req.canopy.center, 3, cpParams.center);
                        std::copy_n(req.canopy.inverse, 3, cpParams.inverse);
                        cpParams.density = req.canopy.density;
                        cpPtr = &cpParams;
                    }
                    std::vector<SnanGpuVertex> groupV, decV;
                    std::vector<std::uint32_t> groupT, decT;
                    for (std::size_t ci = 0; ci < cc; ++ci) {
                        const auto rec = std::span<const std::uint32_t>(snbcWords).subspan(offsets[ci], offsets[ci + 1u] - offsets[ci]);
                        if (!DecodeClusterBitstream(rec, decV, decT, cpPtr, &res.error)) {
                            res.encodeRejected = true;
                            return res;
                        }
                        groupV.insert(groupV.end(), decV.begin(), decV.end());
                        groupT.insert(groupT.end(), decT.begin(), decT.end());
                    }
                    res.vertexWords = static_cast<std::uint32_t>(groupV.size() * 8u);
                    res.words.resize(res.vertexWords + groupT.size());
                    if (!groupV.empty()) std::memcpy(res.words.data(), groupV.data(), groupV.size() * sizeof(SnanGpuVertex));
                    if (!groupT.empty()) std::memcpy(res.words.data() + res.vertexWords, groupT.data(), groupT.size() * 4u);
                    res.bitstream = false;
                }
                res.ok = true;
                res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return res;
            }

            res.vertexWords = req.ref.vertexCount * 8u;
            const std::uint64_t vBytes = static_cast<std::uint64_t>(req.ref.vertexCount) * sizeof(SnanGpuVertex);
            const std::uint64_t tBytes = static_cast<std::uint64_t>(req.ref.triangleCount) * 4u;
            res.bytes = vBytes + tBytes;   // requested size (the in-flight charge), also on failure
            if (vBytes + tBytes > (1ull << 30u)) {
                res.error = "disk payload too large";
                return res;
            }
            res.words.resize(static_cast<std::size_t>((vBytes + tBytes) / 4u));
            const HANDLE h = Acquire(cache, req.ref.snanFileIndex, res.error);
            if (h == INVALID_HANDLE_VALUE ||
                (vBytes && !ReadAt(h, req.ref.vertexFileByteOffset, res.words.data(), static_cast<std::uint32_t>(vBytes), res.error)) ||
                (tBytes && !ReadAt(h, req.ref.triangleFileByteOffset, res.words.data() + res.vertexWords, static_cast<std::uint32_t>(tBytes), res.error))) {
                res.words.clear();
                res.words.shrink_to_fit();
                return res;
            }
            // Structural validation off the render thread: every local index must address the cluster's own vertices.
            const std::size_t triWords = res.words.size() - res.vertexWords;
            for (std::size_t i = 0; i + 3 < req.clusterSpans.size(); i += 4) {
                const std::uint32_t relV = req.clusterSpans[i + 0], vc = req.clusterSpans[i + 1];
                const std::uint32_t relT = req.clusterSpans[i + 2], tc = req.clusterSpans[i + 3];
                if (static_cast<std::uint64_t>(relV) + vc > req.ref.vertexCount || static_cast<std::uint64_t>(relT) + tc > triWords) {
                    res.error = "cluster span outside the disk payload";
                    res.words.clear();
                    return res;
                }
                std::uint32_t* tris = res.words.data() + res.vertexWords + relT;
                for (std::uint32_t t = 0; t < tc; ++t) {
                    const std::uint32_t tri = tris[t];
                    if ((tri & 0xFFu) >= vc || ((tri >> 8u) & 0xFFu) >= vc || ((tri >> 16u) & 0xFFu) >= vc) {
                        tris[t] = 0u;   // degenerate: corrupt index never reaches another slot's vertices
                    }
                }
            }
            // Apply the same attenuation as the pinned roots, off the render thread (raw path),
            // or encode & strictly validate SNBC v1 cluster bitstreams off the render thread (bitstream path).
            if (req.encodeBitstream) {
                static_assert(sizeof(SnanGpuVertex) == 32);
                const std::size_t clusterCount = req.clusterSpans.size() / 4u;
                std::vector<std::uint32_t> encodedWords;
                std::vector<std::uint32_t> offsets;
                offsets.reserve(clusterCount + 1u);
                BitstreamEncodeConfig encCfg{};
                encCfg.profile = BitstreamProfile::HighPrecision;
                encCfg.stripAuxCanopyBits = (req.canopy.density > 0.f);
                std::vector<std::uint32_t> rec;
                for (std::size_t ci = 0; ci < clusterCount; ++ci) {
                    const std::uint32_t relV = req.clusterSpans[ci * 4u + 0u];
                    const std::uint32_t vc = req.clusterSpans[ci * 4u + 1u];
                    const std::uint32_t relT = req.clusterSpans[ci * 4u + 2u];
                    const std::uint32_t tc = req.clusterSpans[ci * 4u + 3u];
                    const std::uint8_t lod = ci < req.clusterLods.size() ? req.clusterLods[ci] : 0u;
                    const auto* verts = reinterpret_cast<const SnanGpuVertex*>(res.words.data() + static_cast<std::size_t>(relV) * 8u);
                    const std::uint32_t* tris = res.words.data() + res.vertexWords + relT;
                    std::uint32_t vCheck = 0u, tCheck = 0u, wCheck = 0u;
                    if (!EncodeClusterBitstream(std::span<const SnanGpuVertex>(verts, vc),
                                                std::span<const std::uint32_t>(tris, tc),
                                                req.posExp, lod, encCfg, rec, nullptr, &res.error) ||
                        !ValidateClusterBitstream(rec, &vCheck, &tCheck, &wCheck, &res.error) ||
                        vCheck != vc || tCheck != tc || wCheck != rec.size()) {
                        if (res.error.empty()) res.error = "bitstream encode/validate failed on disk group";
                        res.encodeRejected = true;
                        res.words.clear();
                        res.words.shrink_to_fit();
                        return res;
                    }
                    offsets.push_back(static_cast<std::uint32_t>(encodedWords.size()));
                    encodedWords.insert(encodedWords.end(), rec.begin(), rec.end());
                }
                offsets.push_back(static_cast<std::uint32_t>(encodedWords.size()));
                res.words = std::move(encodedWords);
                res.clusterOffsets = std::move(offsets);
                res.bitstream = true;
            } else if (req.canopy.density > 0.f) {
                static_assert(sizeof(SnanGpuVertex) == 32 && offsetof(SnanGpuVertex, pos) == 0 &&
                              offsetof(SnanGpuVertex, aux) == 28);
                for (std::size_t i = 0; i < res.vertexWords; i += 8) {
                    auto* v = res.words.data() + i;
                    v[7] = req.canopy.Encode(std::bit_cast<float>(v[0]), std::bit_cast<float>(v[1]),
                                             std::bit_cast<float>(v[2]), v[7]);
                }
            }
            res.ok = true;
            res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        std::shared_ptr<const DiskBackingStore> m_store;
        std::uint32_t m_handlesPerWorker = 16;
        std::mutex m_mutex;
        std::condition_variable_any m_cv;
        std::condition_variable_any m_idleCv;
        std::deque<Request> m_queue;
        std::vector<Result> m_ready;
        std::uint32_t m_busy = 0;
        std::atomic<std::uint32_t> m_openHandles{ 0 };
        std::vector<std::jthread> m_workers;   // last member: joined before the state above is destroyed
    };

    bool ExternalRenderParams::ReversedSceneDepth() const
    {
        double a{}, b{};
        return PerspectiveDepth(viewProj, a, b) && b > 0;
    }

    D3D11NaniteRenderer::D3D11NaniteRenderer() = default;

    bool D3D11NaniteRenderer::CompileCachedShaderFile(const std::filesystem::path& shaderDir, const wchar_t* file,
                                                      const char* entry, const char* target,
                                                      const D3D_SHADER_MACRO* macros,
                                                      std::vector<std::uint8_t>& outBytecode, std::string* outError)
    {
        outBytecode.clear();
        if (shaderDir.empty() || !file || !entry || !target) {
            if (outError) *outError = "Invalid shader compile arguments.";
            return false;
        }
        const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        std::vector<std::pair<const char*, const char*>> macroPairs;
        if (macros) {
            for (const D3D_SHADER_MACRO* m = macros; m->Name != nullptr; ++m) {
                macroPairs.emplace_back(m->Name, m->Definition ? m->Definition : "");
            }
        }
        std::unordered_map<std::wstring, std::uint64_t> dirHashes;
        std::string dirFingerprint;
        std::string scanErr;
        if (!ScanShaderDirectory(shaderDir, false, dirHashes, dirFingerprint, &scanErr)) {
            dirFingerprint.clear();
        }
        ShaderBytecodeKey key;
        if (!dirFingerprint.empty()) {
            key = MakeShaderCacheKey(dirFingerprint, file, {}, entry, target, macroPairs, flags);
            if (auto cached = GetShaderBytecodeCache().Find(key)) {
                outBytecode = *cached;
                return true;
            }
        }
        const std::filesystem::path path = shaderDir / file;
        ComPtr<ID3DBlob> blob, errors;
        const HRESULT hr = D3DCompileFromFile(path.c_str(), macros, D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, target,
                                              flags, 0, blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
        if (FAILED(hr) || !blob || blob->GetBufferSize() == 0) {
            std::string msg = "Shader compilation failed: " + path.string() + " [" + entry + " / " + target + "] " + HrToString(hr);
            if (errors && errors->GetBufferPointer()) {
                msg += "\n";
                msg.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
            }
            if (outError) *outError = msg;
            return false;
        }
        const auto* begin = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
        outBytecode.assign(begin, begin + blob->GetBufferSize());
        if (!dirFingerprint.empty()) {
            GetShaderBytecodeCache().Store(std::move(key), std::make_shared<const std::vector<std::uint8_t>>(outBytecode));
        }
        return true;
    }

    D3D11NaniteRenderer::~D3D11NaniteRenderer()
    {
        Shutdown();
    }

    // =========================================================================================
    // Initialization / teardown
    // =========================================================================================
    bool D3D11NaniteRenderer::Initialize(const RendererConfig& config, std::string* outError, ID3D11Device* headlessDevice)
    {
        Shutdown();
        m_config = config;
        SetGeometryStreamingMB(config.geometryPoolMB, config.streamBudgetMBPerFrame);
        m_external = false;
        m_shaderDir = StandaloneShaders(SNAN_SHADER_DIR);
        m_width = std::max(config.width, 1u);
        m_height = std::max(config.height, 1u);

        if (!CreateDevice(outError, headlessDevice) || !InitializeCommon(outError)) {
            Shutdown();
            return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::InitializeExternal(ID3D11Device* borrowedDevice, ID3D11DeviceContext* borrowedContext,
        const RendererConfig& config, const std::filesystem::path& shaderDir, std::string* outError)
    {
        Shutdown();
        if (!borrowedDevice || !borrowedContext) {
            SetError(outError, "InitializeExternal requires a device and an immediate context.");
            return false;
        }
        if (borrowedDevice->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) {
            SetError(outError, "InitializeExternal requires feature level 11_0.");
            return false;
        }
        m_config = config;
        m_config.hwnd = nullptr;
        SetGeometryStreamingMB(config.geometryPoolMB, config.streamBudgetMBPerFrame);
        m_external = true;
        m_shaderDir = shaderDir;
        m_device = borrowedDevice;
        m_context = borrowedContext;
        m_width = std::max(config.width, 1u);
        m_height = std::max(config.height, 1u);

        ComPtr<IDXGIDevice> dxgiDevice;
        ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(m_device.As(&dxgiDevice)) && SUCCEEDED(dxgiDevice->GetAdapter(&adapter))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                m_adapterName = WideToUtf8(desc.Description);
                m_config.ApplyIndexBudget(desc.DedicatedVideoMemory, QueryVideoMemory().budget);
            }
        }
        if (!InitializeCommon(outError)) {
            Shutdown();
            return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::InitializeCommon(std::string* outError)
    {
        // Work allocation selects the indexed or vertex-pulled shader variant.
        if (!CreateWorkBuffers(outError) ||
            !CompileShaders(outError) ||
            !CreateStaticResources(outError) ||
            !CreateSizeDependentResources(outError) ||
            !CreateDepthResources(true, outError)) {
            return false;
        }
        m_viewW = m_width;
        m_viewH = m_height;
        ForgetHiZ();
        return true;
    }

    void D3D11NaniteRenderer::Shutdown()
    {
        if (m_context && !m_external) {
            m_context->ClearState();
            m_context->Flush();
        }
        for (auto& slot : m_querySlots) {
            slot = QuerySlot{};
        }
        m_skippedMain = {};
        m_deferReadbacks = false;
        m_latestMainStats = {};
        ClearGrass();
        ReleaseSceneBuffers();
        ReleaseUnifiedVisResources();
        if (m_materialStream) {
            m_materialStream->Shutdown();
            m_materialStream.reset();
        }
        for (auto& ps : m_psStreamLit) ps.Reset();
        m_psStreamNativeMaterial.Reset();
        for (auto& ps : m_psStreamVisResolve) ps.Reset();
        for (auto& ps : m_psStreamVisResolveMasked) ps.Reset();
        for (auto& row : m_psStreamVisBinResolve)
            for (auto& ps : row) ps.Reset();
        m_streamedMaterialsActive = false;
        m_streamedMaterialsShadersCompiled = false;
        m_materialStreamInitFailed = false;
        m_diffuseAtlasDim = 128u;
        m_normalAtlasDim = 128u;
        for (GpuBuffer* b : { &m_workState, &m_stats, &m_candidates, &m_clusterScratch,
                              &m_phase2Instances, &m_indirectArgs, &m_visibleTris, &m_swSurvivors, &m_visDepth, &m_visPayload, &m_visPacked }) {
            *b = GpuBuffer{};
        }
        m_csStreamScatter.Reset();
        m_csBitstreamDecode.Reset();
        m_bitstreamFallbackReason.clear();
        m_streamBitstreamCmds = GpuBuffer{};
        m_bitstreamTiming = {};
        m_bitstreamTimingCursor = 0;
        m_bitstreamTimingLastFrame = 0;
        m_shaderHashes.clear();
        m_grassCb.Reset();
        m_csGrassCull.Reset();
        m_csGrassArgs.Reset();
        m_csGrassCardArgs.Reset();
        m_csGrassCardScatter.Reset();
        m_vsGrass.Reset();
        m_vsIndexedGrass.Reset();
        m_vsGrassLod.Reset();
        m_psGrassLod[0].Reset();
        m_psGrassLod[1].Reset();
        m_psGrass[0].Reset();
        m_psGrass[1].Reset();
        m_hiz = {};
        m_depthSrv.Reset();
        m_depthDsv.Reset();
        m_depthTex.Reset();
        m_colorRtv.Reset();
        m_colorTex.Reset();
        m_distantColorSrv.Reset();
        m_distantColorRtv.Reset();
        m_distantColorTex.Reset();
        m_inspection = {};
        m_distantNormalSrv.Reset();
        m_distantNormalRtv.Reset();
        m_distantNormalTex.Reset();
        m_diffuseAtlasSrv.Reset();
        m_overflowAtlasSrv.Reset();
        SetNormalAtlas(nullptr);
        SetGlowAtlas(nullptr);
        ClearFxCatalog();
        SetTerrain({});
        SetCellWater({});
        m_land.reset();
        m_virtualTerrain.reset();
        m_vsFx.Reset();
        m_psFx.Reset();
        m_fxCb.Reset();
        m_fxCullCb.Reset();
        m_csFxCull.Reset();
        m_hiddenFormIdSet.clear();
        for (auto& ps : m_psGlowBlit)
            ps.Reset();
        m_fallbackGlowSrv.Reset();
        m_fallbackGlowTex.Reset();
        m_fallbackAtlasSrv.Reset();
        m_fallbackAtlasTex.Reset();
        m_samplerLinearWrap.Reset();
        m_samplerLinearClamp.Reset();
        for (auto& sampler : m_opaqueSamplers)
            sampler.Reset();
        m_bsAdditive.Reset();
        m_bsFxAlpha.Reset();
        m_bsFxAdditive.Reset();
        m_bsOpaque.Reset();
        m_bsMultiply.Reset();
        m_bsMinRed.Reset();
        m_nativeSunCb.Reset();
        m_bsWaterHorizon.Reset();
        m_bsNearFog.Reset();
        m_bsDissolve.Reset();
        m_ownedRtv.Reset();
        m_ownedSrv.Reset();
        m_lateSceneDepth.Reset();
        m_latePostZ.Reset();
        m_lateColor.Reset();
        m_capturedColor.Reset();
        m_beforeFog.Reset();
        m_beforeFogSrv.Reset();
        m_beforeFogFormat = DXGI_FORMAT_UNKNOWN;
        m_ownedWidth = m_ownedHeight = 0;
        for (auto& row : m_psWithOwnership)
            for (auto& ps : row)
                ps.Reset();
        for (auto& row : m_psNativeTies)
            for (auto& ps : row)
                ps.Reset();
        for (auto& row : m_psNativeTiesWithOwnership)
            for (auto& ps : row)
                ps.Reset();
        m_psNativeTieDepth.Reset();
        m_csNativeTies.Reset();
        m_nativeTiesActive = false;
        m_psScreenShade.Reset();
        m_psScreenShadeNear.Reset();
        m_nearShadowCb.Reset();
        m_samplerShadowCmp.Reset();
        m_reuse.reset();
        m_reusing = m_reuseFailed = false;
        m_psWaterHorizon.Reset();
        m_psImageFog.Reset();
        m_psMaskedFog.Reset();
        m_csCompareRGB.Reset();
        m_csFogBackdrop.Reset();
        m_fogBackdropSrv.Reset();
        m_fogBackdropUav.Reset();
        m_fogBackdropReady = m_fogBackdropUnavailable = false;
        m_packedMaskSrv.Reset();
        m_packedMaskUav.Reset();
        m_maskWidth = m_maskHeight = 0;
        m_maskedFog = m_fogMaskFits = m_maskUnavailable = false;
        m_imageFogCb.Reset();
        m_dsDisabled.Reset();
        m_dsReadOnlyStandard.Reset();
        m_dsReadOnlyReverse.Reset();
        m_dsStandardLessEqual.Reset();
        m_dsStandard.Reset();
        m_dsReverseEqual.Reset();
        m_dsReverse.Reset();
        m_rsCullNoneAlpha.Reset();
        m_rsCullNoneCCWAlpha.Reset();
        m_rsCullBackCCWAlpha.Reset();
        m_rsCullBackCWAlpha.Reset();
        m_rsCullNone.Reset();
        m_rsCullNoneCCW.Reset();
        m_rsCullBackCCW.Reset();
        m_rsCullBackCW.Reset();
        m_compositeCb.Reset();
        m_drawCb.Reset();
        m_emittanceCb.Reset();
        m_emittanceDirty = true;
        m_dispatchCb.Reset();
        m_frameCb.Reset();
        for (auto& row : m_psDraw) {
            for (auto& ps : row) {
                ps.Reset();
            }
        }
        m_psCellHistory.Reset();
        m_psCellBlend.Reset();
        m_cellHistory = {};
        m_psDepthCopy.Reset();
        m_psVisibleDepth.Reset();
        m_psVisibleCopy.Reset();
        for (auto& row : m_psComposite) {
            for (auto& ps : row) {
                ps.Reset();
            }
        }
        m_vsFullscreen.Reset();
        for (auto& vs : m_vsDraw) vs.Reset();
        for (auto& vs : m_vsLit) vs.Reset();
        m_wpo.Reset();
        m_wpoCutoffActive = false;
        for (auto& row : m_psLit)
            for (auto& shader : row) shader.Reset();
        m_csHiZReduce.Reset();
        m_csHiZPair.Reset();
        m_csHybridCull.Reset();
        m_csCoverageCull.Reset();
        m_csHybridPrefix.Reset();
        m_csEmitCovered.Reset();
        m_csSwDepth.Reset();
        m_csSwPayload.Reset();
        m_csSwPacked.Reset();
        m_csHybridCullMasked.Reset();
        m_csHybridPrefixMasked.Reset();
        m_csSwDepthMasked.Reset();
        m_csSwPayloadMasked.Reset();
        m_csSwPackedMasked.Reset();
        m_nvapiProbed = m_nvapiMaskedProbed = m_swMaskedProbed = m_swMaskedCompiled = m_swMaskedPending = m_packedRaster = m_indexedCoverage = false;
        ++m_shaderReloadGeneration;
        for (auto& ps : m_psVisResolve) ps.Reset();
        for (auto& ps : m_psVisResolveMasked) ps.Reset();
        for (auto& row : m_psInspect) for (auto& ps : row) ps.Reset();
        for (auto& ps : m_psInspectResolve) ps.Reset();
        for (auto& ps : m_psInspectResolveMasked) ps.Reset();
        m_psWipe.Reset();
        m_softwareRaster = m_softwareRasterMasked = false;
        m_csEmitTriangles.Reset();
        m_csBucketPrefix.Reset();
        m_csClusterCull.Reset();
        m_csGroupCull.Reset();
        m_csBvhInstanceCull.Reset();
        m_csBvhBuildArgs.Reset();
        m_csBvhTraverse.Reset();
        m_bvhNodes = {};
        m_bvhRoots = {};
        m_assetBvhMeta = {};
        m_bvhIndirectArgs = {};
        m_bvhStats = {};
        m_bvhStatsStaging.Reset();
        m_bvhShadersCompiled = false;
        m_bvhSceneReady = false;
        m_bvhRanLastFrame = false;
        m_gpuBvhActiveThisFrame = false;
        m_gpuBvhMinClustersActive = 0u;
        m_bvhEligibleAssets = 0u;
        m_bvhFallbackReason.clear();
        m_csSunCull.Reset();
        m_csSunCount.Reset();
        m_csSunArgs.Reset();
        m_vsSun.Reset();
        m_psSun.Reset();
        m_psSunRange.Reset();
        m_csSunDagInstCull.Reset();
        m_csSunDagBuildArgs.Reset();
        m_csSunDagGroupCull.Reset();
        m_csSunDagPrefixArgs.Reset();
        m_csSunDagCoarseFallback.Reset();
        m_csSunDagFinalizeRetry.Reset();
        m_csSunDagEmitIndices.Reset();
        m_vsSunDagDepth.Reset();
        m_vsSunDagAlpha.Reset();
        m_psSunDagAlpha.Reset();
        m_sunDagShadersCompiled = false;
        m_sunDagShadersFailed = false;
        m_sunDagLastError.clear();
        m_csBuildArgs.Reset();
        m_csInstanceCull.Reset();
        m_csPredict.Reset();
        m_csOriginals.Reset();
        m_backBufferRtv.Reset();
        m_backBuffer.Reset();
        m_swapChain.Reset();
        m_context.Reset();
        m_device.Reset();
        m_external = false;
        m_sceneCommitted = false;
        ++m_sceneGeneration;
        m_instanceCount = 0;
        ForgetHiZ();
        m_frameIndex = 0;
        m_rejectedMain.reset();
        m_rejectedWorldMap.reset();
        m_latestStats = {};
        m_latestTimings = {};
    }

    bool D3D11NaniteRenderer::CreateDevice(std::string* outError, ID3D11Device* headlessDevice)
    {
        if (headlessDevice) {
            if (m_config.hwnd || m_config.enableDebugLayer || headlessDevice->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_0) {
                SetError(outError, "Reusing a device requires a headless configuration, no debug layer request and feature level 11_0.");
                return false;
            }
            m_device = headlessDevice;
            m_device->GetImmediateContext(m_context.ReleaseAndGetAddressOf());
            m_context->ClearState();
        } else {
            UINT flags = m_config.enableDebugLayer ? UINT(D3D11_CREATE_DEVICE_DEBUG) : 0u;
            const HRESULT hr = CreateStandaloneDevice(flags, m_device.ReleaseAndGetAddressOf(), m_context.ReleaseAndGetAddressOf());
            if (hr == DXGI_ERROR_NOT_FOUND) {
                SetError(outError, "SNAN_ADAPTER did not match a hardware adapter. Use its exact DXGI name.");
                return false;
            }
            if (FAILED(hr)) {
                SetError(outError, std::string(standaloneWarpOnly ? "D3D11CreateDevice(WARP)" : "D3D11CreateDevice(HARDWARE)") +
                                       " failed: " + HrToString(hr));
                return false;
            }
        }

        ComPtr<IDXGIDevice> dxgiDevice;
        ComPtr<IDXGIAdapter> adapter;
        if (SUCCEEDED(m_device.As(&dxgiDevice)) && SUCCEEDED(dxgiDevice->GetAdapter(&adapter))) {
            DXGI_ADAPTER_DESC desc{};
            if (SUCCEEDED(adapter->GetDesc(&desc))) {
                m_adapterName = WideToUtf8(desc.Description);
            }
        }

        if (m_config.hwnd) {
            ComPtr<IDXGIFactory2> factory;
            if (!adapter || FAILED(adapter->GetParent(IID_PPV_ARGS(&factory)))) {
                SetError(outError, "Failed to obtain IDXGIFactory2.");
                return false;
            }
            DXGI_SWAP_CHAIN_DESC1 sd{};
            sd.Width = m_width;
            sd.Height = m_height;
            sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            sd.SampleDesc.Count = 1;
            sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
            sd.BufferCount = 2;
            sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
            const HRESULT hr = factory->CreateSwapChainForHwnd(m_device.Get(), m_config.hwnd, &sd, nullptr, nullptr, m_swapChain.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, "CreateSwapChainForHwnd failed: " + HrToString(hr));
                return false;
            }
            factory->MakeWindowAssociation(m_config.hwnd, DXGI_MWA_NO_ALT_ENTER);
        }
        return true;
    }

    namespace
    {
        constexpr bool IsSupportedHdrTarget(DXGI_FORMAT format) noexcept
        {
            return format == DXGI_FORMAT_R16G16B16A16_FLOAT || format == DXGI_FORMAT_R11G11B10_FLOAT;
        }
    }

    bool D3D11NaniteRenderer::ReloadShaders(std::string* outError)
    {
        if (!m_device || m_shaderDir.empty()) {
            SetError(outError, "Renderer device or shader directory not initialized.");
            return false;
        }
        const bool ok = CompileShaders(outError);
        if (ok) {
            m_csSunDagInstCull.Reset();
            m_csSunDagBuildArgs.Reset();
            m_csSunDagGroupCull.Reset();
            m_csSunDagPrefixArgs.Reset();
            m_csSunDagCoarseFallback.Reset();
            m_csSunDagFinalizeRetry.Reset();
            m_csSunDagEmitIndices.Reset();
            m_vsSunDagDepth.Reset();
            m_vsSunDagAlpha.Reset();
            m_psSunDagAlpha.Reset();
            m_sunDagShadersCompiled = false;
            m_sunDagShadersFailed = false;
        }
        return ok;
    }

    bool D3D11NaniteRenderer::CompileShaders(std::string* outError)
    {
        std::unordered_map<std::wstring, std::uint64_t> newHashes;
        std::string dirFingerprint;
        if (!ScanShaderDirectory(m_shaderDir, m_virtualTerrain != nullptr, newHashes, dirFingerprint, outError))
            return false;

        bool headersChanged = m_shaderHashes.empty();
        if (!headersChanged) {
            for (const auto& [name, h] : newHashes) {
                if (name.ends_with(L".hlsli") && name != L"VirtualTerrainMaterial.hlsli") {
                    const auto it = m_shaderHashes.find(name);
                    if (it == m_shaderHashes.end() || it->second != h) {
                        headersChanged = true;
                        break;
                    }
                }
            }
        }
        if (!headersChanged) {
            for (const auto& [name, _] : m_shaderHashes) {
                if (name.ends_with(L".hlsli") && name != L"VirtualTerrainMaterial.hlsli" && !newHashes.contains(name)) {
                    headersChanged = true;
                    break;
                }
            }
        }

        enum class ShaderKind { CS, VS, PS };
        struct ShaderJob {
            ShaderKind kind{};
            const wchar_t* file{};
            std::string_view source; // Instead of the file.
            const char* entry{};
            const char* target{};
            std::vector<std::pair<const char*, const char*>> macros;
            ComPtr<ID3D11ComputeShader>* dstCs{};
            ComPtr<ID3D11VertexShader>* dstVs{};
            ComPtr<ID3D11PixelShader>* dstPs{};
            ShaderBytecodePtr bytecode;
            ShaderBytecodeKey cacheKey;
            bool canCache{};
            std::string error;
        };

        const char* indexedVal = m_config.indexedObjects ? "1" : "0";
        const char* grassStatsVal = m_config.collectGrassStats ? "1" : "0";
        const auto indexWindows = std::to_string(m_config.compactIndexWindows);
        std::vector<ShaderJob> jobs;
        jobs.reserve(60);

        auto shouldCompile = [&](const wchar_t* file) -> bool {
            if (headersChanged) return true;
            const std::wstring key(file);
            const auto newIt = newHashes.find(key);
            const auto oldIt = m_shaderHashes.find(key);
            return newIt == newHashes.end() || oldIt == m_shaderHashes.end() || newIt->second != oldIt->second;
        };

        auto addCs = [&](const wchar_t* file, const char* entry, ComPtr<ID3D11ComputeShader>& dst, const char* feature = nullptr) {
            if (!shouldCompile(file)) return;
            ShaderJob j{ShaderKind::CS, file, {}, entry, "cs_5_0", {{"NANITE_INDEXED", indexedVal}, {"GRASS_STATS", grassStatsVal}}, std::addressof(dst), nullptr, nullptr};
            if (m_config.compactWorkBuffers) j.macros.emplace_back("NANITE_COMPACT_INDEX", indexWindows.c_str());
            if (m_config.reuseGrass) j.macros.emplace_back("NANITE_REUSE", "1");
            if (feature) j.macros.emplace_back(feature, "1");
            jobs.push_back(std::move(j));
        };
        auto addVs = [&](const wchar_t* file, const char* entry, ComPtr<ID3D11VertexShader>& dst, bool lit = false, bool alpha = false,
                         const char* feature = nullptr) {
            if (!shouldCompile(file)) return;
            ShaderJob j{ShaderKind::VS, file, {}, entry, "vs_5_0",
                        {{"NANITE_INDEXED", indexedVal}, {"NANITE_LIT_MAIN", lit ? "1" : "0"}, {"NANITE_ALPHA_TEST", alpha ? "1" : "0"}},
                        nullptr, std::addressof(dst), nullptr};
            if (feature) j.macros.emplace_back(feature, "1");
            jobs.push_back(std::move(j));
        };
        const bool drawChanged = shouldCompile(L"NaniteDraw.hlsl");
        auto addPs = [&](const wchar_t* file, const char* entry, const char* defA, bool a, const char* defB, bool b,
                         ComPtr<ID3D11PixelShader>& dst, const char* feature = nullptr, const char* second = nullptr) {
            if (!shouldCompile(file) && !(drawChanged && std::wstring_view(file) == L"NaniteVisResolve.hlsl")) return;
            ShaderJob j{ShaderKind::PS, file, {}, entry, "ps_5_0", {{defA, a ? "1" : "0"}, {defB, b ? "1" : "0"}}, nullptr, nullptr, std::addressof(dst)};
            if (feature) j.macros.emplace_back(feature, "1");
            if (second) j.macros.emplace_back(second, "1");
            jobs.push_back(std::move(j));
        };

        addCs(L"NaniteCullCS.hlsl", "InstanceCullCS", m_csInstanceCull);
        addCs(L"NaniteCullCS.hlsl", "PredictGroupsCS", m_csPredict);
        addCs(L"NaniteCullCS.hlsl", "OriginalCullCS", m_csOriginals);
        addCs(L"NaniteComposite.hlsl", "CSCompareRGB", m_csCompareRGB, "FOG_MASK_COMPUTE");
        addCs(L"NaniteComposite.hlsl", "CSFogBackdrop", m_csFogBackdrop, "FOG_BACKDROP_COMPUTE");
        addCs(L"NaniteComposite.hlsl", "CSNativeTies", m_csNativeTies, "FOG_MASK_COMPUTE");
        addCs(L"NaniteCullCS.hlsl", "BuildArgsCS", m_csBuildArgs);
        addCs(L"NaniteCullCS.hlsl", "GroupCullCS", m_csGroupCull);
        addCs(L"DistantSun.hlsl", "CSSunCount", m_csSunCount);
        addCs(L"DistantSun.hlsl", "CSSunCull", m_csSunCull);
        addCs(L"DistantSun.hlsl", "CSSunArgs", m_csSunArgs);
        addVs(L"DistantSun.hlsl", "VSSun", m_vsSun);
        addPs(L"DistantSun.hlsl", "PSSun", "NANITE_GBUFFER", false, "NANITE_ALPHA_TEST", true, m_psSun);
        addPs(L"DistantSun.hlsl", "PSSunRange", "NANITE_GBUFFER", false, "NANITE_ALPHA_TEST", false, m_psSunRange);
        addPs(L"NativeSunMask.hlsl", "PSNativeSun", "NANITE_GBUFFER", false, "NANITE_ALPHA_TEST", false, m_psNativeSun);
        addPs(L"NativeSunMask.hlsl", "PSCoarseGround", "NANITE_GBUFFER", false, "NANITE_ALPHA_TEST", false, m_psCoarseGround);
        addCs(L"NaniteCullCS.hlsl", "ClusterCullCS", m_csClusterCull);
        addCs(L"NaniteCullCS.hlsl", "BucketPrefixCS", m_csBucketPrefix);
        addCs(L"NaniteCullCS.hlsl", "EmitTrianglesCS", m_csEmitTriangles);
        addCs(L"NaniteCullCS.hlsl", "ClusterCullCS", m_csHybridCull, "NANITE_HYBRID");
        addCs(L"NaniteCullCS.hlsl", "BucketPrefixCS", m_csHybridPrefix, "NANITE_HYBRID");
        if (m_config.indexedObjects) {
            addCs(L"NaniteCullCS.hlsl", "ClusterCullCS", m_csCoverageCull, "NANITE_INDEX_COVERAGE");
            addCs(L"NaniteSwRasterCS.hlsl", "EmitCoveredCS", m_csEmitCovered, "SW_COVERAGE");
        }
        addCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", m_csSwDepth);
        addCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", m_csSwPayload, "SW_PAYLOAD");
        // VisResolve includes the draw shader, including on hot reload.
        for (int i = 0; i < 3; ++i)
            addPs(L"NaniteVisResolve.hlsl", "VisResolvePS", "NANITE_GBUFFER", i != 0, "NANITE_MATERIAL", i == 2, m_psVisResolve[i]);
        addPs(L"NaniteComposite.hlsl", "PSInspection", "INSPECTION_WIPE", true, "COMPOSITE_NORMAL", false, m_psWipe);
        for (int material = 0; material < 2; ++material) {
            addPs(L"NaniteVisResolve.hlsl", "VisResolvePS", "NANITE_GBUFFER", true, "NANITE_MATERIAL", material != 0,
                  m_psInspectResolve[material], "NANITE_INSPECT");
            for (int alpha = 0; alpha < 2; ++alpha)
                addPs(L"NaniteDraw.hlsl", "PSMain", "NANITE_GBUFFER", true, "NANITE_ALPHA_TEST", alpha != 0,
                      m_psInspect[material][alpha], "NANITE_INSPECT", material ? "NANITE_MATERIAL" : nullptr);
        }
        addCs(L"HiZBuildCS.hlsl", "HiZPairCS", m_csHiZPair);
        addCs(L"HiZBuildCS.hlsl", "HiZReduceCS", m_csHiZReduce);
        addCs(L"StreamScatterCS.hlsl", "StreamScatterCS", m_csStreamScatter);
        addCs(L"NativeDepthCS.hlsl", "NativeDepthCS", m_csNativeDepth[0]);
        addCs(L"NativeDepthCS.hlsl", "NativeDepthCS", m_csNativeDepth[1], "REVERSE_Z");
        addCs(L"NaniteGrass.hlsl", "CSGrassCull", m_csGrassCull);
        addCs(L"NaniteGrass.hlsl", "CSGrassCardArgs", m_csGrassCardArgs, "GRASS_CARD_COMPACTION");
        addCs(L"NaniteGrass.hlsl", "CSGrassCardScatter", m_csGrassCardScatter, "GRASS_CARD_COMPACTION");
        addCs(L"NaniteGrass.hlsl", "CSGrassArgs", m_csGrassArgs);

        addVs(L"NaniteComposite.hlsl", "VSFullscreen", m_vsFullscreen);
        addVs(L"NaniteDraw.hlsl", "VSMain", m_vsDraw[0]);
        addVs(L"NaniteDraw.hlsl", "VSMain", m_vsDraw[1], false, true);
        addVs(L"NaniteDraw.hlsl", "VSMain", m_vsLit[0], true);
        addVs(L"NaniteDraw.hlsl", "VSMain", m_vsLit[1], true, true);
        addPs(L"NaniteComposite.hlsl", "PSDepthCopy", "COMPOSITE_NORMAL", false, "COMPOSITE_MOTION", false, m_psDepthCopy);
        addPs(L"CellTransition.hlsl", "PSRecord", "RECORD", true, "RESERVED", false, m_psCellHistory);
        addPs(L"CellTransition.hlsl", "PSBlend", "RECORD", false, "RESERVED", false, m_psCellBlend);
        addPs(L"NaniteComposite.hlsl", "PSVisibleDepth", "COMPOSITE_NORMAL", false, "COMPOSITE_MOTION", false, m_psVisibleDepth);
        addPs(L"NaniteComposite.hlsl", "PSVisibleCopy", "COMPOSITE_NORMAL", false, "COMPOSITE_MOTION", false, m_psVisibleCopy);
        addPs(L"NaniteComposite.hlsl", "PSDepthCopy", "COMPOSITE_NORMAL", false, "COMPOSITE_MOTION", false, m_psNativeTieDepth, "PACKED_PRECHECK");
        addPs(L"NaniteComposite.hlsl", "PSScreenShade", "SCREEN_SHADE", true, "COMPOSITE_NORMAL", false, m_psScreenShade);
        addPs(L"NaniteComposite.hlsl", "PSScreenShade", "SCREEN_SHADE", true, "COMPOSITE_NORMAL", false, m_psScreenShadeNear, "SCREEN_SHADE_NEAR_SHADOWS");
        addPs(L"NaniteComposite.hlsl", "PSRepair", "REPAIR_WATER_HORIZON", true, "COMPOSITE_NORMAL", false, m_psWaterHorizon);
        addPs(L"NaniteComposite.hlsl", "PSRepair", "REPAIR_WATER_HORIZON", true, "MATCH_IMAGE_FOG", true, m_psImageFog);
        addPs(L"NaniteComposite.hlsl", "PSRepair", "REPAIR_WATER_HORIZON", true, "MATCH_IMAGE_FOG", true, m_psMaskedFog, "PACKED_PRECHECK");
        addVs(L"NaniteGrass.hlsl", "VSGrass", m_vsGrass);
        addVs(L"NaniteGrass.hlsl", "VSIndexedGrass", m_vsIndexedGrass);
        addVs(L"NaniteGrass.hlsl", "VSGrassLod", m_vsGrassLod);
        addVs(L"NaniteFx.hlsl", "VSMain", m_vsFx);
        addCs(L"NaniteFx.hlsl", "CSCullFx", m_csFxCull, "FX_CULL");
        addPs(L"NaniteFx.hlsl", "PSMain", "FX_PASS", true, "FX_RESERVED", false, m_psFx);
        addPs(L"NaniteGrass.hlsl", "PSGrassLod", "GRASS_GBUFFER", false, "GRASS_RESERVED", false, m_psGrassLod[0]);
        addPs(L"NaniteGrass.hlsl", "PSGrassLod", "GRASS_GBUFFER", true, "GRASS_RESERVED", false, m_psGrassLod[1]);
        addPs(L"NaniteGrass.hlsl", "PSGrass", "GRASS_GBUFFER", false, "GRASS_RESERVED", false, m_psGrass[0]);
        addPs(L"NaniteGrass.hlsl", "PSGrass", "GRASS_GBUFFER", true, "GRASS_RESERVED", false, m_psGrass[1]);
        addPs(L"NaniteGrass.hlsl", "PSGrassMaterial", "GRASS_GBUFFER", true, "GRASS_MATERIAL", true, m_native.grassMaterial);
        addPs(L"NaniteGrass.hlsl", "PSGrassLod", "GRASS_GBUFFER", true, "GRASS_MATERIAL", true, m_native.grassLodMaterial);
        addVs(L"NaniteGrass.hlsl", "VSGrass", m_native.grassVs[0], false, false, "GRASS_MATERIAL");
        addVs(L"NaniteGrass.hlsl", "VSIndexedGrass", m_native.grassVs[1], false, false, "GRASS_MATERIAL");
        for (int a = 0; a < 2; ++a) {
            for (int g = m_external ? 1 : 0; g < 2; ++g)
                addPs(L"NaniteDraw.hlsl", "PSMain", "NANITE_GBUFFER", g != 0, "NANITE_ALPHA_TEST", a != 0,
                      m_psLit[g][a], "NANITE_LIT_MAIN");
            addPs(L"NaniteDraw.hlsl", "PSMain", "NANITE_GBUFFER", true, "NANITE_ALPHA_TEST", a != 0,
                  m_native.material[a], "NANITE_LIT_MAIN", "NANITE_MATERIAL");
        }
        for (int g = 0; g < 2; ++g) {
            for (int a = 0; a < 2; ++a) {
                addPs(L"NaniteDraw.hlsl", "PSMain", "NANITE_GBUFFER", g != 0, "NANITE_ALPHA_TEST", a != 0, m_psDraw[g][a]);
                addPs(L"NaniteComposite.hlsl", "PSComposite", "COMPOSITE_NORMAL", g != 0, "COMPOSITE_MOTION", a != 0, m_psComposite[g][a]);
                addPs(L"NaniteComposite.hlsl", "PSComposite", "COMPOSITE_NORMAL", g != 0, "COMPOSITE_MOTION", a != 0, m_psWithOwnership[g][a], "COMPOSITE_OWNERSHIP");
                addPs(L"NaniteComposite.hlsl", "PSComposite", "COMPOSITE_NORMAL", g != 0, "COMPOSITE_MOTION", a != 0, m_psNativeTies[g][a], "PACKED_PRECHECK");
                addPs(L"NaniteComposite.hlsl", "PSComposite", "COMPOSITE_NORMAL", g != 0, "COMPOSITE_MOTION", a != 0, m_psNativeTiesWithOwnership[g][a], "PACKED_PRECHECK", "COMPOSITE_OWNERSHIP");
            }
        }

        if (m_config.unifiedVisBuffer) {
            const bool visResolveDirty = drawChanged || shouldCompile(L"NaniteVisBinResolve.hlsl");
            const char* binNames[4] = { "0", "1", "2", "3" };
            auto addVisJob = [&](ShaderKind kind, const wchar_t* file, const char* entry, const char* target,
                                 std::vector<std::pair<const char*, const char*>> macros,
                                 ComPtr<ID3D11ComputeShader>* dstCs, ComPtr<ID3D11VertexShader>* dstVs,
                                 ComPtr<ID3D11PixelShader>* dstPs, bool force = false) {
                if (!force && !shouldCompile(file)) return;
                jobs.push_back(ShaderJob{ kind, file, {}, entry, target, std::move(macros), dstCs, dstVs, dstPs });
            };
            addVisJob(ShaderKind::VS, L"NaniteVisWrite.hlsl", "VisWriteVS", "vs_5_0", { { "NANITE_INDEXED", "1" } }, nullptr, std::addressof(m_vsVisWrite), nullptr);
            addVisJob(ShaderKind::PS, L"NaniteVisWrite.hlsl", "VisWritePS", "ps_5_0", { { "NANITE_INDEXED", "1" } }, nullptr, nullptr, std::addressof(m_psVisWrite));
            addVisJob(ShaderKind::PS, L"NaniteVisWrite.hlsl", "VisMergePS", "ps_5_0", { { "NANITE_INDEXED", "1" } }, nullptr, nullptr, std::addressof(m_psVisMerge));
            addVisJob(ShaderKind::CS, L"NaniteVisTileClassifyCS.hlsl", "VisTileClassifyCS", "cs_5_0", { { "NANITE_INDEXED", "1" } }, std::addressof(m_csVisTileClassify), nullptr, nullptr);
            addVisJob(ShaderKind::CS, L"NaniteVisTileClassifyCS.hlsl", "VisTileBuildArgsCS", "cs_5_0", { { "NANITE_INDEXED", "1" }, { "VIS_BUILD_ARGS", "1" } }, std::addressof(m_csVisTileBuildArgs), nullptr, nullptr);
            addVisJob(ShaderKind::VS, L"NaniteVisBinResolve.hlsl", "VisTileVS", "vs_5_0", { { "NANITE_INDEXED", "1" }, { "VIS_MATERIAL_BIN", "0" } }, nullptr, std::addressof(m_vsVisTile), nullptr, visResolveDirty);
            for (int b = 0; b < 4; ++b) {
                for (int mode = 0; mode < 3; ++mode) {
                    addVisJob(ShaderKind::PS, L"NaniteVisBinResolve.hlsl", "VisBinResolvePS", "ps_5_0",
                        { { "NANITE_INDEXED", "1" }, { "VIS_MATERIAL_BIN", binNames[b] },
                          { "NANITE_GBUFFER", mode != 0 ? "1" : "0" }, { "NANITE_MATERIAL", mode == 2 ? "1" : "0" } },
                        nullptr, nullptr, std::addressof(m_psVisBinResolve[b][mode]), visResolveDirty);
                }
                for (int mat = 0; mat < 2; ++mat) {
                    addVisJob(ShaderKind::PS, L"NaniteVisBinResolve.hlsl", "VisBinResolvePS", "ps_5_0",
                        { { "NANITE_INDEXED", "1" }, { "VIS_MATERIAL_BIN", binNames[b] },
                          { "NANITE_GBUFFER", "1" }, { "NANITE_MATERIAL", mat != 0 ? "1" : "0" }, { "NANITE_INSPECT", "1" } },
                        nullptr, nullptr, std::addressof(m_psVisBinInspect[b][mat]), visResolveDirty);
                }
            }
        }

        if (m_config.streamedMaterials) {
            const bool visLegacyDirty = drawChanged || shouldCompile(L"NaniteVisResolve.hlsl");
            const bool visResolveDirty = drawChanged || shouldCompile(L"NaniteVisBinResolve.hlsl");
            const char* binNames[4] = { "0", "1", "2", "3" };
            auto addStreamPs = [&](const wchar_t* file, const char* entry,
                                   std::vector<std::pair<const char*, const char*>> macros,
                                   ComPtr<ID3D11PixelShader>* dstPs, bool force = false) {
                if (!force && !shouldCompile(file)) return;
                jobs.push_back(ShaderJob{ ShaderKind::PS, file, {}, entry, "ps_5_0", std::move(macros), nullptr, nullptr, dstPs });
            };
            for (int g = 0; g < 2; ++g) {
                addStreamPs(L"NaniteDraw.hlsl", "PSMain",
                    { { "NANITE_GBUFFER", g != 0 ? "1" : "0" }, { "NANITE_ALPHA_TEST", "0" },
                      { "NANITE_LIT_MAIN", "1" }, { "NANITE_STREAMED_MATERIALS", "1" } },
                    std::addressof(m_psStreamLit[g]));
            }
            addStreamPs(L"NaniteDraw.hlsl", "PSMain",
                { { "NANITE_GBUFFER", "1" }, { "NANITE_ALPHA_TEST", "0" },
                  { "NANITE_LIT_MAIN", "1" }, { "NANITE_MATERIAL", "1" }, { "NANITE_STREAMED_MATERIALS", "1" } },
                std::addressof(m_psStreamNativeMaterial));
            for (int mode = 0; mode < 3; ++mode) {
                addStreamPs(L"NaniteVisResolve.hlsl", "VisResolvePS",
                    { { "NANITE_GBUFFER", mode != 0 ? "1" : "0" }, { "NANITE_MATERIAL", mode == 2 ? "1" : "0" },
                      { "NANITE_STREAMED_MATERIALS", "1" } },
                    std::addressof(m_psStreamVisResolve[mode]), visLegacyDirty);
            }
            if (m_config.unifiedVisBuffer) {
                for (int b = 0; b < 4; ++b) {
                    for (int mode = 0; mode < 3; ++mode) {
                        addStreamPs(L"NaniteVisBinResolve.hlsl", "VisBinResolvePS",
                            { { "NANITE_INDEXED", "1" }, { "VIS_MATERIAL_BIN", binNames[b] },
                              { "NANITE_GBUFFER", mode != 0 ? "1" : "0" }, { "NANITE_MATERIAL", mode == 2 ? "1" : "0" },
                              { "NANITE_STREAMED_MATERIALS", "1" } },
                            std::addressof(m_psStreamVisBinResolve[b][mode]), visResolveDirty);
                    }
                }
            }
        }

        if (m_config.gpuBvhCull) {
            if (shouldCompile(L"NaniteBvhCullCS.hlsl")) {
                const char* idxVal = m_config.indexedObjects ? "1" : "0";
                jobs.push_back(ShaderJob{ ShaderKind::CS, L"NaniteBvhCullCS.hlsl", {}, "BvhInstanceCullCS", "cs_5_0",
                    { { "NANITE_INDEXED", idxVal } }, std::addressof(m_csBvhInstanceCull), nullptr, nullptr });
                jobs.push_back(ShaderJob{ ShaderKind::CS, L"NaniteBvhCullCS.hlsl", {}, "BvhBuildArgsCS", "cs_5_0",
                    { { "NANITE_INDEXED", idxVal } }, std::addressof(m_csBvhBuildArgs), nullptr, nullptr });
                jobs.push_back(ShaderJob{ ShaderKind::CS, L"NaniteBvhCullCS.hlsl", {}, "BvhTraverseCS", "cs_5_0",
                    { { "NANITE_INDEXED", idxVal } }, std::addressof(m_csBvhTraverse), nullptr, nullptr });
            }
        }

        const bool reloadTerrain = m_virtualTerrain && (shouldCompile(L"VirtualTerrain.hlsl") ||
            (m_virtualTerrain->HasMaterials() && shouldCompile(L"VirtualTerrainMaterial.hlsli")));
        if (jobs.empty() && !reloadTerrain) {
            m_shaderHashes = std::move(newHashes);
            return true;
        }

        // Compile only dirty HLSL jobs that miss the content-hashed in-memory DXBC cache.
        const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        auto& bytecodeCache = GetShaderBytecodeCache();
        std::vector<std::size_t> missedJobs;
        missedJobs.reserve(jobs.size());
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            auto& j = jobs[i];
            j.canCache = !j.source.empty() || (!dirFingerprint.empty() && j.file && newHashes.contains(j.file));
            if (j.canCache) {
                j.cacheKey = MakeShaderCacheKey(dirFingerprint, j.file, j.source, j.entry, j.target, j.macros, flags);
                j.bytecode = bytecodeCache.Find(j.cacheKey);
            }
            if (!j.bytecode) missedJobs.push_back(i);
        }

        std::atomic<std::size_t> nextJob{0};
        const std::size_t workerCount = std::min<std::size_t>(
            missedJobs.size(), std::max<std::size_t>(1u, std::min<std::size_t>(8u, std::thread::hardware_concurrency())));
        auto worker = [&]() {
            for (;;) {
                const std::size_t missIdx = nextJob.fetch_add(1u, std::memory_order_relaxed);
                if (missIdx >= missedJobs.size()) break;
                auto& j = jobs[missedJobs[missIdx]];
                const std::wstring path = (m_shaderDir / j.file).wstring();
                std::vector<D3D_SHADER_MACRO> d3dMacros;
                d3dMacros.reserve(j.macros.size() + 1);
                for (const auto& [k, v] : j.macros) d3dMacros.push_back({k, v});
                d3dMacros.push_back({nullptr, nullptr});
                ComPtr<ID3DBlob> blob;
                ComPtr<ID3DBlob> errors;
                const HRESULT hr = j.source.empty() ?
                    D3DCompileFromFile(path.c_str(), d3dMacros.data(), D3D_COMPILE_STANDARD_FILE_INCLUDE, j.entry, j.target, flags, 0,
                                       blob.ReleaseAndGetAddressOf(), errors.GetAddressOf()) :
                    D3DCompile(j.source.data(), j.source.size(), nullptr, d3dMacros.data(), nullptr, j.entry, j.target, flags, 0,
                               blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
                if (FAILED(hr)) {
                    j.error = "Shader compilation failed: " + WideToUtf8(path.c_str()) + " [" + j.entry + " / " + j.target + "] " + HrToString(hr);
                    if (errors) {
                        j.error += "\n";
                        j.error.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                    }
                } else {
                    const auto* ptr = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
                    auto bytes = std::make_shared<std::vector<std::uint8_t>>(ptr, ptr + blob->GetBufferSize());
                    if (j.canCache) bytecodeCache.Store(j.cacheKey, bytes);
                    j.bytecode = std::move(bytes);
                }
            }
        };
        if (workerCount == 1u) {
            worker();
        } else if (workerCount > 1u) {
            std::vector<std::thread> pool;
            pool.reserve(workerCount - 1u);
            for (std::size_t i = 1; i < workerCount; ++i) pool.emplace_back(worker);
            worker();
            for (auto& t : pool) t.join();
        }
        for (const auto& j : jobs) {
            if (!j.error.empty()) {
                SetError(outError, j.error);
                return false;
            }
        }

        // Create D3D11 shader objects on the calling thread into temporary storage before atomic swap.
        std::vector<ComPtr<ID3D11ComputeShader>> createdCs(jobs.size());
        std::vector<ComPtr<ID3D11VertexShader>> createdVs(jobs.size());
        std::vector<ComPtr<ID3D11PixelShader>> createdPs(jobs.size());
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            HRESULT hr = S_OK;
            if (j.kind == ShaderKind::CS)
                hr = m_device->CreateComputeShader(j.bytecode->data(), j.bytecode->size(), nullptr, createdCs[i].GetAddressOf());
            else if (j.kind == ShaderKind::VS)
                hr = m_device->CreateVertexShader(j.bytecode->data(), j.bytecode->size(), nullptr, createdVs[i].GetAddressOf());
            else
                hr = m_device->CreatePixelShader(j.bytecode->data(), j.bytecode->size(), nullptr, createdPs[i].GetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, std::string("CreateShader failed for ") + j.entry + ": " + HrToString(hr));
                return false;
            }
        }

        if (reloadTerrain) {
            try {
                m_virtualTerrain->ReloadShaders(m_device.Get());
            } catch (const std::exception& e) {
                SetError(outError, e.what());
                return false;
            }
        }
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            auto& j = jobs[i];
            if (j.kind == ShaderKind::CS) *j.dstCs = std::move(createdCs[i]);
            else if (j.kind == ShaderKind::VS) *j.dstVs = std::move(createdVs[i]);
            else *j.dstPs = std::move(createdPs[i]);
        }
        if (m_config.unifiedVisBuffer) {
            m_unifiedVisShadersCompiled = true;
        }
        if (m_config.streamedMaterials) {
            m_streamedMaterialsShadersCompiled = true;
        }
        if (m_config.gpuBvhCull) {
            m_bvhShadersCompiled = true;
        }
        // Track 7 M2 / Next-Gen M2: Opt-in SNBC v1 GPU bitstream transcode shader (strictly NEVER compiled when both flags are false).
        // Non-fatal on error so CommitScene falls back cleanly to uncompressed streaming (spec §4.1).
        const bool wantBitstreamDecodeCs = m_config.naniteBitstreamCompression || m_config.compressedVramPool;
        if (wantBitstreamDecodeCs && (!m_csBitstreamDecode || shouldCompile(L"NaniteBitstreamDecodeCS.hlsl"))) {
            const wchar_t* bsFile = L"NaniteBitstreamDecodeCS.hlsl";
            const bool canCacheBs = !dirFingerprint.empty() && newHashes.contains(bsFile);
            const std::vector<std::pair<const char*, const char*>> emptyMacros;
            ShaderBytecodePtr bsBytecode;
            ShaderBytecodeKey bsKey{};
            if (canCacheBs) {
                bsKey = MakeShaderCacheKey(dirFingerprint, bsFile, {}, "BitstreamDecodeCS", "cs_5_0", emptyMacros, flags);
                bsBytecode = bytecodeCache.Find(bsKey);
            }
            std::string bsErr;
            if (!bsBytecode) {
                const std::wstring path = (m_shaderDir / bsFile).wstring();
                ComPtr<ID3DBlob> blob;
                ComPtr<ID3DBlob> errors;
                const HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                                      "BitstreamDecodeCS", "cs_5_0", flags, 0,
                                                      blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
                if (SUCCEEDED(hr)) {
                    const auto* ptr = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
                    bsBytecode = std::make_shared<std::vector<std::uint8_t>>(ptr, ptr + blob->GetBufferSize());
                    if (canCacheBs) bytecodeCache.Store(bsKey, bsBytecode);
                } else {
                    bsErr = "NaniteBitstreamDecodeCS.hlsl compile failed (" + HrToString(hr) + ")";
                    if (errors && errors->GetBufferSize() > 0) {
                        std::string msg(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                        while (!msg.empty() && (msg.back() == '\0' || msg.back() == '\r' || msg.back() == '\n')) msg.pop_back();
                        if (!msg.empty()) bsErr += ": " + msg;
                    }
                }
            }
            ComPtr<ID3D11ComputeShader> bsShader;
            if (bsBytecode) {
                const HRESULT hr = m_device->CreateComputeShader(bsBytecode->data(), bsBytecode->size(), nullptr,
                                                                 bsShader.GetAddressOf());
                if (SUCCEEDED(hr)) {
                    m_csBitstreamDecode = std::move(bsShader);
                    m_bitstreamFallbackReason.clear();
                } else {
                    if (!m_csBitstreamDecode) {
                        m_bitstreamFallbackReason = "NaniteBitstreamDecodeCS CreateComputeShader failed (" + HrToString(hr) + ")";
                        spdlog::warn("[NaniteBitstream] {}; falling back to uncompressed streaming.", m_bitstreamFallbackReason);
                    } else {
                        spdlog::warn("[NaniteBitstream] Shader reload CreateComputeShader failed ({}); keeping previous working shader.", HrToString(hr));
                    }
                }
            } else {
                if (!m_csBitstreamDecode) {
                    m_bitstreamFallbackReason = bsErr.empty() ? "NaniteBitstreamDecodeCS unavailable" : bsErr;
                    spdlog::warn("[NaniteBitstream] {}; falling back to uncompressed streaming.", m_bitstreamFallbackReason);
                } else {
                    spdlog::warn("[NaniteBitstream] Shader reload failed ({}); keeping previous working shader.", bsErr);
                }
            }
        } else if (!wantBitstreamDecodeCs) {
            m_csBitstreamDecode.Reset();
            m_bitstreamFallbackReason.clear();
        }

        // Next-Gen M2: Opt-in 2-tier compressed VRAM pool + GPU decoded active-cut LRU cache shaders (NEVER compiled when false).
        if (m_config.compressedVramPool && (!m_decodedCache.ShadersReady() || shouldCompile(L"NaniteDecodedCacheCS.hlsl"))) {
            const wchar_t* dcFile = L"NaniteDecodedCacheCS.hlsl";
            const bool canCacheDc = !dirFingerprint.empty() && newHashes.contains(dcFile);
            const std::vector<std::pair<const char*, const char*>> emptyMacros;
            struct DcEntry { const char* name; ComPtr<ID3D11ComputeShader>* dst; };
            std::array<DcEntry, 11> entries{{
                { "CompressedUploadCS", &m_decodedCache.csCompressedUpload },
                { "DecodedCacheResetPassCS", &m_decodedCache.csResetPass },
                { "DecodedCacheBuildCollectArgsCS", &m_decodedCache.csBuildCollectArgs },
                { "DecodedCacheCollectU4CS", &m_decodedCache.csCollectU4 },
                { "DecodedCacheCollectU2CS", &m_decodedCache.csCollectU2 },
                { "DecodedCacheBuildScanArgsCS", &m_decodedCache.csBuildScanArgs },
                { "DecodedCacheCountVictimsCS", &m_decodedCache.csCountVictims },
                { "DecodedCachePrefixVictimsCS", &m_decodedCache.csPrefixVictims },
                { "DecodedCacheGatherVictimsCS", &m_decodedCache.csGatherVictims },
                { "DecodedCacheAssignCS", &m_decodedCache.csAssign },
                { "DecodedCacheBuildDecodeArgsCS", &m_decodedCache.csBuildDecodeArgs }
            }};
            std::array<ComPtr<ID3D11ComputeShader>, 11> built{};
            std::string dcErr;
            bool dcOk = true;
            for (std::size_t ei = 0; ei < entries.size(); ++ei) {
                ShaderBytecodePtr bc;
                ShaderBytecodeKey key{};
                if (canCacheDc) {
                    key = MakeShaderCacheKey(dirFingerprint, dcFile, {}, entries[ei].name, "cs_5_0", emptyMacros, flags);
                    bc = bytecodeCache.Find(key);
                }
                if (!bc) {
                    const std::wstring path = (m_shaderDir / dcFile).wstring();
                    ComPtr<ID3DBlob> blob, errors;
                    const HRESULT hr = D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                                          entries[ei].name, "cs_5_0", flags, 0,
                                                          blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
                    if (SUCCEEDED(hr)) {
                        const auto* ptr = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
                        bc = std::make_shared<std::vector<std::uint8_t>>(ptr, ptr + blob->GetBufferSize());
                        if (canCacheDc) bytecodeCache.Store(key, bc);
                    } else {
                        dcErr = std::string("NaniteDecodedCacheCS.hlsl [") + entries[ei].name + "] failed (" + HrToString(hr) + ")";
                        if (errors && errors->GetBufferSize() > 0) {
                            dcErr += ": " + std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                        }
                        dcOk = false;
                        break;
                    }
                }
                const HRESULT hr = m_device->CreateComputeShader(bc->data(), bc->size(), nullptr, built[ei].GetAddressOf());
                if (FAILED(hr)) {
                    dcErr = std::string("CreateComputeShader failed for ") + entries[ei].name + " (" + HrToString(hr) + ")";
                    dcOk = false;
                    break;
                }
            }
            ComPtr<ID3D11Buffer> dcCb;
            if (dcOk) {
                D3D11_BUFFER_DESC cbd{};
                cbd.ByteWidth = sizeof(DecodedCacheConstants);
                cbd.Usage = D3D11_USAGE_DYNAMIC;
                cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
                cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
                const HRESULT hr = m_device->CreateBuffer(&cbd, nullptr, dcCb.GetAddressOf());
                if (FAILED(hr)) {
                    dcErr = "CreateBuffer(DecodedCacheCB) failed (" + HrToString(hr) + ")";
                    dcOk = false;
                }
            }
            if (dcOk) {
                for (std::size_t ei = 0; ei < entries.size(); ++ei) {
                    *entries[ei].dst = std::move(built[ei]);
                }
                m_decodedCache.cb = std::move(dcCb);
                m_compressedVramFallbackReason.clear();
            } else if (!m_decodedCache.ShadersReady()) {
                for (auto& e : entries) e.dst->Reset();
                m_decodedCache.cb.Reset();
                m_compressedVramFallbackReason = dcErr.empty() ? "NaniteDecodedCacheCS unavailable" : dcErr;
                spdlog::warn("[CompressedVramPool] {}; falling back to uncompressed streaming.", m_compressedVramFallbackReason);
            } else {
                spdlog::warn("[CompressedVramPool] Shader reload failed ({}); keeping previous working shaders.", dcErr);
            }
        } else if (!m_config.compressedVramPool) {
            m_decodedCache.csCompressedUpload.Reset();
            m_decodedCache.csResetPass.Reset();
            m_decodedCache.csBuildCollectArgs.Reset();
            m_decodedCache.csCollectU4.Reset();
            m_decodedCache.csCollectU2.Reset();
            m_decodedCache.csBuildScanArgs.Reset();
            m_decodedCache.csCountVictims.Reset();
            m_decodedCache.csPrefixVictims.Reset();
            m_decodedCache.csGatherVictims.Reset();
            m_decodedCache.csAssign.Reset();
            m_decodedCache.csBuildDecodeArgs.Reset();
            m_decodedCache.cb.Reset();
            m_compressedVramFallbackReason.clear();
        }
        m_distantSun.valid = false;
        bool swInvalidated = false;
        if (shouldCompile(L"NaniteSwRasterCS.hlsl")) {
            m_csSwPacked.Reset();
            m_nvapiProbed = false;
            m_nvapiMaskedProbed = false;
            swInvalidated = true;
        }
        const bool maskedSourcesChanged = headersChanged || shouldCompile(L"NaniteCullCS.hlsl") ||
            shouldCompile(L"NaniteSwRasterCS.hlsl") || shouldCompile(L"NaniteVisResolve.hlsl") || drawChanged;
        if (maskedSourcesChanged) {
            if (m_swMaskedCompiled || m_swMaskedProbed || m_swMaskedPending || m_nvapiMaskedProbed) {
                m_csHybridCullMasked.Reset();
                m_csHybridPrefixMasked.Reset();
                m_csSwDepthMasked.Reset();
                m_csSwPayloadMasked.Reset();
                m_csSwPackedMasked.Reset();
                for (auto& ps : m_psVisResolveMasked) ps.Reset();
                for (auto& ps : m_psStreamVisResolveMasked) ps.Reset();
                for (auto& ps : m_psInspectResolveMasked) ps.Reset();
                m_swMaskedCompiled = m_swMaskedProbed = m_swMaskedPending = m_nvapiMaskedProbed = false;
            }
            // Always bump generation when masked sources change so a previously failed async build retries on F8 (L2).
            swInvalidated = true;
        }
        if (swInvalidated) {
            ++m_shaderReloadGeneration;
        }
        if ((m_wpo.baseReady || m_wpo.failed) && (headersChanged || drawChanged || shouldCompile(L"NaniteCullCS.hlsl") ||
            shouldCompile(L"NaniteBvhCullCS.hlsl") || shouldCompile(L"NaniteSwRasterCS.hlsl") ||
            shouldCompile(L"NaniteVisResolve.hlsl") || shouldCompile(L"NaniteVisWrite.hlsl") ||
            shouldCompile(L"NaniteVisBinResolve.hlsl"))) {
            m_wpo.Reset();
        }
        m_shaderHashes = std::move(newHashes);
        if (m_config.prewarmWpoCutoff && !m_wpo.baseReady && !m_wpo.failed) {
            (void)EnsureWpoCutoffShaders(false, false, false, false, m_config.unifiedVisBuffer);
        }
        return true;
    }

    // Mirrors FxCullCB. The FX pass reuses the completed object draws' scratch and args.
    struct FxCullConstants
    {
        XMFLOAT4X4 viewProj;
        XMFLOAT3 origin;
        UINT reversed;
        XMFLOAT2 size, corner;
        struct Batch {
            XMFLOAT3 lo;
            UINT first;
            XMFLOAT3 hi;
            UINT count;
            UINT indices, offset, pad[2];
        } batches[64];
    };
    static_assert(sizeof(FxCullConstants) == 96 + 64 * 48 && args::kSizeBytes >= 64 * 20);

    bool D3D11NaniteRenderer::CreateStaticResources(std::string* outError)
    {
        auto makeCb = [&](UINT bytes, ComPtr<ID3D11Buffer>& out) -> bool {
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = (bytes + 15u) & ~15u;
            d.Usage = D3D11_USAGE_DYNAMIC;
            d.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            return SUCCEEDED(m_device->CreateBuffer(&d, nullptr, out.ReleaseAndGetAddressOf()));
        };
        if (!makeCb(sizeof(NaniteFrameConstants), m_frameCb) ||
            !makeCb(sizeof(NaniteDispatchConstants), m_dispatchCb) ||
            !makeCb(sizeof(NaniteDrawConstants), m_drawCb) ||
            !makeCb(sizeof(XMFLOAT4) * 256u, m_emittanceCb) ||
            !makeCb(sizeof(NaniteCompositeConstants), m_compositeCb) ||
            !makeCb(sizeof(NativeNearShadowCB), m_nearShadowCb) ||
            !makeCb(sizeof(NativeFogInput::Constants), m_imageFogCb) ||
            !makeCb(sizeof(GrassConstants), m_grassCb) ||
            !makeCb(sizeof(FxPassConstants), m_fxCb) ||
            !makeCb(sizeof(FxCullConstants), m_fxCullCb)) {
            SetError(outError, "Failed to create constant buffers.");
            return false;
        }

        D3D11_RASTERIZER_DESC rd{};
        rd.FillMode = D3D11_FILL_SOLID;
        rd.CullMode = D3D11_CULL_BACK;
        // Generator, Stage 0 and real Skyrim .nif data share one convention: the outward normal is cross(b-a, c-a)
        // (counter-clockwise seen from outside in Skyrim's right-handed Z-up world). Whether that projects CW or CCW
        // depends on the view-projection (mirrored LH view, RH view, water reflection), so both states exist and
        // ProjectionKeepsCounterClockwise() picks one per pass.
        rd.FrontCounterClockwise = FALSE;
        rd.DepthClipEnable = TRUE;
        HRESULT hr = m_device->CreateRasterizerState(&rd, m_rsCullBackCW.ReleaseAndGetAddressOf());
        rd.FrontCounterClockwise = TRUE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullBackCCW.ReleaseAndGetAddressOf());
        }
        rd.FrontCounterClockwise = FALSE;
        rd.CullMode = D3D11_CULL_NONE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullNone.ReleaseAndGetAddressOf());
        }
        // SV_IsFrontFace still uses the rasterizer winding when both sides are visible.
        rd.FrontCounterClockwise = TRUE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullNoneCCW.ReleaseAndGetAddressOf());
        }
        // Constant ULP-only Reverse-Z bias for alpha-tested buckets: beats exact coplanar opaque
        // wall/moss/plaster decals (~0.006u at d=10,000, <0.001 D24 code) without shifting grazing
        // roofs/wall caps out of CSNativeTies or pulling interior decals through roof geometry.
        rd.DepthBias = 8;
        rd.SlopeScaledDepthBias = 0.0f;
        rd.DepthBiasClamp = 0.0f;
        rd.CullMode = D3D11_CULL_BACK;
        rd.FrontCounterClockwise = FALSE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullBackCWAlpha.ReleaseAndGetAddressOf());
        }
        rd.FrontCounterClockwise = TRUE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullBackCCWAlpha.ReleaseAndGetAddressOf());
        }
        rd.FrontCounterClockwise = FALSE;
        rd.CullMode = D3D11_CULL_NONE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullNoneAlpha.ReleaseAndGetAddressOf());
        }
        rd.FrontCounterClockwise = TRUE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateRasterizerState(&rd, m_rsCullNoneCCWAlpha.ReleaseAndGetAddressOf());
        }

        D3D11_DEPTH_STENCIL_DESC dd{};
        dd.DepthEnable = TRUE;
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
        dd.DepthFunc = D3D11_COMPARISON_GREATER;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsReverse.ReleaseAndGetAddressOf());
        }
        dd.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsReverseEqual.ReleaseAndGetAddressOf());
        }
        dd.DepthFunc = D3D11_COMPARISON_LESS;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsStandard.ReleaseAndGetAddressOf());
        }
        dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsStandardLessEqual.ReleaseAndGetAddressOf());
        }
        dd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
        dd.DepthEnable = TRUE;
        dd.DepthFunc = D3D11_COMPARISON_GREATER_EQUAL;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsReadOnlyReverse.ReleaseAndGetAddressOf());
        }
        dd.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsReadOnlyStandard.ReleaseAndGetAddressOf());
        }
        dd.DepthEnable = FALSE;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateDepthStencilState(&dd, m_dsDisabled.ReleaseAndGetAddressOf());
        }

        D3D11_BLEND_DESC bd{};
        bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateBlendState(&bd, m_bsOpaque.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            D3D11_BLEND_DESC water{};
            auto& rt = water.RenderTarget[0];
            rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
            hr = m_device->CreateBlendState(&water, m_bsWaterHorizon.ReleaseAndGetAddressOf());
            // Optional RGB blend over the native image pass. Alpha never changes.
            rt.BlendEnable = TRUE;
            rt.SrcBlend = D3D11_BLEND_SRC_ALPHA;
            rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
            rt.SrcBlendAlpha = D3D11_BLEND_ONE;
            rt.DestBlendAlpha = D3D11_BLEND_ZERO;
            rt.BlendOp = rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
            m_device->CreateBlendState(&water, m_bsNearFog.ReleaseAndGetAddressOf());
            {
                auto dissolve = water;
                dissolve.IndependentBlendEnable = TRUE;
                for (int i = 1; i < 8; ++i) dissolve.RenderTarget[i] = bd.RenderTarget[0];
                dissolve.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
                dissolve.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
                dissolve.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_MAX;
                m_device->CreateBlendState(&dissolve, m_bsDissolve.ReleaseAndGetAddressOf());
            }
            rt.SrcBlend = D3D11_BLEND_ZERO;
            rt.DestBlend = D3D11_BLEND_SRC_COLOR;
            m_device->CreateBlendState(&water, m_bsMultiply.ReleaseAndGetAddressOf());
            rt.SrcBlend = rt.DestBlend = D3D11_BLEND_ONE;
            rt.BlendOp = D3D11_BLEND_OP_MIN;
            rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED;
            m_device->CreateBlendState(&water, m_bsMinRed.ReleaseAndGetAddressOf());
        }
        bd.RenderTarget[0].BlendEnable = TRUE;
        bd.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
        bd.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
        bd.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
        bd.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ZERO;
        bd.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateBlendState(&bd, m_bsAdditive.ReleaseAndGetAddressOf());
        }
        {
            D3D11_BLEND_DESC fxb{};
            auto& rt = fxb.RenderTarget[0];
            rt.BlendEnable = TRUE;
            rt.SrcBlend = D3D11_BLEND_SRC_ALPHA;
            rt.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
            rt.BlendOp = D3D11_BLEND_OP_ADD;
            rt.SrcBlendAlpha = D3D11_BLEND_ONE;
            rt.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
            rt.BlendOpAlpha = D3D11_BLEND_OP_ADD;
            rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
            if (SUCCEEDED(hr)) {
                hr = m_device->CreateBlendState(&fxb, m_bsFxAlpha.ReleaseAndGetAddressOf());
            }
            rt.DestBlend = D3D11_BLEND_ONE;
            rt.DestBlendAlpha = D3D11_BLEND_ONE;
            if (SUCCEEDED(hr)) {
                hr = m_device->CreateBlendState(&fxb, m_bsFxAdditive.ReleaseAndGetAddressOf());
            }
        }
        D3D11_SAMPLER_DESC smp{};
        smp.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        smp.AddressU = smp.AddressV = smp.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
        smp.ComparisonFunc = D3D11_COMPARISON_NEVER;
        smp.MaxLOD = D3D11_FLOAT32_MAX;
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateSamplerState(&smp, m_samplerLinearWrap.ReleaseAndGetAddressOf());
            D3D11_SAMPLER_DESC clampSmp = smp;
            clampSmp.AddressU = clampSmp.AddressV = clampSmp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
            if (SUCCEEDED(hr)) {
                hr = m_device->CreateSamplerState(&clampSmp, m_samplerLinearClamp.ReleaseAndGetAddressOf());
            }
            D3D11_SAMPLER_DESC cmpSmp{};
            cmpSmp.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
            cmpSmp.AddressU = cmpSmp.AddressV = cmpSmp.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
            cmpSmp.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
            cmpSmp.MaxLOD = D3D11_FLOAT32_MAX;
            m_device->CreateSamplerState(&cmpSmp, m_samplerShadowCmp.ReleaseAndGetAddressOf());
            // Optional samplers are independent of the alpha-test path. Fall back
            // to the base filter if the device sampler budget is exhausted.
            smp.Filter = D3D11_FILTER_ANISOTROPIC;
            smp.MaxAnisotropy = 4;
            for (UINT i = 0; i < 2; ++i) {
                smp.MipLODBias = i == 1 ? -0.5849625f : 0.0f;
                m_device->CreateSamplerState(&smp, m_opaqueSamplers[i].ReleaseAndGetAddressOf());
            }
        }

        // 1x1 white single-slice Texture2DArray: t10 is always valid even without a baked atlas.
        D3D11_TEXTURE2D_DESC wd{};
        wd.Width = wd.Height = 1;
        wd.MipLevels = 1;
        wd.ArraySize = 1;
        wd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        wd.SampleDesc.Count = 1;
        wd.Usage = D3D11_USAGE_IMMUTABLE;
        wd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const std::uint32_t white = 0xFFFFFFFFu;
        const D3D11_SUBRESOURCE_DATA wdata{ &white, 4u, 4u };
        if (SUCCEEDED(hr)) {
            hr = m_device->CreateTexture2D(&wd, &wdata, m_fallbackAtlasTex.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            D3D11_SHADER_RESOURCE_VIEW_DESC wv{};
            wv.Format = wd.Format;
            wv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            wv.Texture2DArray.MipLevels = 1;
            wv.Texture2DArray.ArraySize = 1;
            hr = m_device->CreateShaderResourceView(m_fallbackAtlasTex.Get(), &wv, m_fallbackAtlasSrv.ReleaseAndGetAddressOf());
        }
        // 1x1 2-slice fallback GlowAtlas: slice 0 = black (unlit), slice 1 = white (synthetic tests).
        if (SUCCEEDED(hr)) {
            D3D11_TEXTURE2D_DESC gd = wd;
            gd.ArraySize = 2;
            const std::uint32_t black = 0x00000000u;
            const D3D11_SUBRESOURCE_DATA gdata[2] = { { &black, 4u, 4u }, { &white, 4u, 4u } };
            hr = m_device->CreateTexture2D(&gd, gdata, m_fallbackGlowTex.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            D3D11_SHADER_RESOURCE_VIEW_DESC gv{};
            gv.Format = wd.Format;
            gv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            gv.Texture2DArray.MipLevels = 1;
            gv.Texture2DArray.ArraySize = 2;
            hr = m_device->CreateShaderResourceView(m_fallbackGlowTex.Get(), &gv, m_fallbackGlowSrv.ReleaseAndGetAddressOf());
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create pipeline state objects: " + HrToString(hr));
            return false;
        }

        for (auto& slot : m_querySlots) {
            D3D11_QUERY_DESC qd{};
            qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
            if (FAILED(m_device->CreateQuery(&qd, slot.disjoint.ReleaseAndGetAddressOf()))) {
                SetError(outError, "Failed to create timestamp-disjoint query.");
                return false;
            }
            qd.Query = D3D11_QUERY_TIMESTAMP;
            auto allocate = [&](auto& stamps) {
                for (auto& q : stamps)
                    if (FAILED(m_device->CreateQuery(&qd, q.ReleaseAndGetAddressOf()))) return false;
                return true;
            };
            if (!allocate(slot.stamps) || (m_config.profileRaster && !m_external && !allocate(slot.rasterStamps))) {
                SetError(outError, "Failed to create timestamp query.");
                return false;
            }
        }
        auto createStaging = [&](QuerySlot& slot) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = kStatCount * 4u;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(m_device->CreateBuffer(&sd, nullptr, slot.statsStaging.ReleaseAndGetAddressOf()))) {
                SetError(outError, "Failed to create stats staging buffer.");
                return false;
            }
            return true;
        };
        for (auto& slot : m_querySlots)
            if (!createStaging(slot)) return false;
        for (auto& slot : m_skippedMain) {
            slot.externalMain = slot.safetyOnly = true;
            if (!createStaging(slot)) return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::CreateStructuredBuffer(GpuBuffer& out, std::uint32_t stride, std::uint32_t count, const void* data, bool uav, std::string* outError)
    {
        out = GpuBuffer{};
        const std::uint32_t elements = std::max(count, 1u);
        const std::uint64_t bytes = static_cast<std::uint64_t>(stride) * elements;
        if (bytes > 0xFFFFFFFFull) {
            SetError(outError, "Structured buffer exceeds 4 GB.");
            return false;
        }
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = static_cast<UINT>(bytes);
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u);
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        d.StructureByteStride = stride;

        std::vector<std::uint8_t> zeros;
        D3D11_SUBRESOURCE_DATA init{};
        if (data && count > 0) {
            init.pSysMem = data;
        } else if (data) {
            zeros.resize(static_cast<std::size_t>(bytes), 0u);
            init.pSysMem = zeros.data();
        }
        HRESULT hr = m_device->CreateBuffer(&d, init.pSysMem ? &init : nullptr, out.buffer.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, "CreateBuffer(structured, " + std::to_string(bytes) + " bytes) failed: " + HrToString(hr));
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
        sd.Format = DXGI_FORMAT_UNKNOWN;
        sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        sd.Buffer.FirstElement = 0;
        sd.Buffer.NumElements = elements;
        hr = m_device->CreateShaderResourceView(out.buffer.Get(), &sd, out.srv.ReleaseAndGetAddressOf());
        if (SUCCEEDED(hr) && uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_UNKNOWN;
            ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            ud.Buffer.FirstElement = 0;
            ud.Buffer.NumElements = elements;
            hr = m_device->CreateUnorderedAccessView(out.buffer.Get(), &ud, out.uav.ReleaseAndGetAddressOf());
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create structured buffer views: " + HrToString(hr));
            return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::CreateRawBuffer(GpuBuffer& out, std::uint32_t bytes, bool uav, bool srv, bool indirectArgs, std::string* outError, bool indexBuffer)
    {
        out = GpuBuffer{};
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = (bytes + 15u) & ~15u;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = (uav ? D3D11_BIND_UNORDERED_ACCESS : 0u) | (srv ? D3D11_BIND_SHADER_RESOURCE : 0u);
        if (indexBuffer) d.BindFlags |= D3D11_BIND_INDEX_BUFFER;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS | (indirectArgs ? D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS : 0u);
        std::vector<std::uint8_t> zeros(indexBuffer ? 0u : d.ByteWidth, 0u);
        D3D11_SUBRESOURCE_DATA init{ zeros.data(), 0, 0 };
        HRESULT hr = m_device->CreateBuffer(&d, indexBuffer ? nullptr : &init, out.buffer.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, "CreateBuffer(raw) failed: " + HrToString(hr));
            return false;
        }
        if (srv) {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = DXGI_FORMAT_R32_TYPELESS;
            sd.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
            sd.BufferEx.FirstElement = 0;
            sd.BufferEx.NumElements = d.ByteWidth / 4u;
            sd.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
            hr = m_device->CreateShaderResourceView(out.buffer.Get(), &sd, out.srv.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr) && uav) {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R32_TYPELESS;
            ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            ud.Buffer.FirstElement = 0;
            ud.Buffer.NumElements = d.ByteWidth / 4u;
            ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
            hr = m_device->CreateUnorderedAccessView(out.buffer.Get(), &ud, out.uav.ReleaseAndGetAddressOf());
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create raw buffer views: " + HrToString(hr));
            return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::CreateWorkBuffers(std::string* outError)
    {
        const auto& c = m_config;
        if (c.chunkCapacity == 0 || c.candidateCapacity == 0 || c.survivorCapacity == 0 || c.visibleTriangleCapacity == 0) {
            SetError(outError, "Work buffer capacities must be non-zero.");
            return false;
        }
        // Retain the 64M logical maximum and 384 MiB physical maximum.
        constexpr auto maxWindow = 32u << 20;
        const bool requestedWindows = c.indexedObjects && c.compactWorkBuffers;
        if (requestedWindows && c.compactIndexWindows != 2 && c.compactIndexWindows != 4 && c.compactIndexWindows != 8) {
            SetError(outError, "Expected 2, 4 or 8 index windows.");
            return false;
        }
        m_config.indexedObjects = c.indexedObjects && c.survivorCapacity <= (1u << 21) &&
            c.visibleTriangleCapacity <= 2u * maxWindow && c.PhysicalTriangleCapacity() <= maxWindow &&
            CreateRawBuffer(m_visibleTris, 12u * c.PhysicalTriangleCapacity(), true, false, false, nullptr, true);
        if (!c.indexedObjects) {
            m_config.compactWorkBuffers = false;
            // Vertex pulling has one window. Don't retry a failed 384 MiB
            // allocation with an even larger buffer. Keep overflow checks live.
            if (requestedWindows) m_config.visibleTriangleCapacity = std::min(c.visibleTriangleCapacity, maxWindow);
        }
        if (!c.indexedObjects && !CreateStructuredBuffer(m_visibleTris, 8u, c.visibleTriangleCapacity, nullptr, true, outError))
            return false;

        // GroupCull consumes all chunks before ClusterCull writes survivors.
        // Both are dead after DrawPhase. Only deferred candidates span phases.
        const auto scratchCount = std::max(c.chunkCapacity, c.survivorCapacity);
        return CreateRawBuffer(m_workState, ws::kSizeBytes, true, true, true, outError) &&
               CreateRawBuffer(m_stats, kStatCount * 4u, true, false, false, outError) &&
               CreateRawBuffer(m_indirectArgs, args::kSizeBytes, true, false, true, outError) &&
               CreateStructuredBuffer(m_candidates, 8u, c.candidateCapacity * 2u, nullptr, true, outError) &&
               CreateStructuredBuffer(m_clusterScratch, 16u, scratchCount, nullptr, true, outError) &&
               CreateStructuredBuffer(m_phase2Instances, 4u, 1u, nullptr, true, outError) &&
               CreateStructuredBuffer(m_residency, 4u, 0u, &kZeroWord, false, outError);
    }

    bool D3D11NaniteRenderer::CreateSizeDependentResources(std::string* outError)
    {
        m_visDepth = {};
        m_visPayload = {};
        m_visPacked = {};
        m_unifiedVisIdSrv.Reset();
        m_unifiedVisIdRtv.Reset();
        m_unifiedVisIdTex.Reset();
        m_visTileLists = {};
        m_visMaxTiles = 0;
        m_colorRtv.Reset();
        m_colorTex.Reset();
        m_distantColorSrv.Reset();
        m_distantColorRtv.Reset();
        m_distantColorTex.Reset();
        m_inspection = {};
        m_distantNormalSrv.Reset();
        m_distantNormalRtv.Reset();
        m_distantNormalTex.Reset();
        m_backBufferRtv.Reset();
        m_backBuffer.Reset();
        m_hiz = {};

        HRESULT hr = S_OK;
        if (m_swapChain) {
            hr = m_swapChain->GetBuffer(0, IID_PPV_ARGS(m_backBuffer.ReleaseAndGetAddressOf()));
            if (SUCCEEDED(hr)) {
                hr = m_device->CreateRenderTargetView(m_backBuffer.Get(), nullptr, m_backBufferRtv.ReleaseAndGetAddressOf());
            }
            if (FAILED(hr)) {
                SetError(outError, "Failed to create back buffer RTV: " + HrToString(hr));
                return false;
            }
        }

        D3D11_TEXTURE2D_DESC td{};
        td.Width = m_width;
        td.Height = m_height;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        if (m_external) {
            // Private distant G-buffer, composited into Skyrim's targets every frame.
            auto makeTarget = [&](DXGI_FORMAT format, ComPtr<ID3D11Texture2D>& tex, ComPtr<ID3D11RenderTargetView>& rtv,
                                  ComPtr<ID3D11ShaderResourceView>& srv) {
                td.Format = format;
                HRESULT h = m_device->CreateTexture2D(&td, nullptr, tex.ReleaseAndGetAddressOf());
                if (SUCCEEDED(h)) {
                    h = m_device->CreateRenderTargetView(tex.Get(), nullptr, rtv.ReleaseAndGetAddressOf());
                }
                if (SUCCEEDED(h)) {
                    h = m_device->CreateShaderResourceView(tex.Get(), nullptr, srv.ReleaseAndGetAddressOf());
                }
                return h;
            };
            hr = makeTarget(DXGI_FORMAT_R16G16B16A16_FLOAT, m_distantColorTex, m_distantColorRtv, m_distantColorSrv);
            if (SUCCEEDED(hr)) {
                hr = makeTarget(DXGI_FORMAT_R10G10B10A2_UNORM, m_distantNormalTex, m_distantNormalRtv, m_distantNormalSrv);
            }
        } else {
            hr = m_device->CreateTexture2D(&td, nullptr, m_colorTex.ReleaseAndGetAddressOf());
            if (SUCCEEDED(hr)) {
                hr = m_device->CreateRenderTargetView(m_colorTex.Get(), nullptr, m_colorRtv.ReleaseAndGetAddressOf());
            }
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create color target: " + HrToString(hr));
            return false;
        }

        hr = CreateHiZ(m_hiz[0], m_width, m_height);
        if (FAILED(hr)) {
            SetError(outError, "Failed to create Hi-Z pyramid: " + HrToString(hr));
            return false;
        }
        return true;
    }

    HRESULT D3D11NaniteRenderer::CreateHiZ(HiZHistory& history, std::uint32_t width, std::uint32_t height)
    {
        HiZHistory h;
        h.width = width;
        h.height = height;
        h.mipCount = HiZLevelCount(width, height);
        const CD3D11_TEXTURE2D_DESC td(DXGI_FORMAT_R32_FLOAT, std::max(1u, width / 2u), std::max(1u, height / 2u), 1, h.mipCount,
                                       D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS);
        HRESULT hr = m_device->CreateTexture2D(&td, nullptr, &h.tex);
        const CD3D11_SHADER_RESOURCE_VIEW_DESC all(D3D11_SRV_DIMENSION_TEXTURE2D, td.Format, 0, h.mipCount);
        if (SUCCEEDED(hr)) hr = m_device->CreateShaderResourceView(h.tex.Get(), &all, &h.srvAll);
        h.mipSrvs.resize(h.mipCount);
        h.mipUavs.resize(h.mipCount);
        for (std::uint32_t m = 0; SUCCEEDED(hr) && m < h.mipCount; ++m) {
            const CD3D11_SHADER_RESOURCE_VIEW_DESC sd(D3D11_SRV_DIMENSION_TEXTURE2D, td.Format, m, 1);
            hr = m_device->CreateShaderResourceView(h.tex.Get(), &sd, &h.mipSrvs[m]);
            const CD3D11_UNORDERED_ACCESS_VIEW_DESC ud(D3D11_UAV_DIMENSION_TEXTURE2D, td.Format, m);
            if (SUCCEEDED(hr)) hr = m_device->CreateUnorderedAccessView(h.tex.Get(), &ud, &h.mipUavs[m]);
        }
        if (SUCCEEDED(hr)) history = std::move(h);
        return hr;
    }

    bool D3D11NaniteRenderer::CreateDepthResources(bool reverseZ, std::string* outError)
    {
        m_depthSrv.Reset();
        m_depthDsv.Reset();
        m_depthTex.Reset();

        D3D11_TEXTURE2D_DESC td{};
        td.Width = m_width;
        td.Height = m_height;
        td.MipLevels = 1;
        td.ArraySize = 1;
        td.Format = reverseZ ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_R24G8_TYPELESS;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        HRESULT hr = m_device->CreateTexture2D(&td, nullptr, m_depthTex.ReleaseAndGetAddressOf());
        if (SUCCEEDED(hr)) {
            D3D11_DEPTH_STENCIL_VIEW_DESC dd{};
            dd.Format = reverseZ ? DXGI_FORMAT_D32_FLOAT : DXGI_FORMAT_D24_UNORM_S8_UINT;
            dd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            hr = m_device->CreateDepthStencilView(m_depthTex.Get(), &dd, m_depthDsv.ReleaseAndGetAddressOf());
        }
        if (SUCCEEDED(hr)) {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = reverseZ ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            hr = m_device->CreateShaderResourceView(m_depthTex.Get(), &sd, m_depthSrv.ReleaseAndGetAddressOf());
        }
        if (FAILED(hr)) {
            SetError(outError, "Failed to create depth buffer: " + HrToString(hr));
            return false;
        }
        m_depthIsReverse = reverseZ;
        ForgetHiZ();
        return true;
    }

    bool D3D11NaniteRenderer::Resize(std::uint32_t width, std::uint32_t height, std::string* outError)
    {
        if (!m_device) {
            return false;
        }
        width = std::max(width, 1u);
        height = std::max(height, 1u);
        if (width == m_width && height == m_height) {
            return true;
        }
        if (m_external) {
            return EnsureExternalTargets(width, height, outError);
        }
        m_context->ClearState();
        m_context->Flush();
        m_backBufferRtv.Reset();
        m_backBuffer.Reset();
        m_width = width;
        m_height = height;
        if (m_swapChain) {
            const HRESULT hr = m_swapChain->ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, 0);
            if (FAILED(hr)) {
                SetError(outError, "ResizeBuffers failed: " + HrToString(hr));
                return false;
            }
        }
        if (!CreateSizeDependentResources(outError) || !CreateDepthResources(m_depthIsReverse, outError)) {
            return false;
        }
        m_viewW = m_width;
        m_viewH = m_height;
        return true;
    }

    bool D3D11NaniteRenderer::EnsureExternalTargets(std::uint32_t width, std::uint32_t height, std::string* outError)
    {
        width = std::max(width, 1u);
        height = std::max(height, 1u);
        if (width == m_width && height == m_height && m_distantColorTex && m_depthTex && m_depthIsReverse) {
            return true;
        }
        // Never ClearState() a borrowed context: only release our own views (none are bound between passes).
        m_width = width;
        m_height = height;
        if (!CreateSizeDependentResources(outError) || !CreateDepthResources(true, outError)) {
            return false;
        }
        ForgetHiZ();
        return true;
    }

    // =========================================================================================
    // Scene management
    // =========================================================================================
    void D3D11NaniteRenderer::ClearScene()
    {
        m_cellHistory = {};
        SetSurfaceLighting(nullptr, nullptr, nullptr);
        SetCellWater({});
        m_land.reset();
        m_virtualTerrain.reset();
        m_snowColor = 0;
        ResetStreamingState();
        m_pendingAssets.clear();
        m_pendingInstances.clear();
        m_animatedInstances.clear();
        m_lastAnimTime = 0.0f;
        m_animDirty = false;
        m_formInstances.clear();
        m_instanceCookedMeta.clear();
        m_persistentRefs.clear();
        m_objectPlacements.clear();
        m_objectHandoff.clear();
        m_activeXorInstances.clear();
        m_scratchXorInstances.clear();
        m_hadWhitelistForms = false;
        m_objectDissolve.clear();
        m_hiddenInstances.clear();
        m_hiddenFormIdSet.clear();
        m_scratchHiddenInstances.clear();
        m_scratchHiddenFormInstances.clear();
        // The cell buffer can still serve grass between scene uploads. Keep
        // the CPU mirror the same size until the GPU buffer is replaced.
        m_sceneCommitted = false;
        ++m_sceneGeneration;
        m_instanceCount = 0;
        m_originalBatches.clear();
        m_distantSun = {};
        m_sunCasterCells = {};
        m_frame.hasDistantSun = 0;
        ForgetHiZ();
    }

    void D3D11NaniteRenderer::ReleaseSceneBuffers()
    {
        ClearScene(); // also joins the disk worker and discards pending feedback
        ReleaseSceneSourceData();
        m_diskStore.reset();
        for (GpuBuffer* b : { &m_vertices, &m_triangles, &m_clusters, &m_groups, &m_assets,
                              &m_levels, &m_sortedGroups, &m_instances, &m_instanceBounds, &m_materials,
                              &m_cellMask, &m_residency, &m_bvhNodes, &m_bvhRoots, &m_assetBvhMeta,
                              &m_bvhIndirectArgs, &m_bvhStats }) {
            *b = GpuBuffer{};
        }
        ResetDecodedCacheSceneResources();
        m_bvhStatsStaging.Reset();
        m_bvhSceneReady = false;
        m_bvhRanLastFrame = false;
        m_gpuBvhMinClustersActive = 0u;
        m_bvhEligibleAssets = 0u;
        m_bvhFallbackReason.clear();
        if (m_csBitstreamDecode) m_bitstreamFallbackReason.clear();
        m_cellBits.clear();
        m_cellWords = m_conditionWords = m_instanceMaskOffset = m_instanceMaskWords = 0;
        m_cellCount = 0;
        m_cellMaskDirty = false;
        m_bucketClass.clear();
        m_bucketCount = 0;
        m_summary = {};
        InvalidateExternalHistory();
    }

    std::unique_ptr<D3D11NaniteRenderer> D3D11NaniteRenderer::NewUploadTarget() const
    {
        if (!m_device || !m_context || (m_device->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED))
            return {};
        D3D11_FEATURE_DATA_THREADING caps{};
        if (FAILED(m_device->CheckFeatureSupport(D3D11_FEATURE_THREADING, &caps, sizeof(caps))) ||
            !caps.DriverConcurrentCreates)
            return {};
        auto upload = std::make_unique<D3D11NaniteRenderer>();
        upload->m_uploadOwner = this;
        upload->m_device = m_device;
        upload->m_config = m_config;
        upload->m_csBitstreamDecode = m_csBitstreamDecode; // allows background upload to prepare SNBC v1 streaming
        upload->m_decodedCache.csCompressedUpload = m_decodedCache.csCompressedUpload;
        upload->m_decodedCache.csResetPass = m_decodedCache.csResetPass;
        upload->m_decodedCache.csBuildCollectArgs = m_decodedCache.csBuildCollectArgs;
        upload->m_decodedCache.csCollectU4 = m_decodedCache.csCollectU4;
        upload->m_decodedCache.csCollectU2 = m_decodedCache.csCollectU2;
        upload->m_decodedCache.csBuildScanArgs = m_decodedCache.csBuildScanArgs;
        upload->m_decodedCache.csCountVictims = m_decodedCache.csCountVictims;
        upload->m_decodedCache.csPrefixVictims = m_decodedCache.csPrefixVictims;
        upload->m_decodedCache.csGatherVictims = m_decodedCache.csGatherVictims;
        upload->m_decodedCache.csAssign = m_decodedCache.csAssign;
        upload->m_decodedCache.csBuildDecodeArgs = m_decodedCache.csBuildDecodeArgs;
        upload->m_decodedCache.cb = m_decodedCache.cb;
        upload->m_bitstreamFallbackReason = m_bitstreamFallbackReason;
        upload->m_compressedVramFallbackReason = m_compressedVramFallbackReason;
        upload->m_forceDecodedCacheUsableSlotsForTests = m_forceDecodedCacheUsableSlotsForTests;
        upload->m_samplerLinearWrap = m_samplerLinearWrap; // used to derive conservative grass alpha bounds
        return upload;
    }

    bool D3D11NaniteRenderer::AdoptUpload(D3D11NaniteRenderer& source)
    {
        if (source.m_uploadOwner != this || !m_context || m_device.Get() != source.m_device.Get() ||
            source.m_context || !source.m_sceneCommitted || m_sceneCommitted || m_grass.loaded)
            return false;
        // Transfer exactly the resources produced by CommitScene and UploadGrassCache.
        // Frame queries, the immediate context, shaders, targets and scratch allocations
        // stay on the live renderer. Feedback storage and the counters depend on group count.
        const auto resources = [](D3D11NaniteRenderer& r) {
            return std::tie(r.m_vertices, r.m_triangles, r.m_clusters, r.m_groups, r.m_assets,
                            r.m_levels, r.m_sortedGroups, r.m_instances, r.m_instanceBounds, r.m_materials,
                            r.m_cellMask, r.m_cellBits, r.m_cellWords, r.m_cellCount, r.m_conditionWords,
                            r.m_instanceMaskOffset, r.m_instanceMaskWords, r.m_cellMaskDirty,
                            r.m_snowColor, r.m_instanceCount, r.m_bucketClass, r.m_bucketCount, r.m_stats,
                            r.m_phase2Instances, r.m_phase2InstanceCapacity, r.m_residency, r.m_streamUploadCmds,
                            r.m_streamBitstreamCmds, r.m_streamUploadData, r.m_bitstreamTiming, r.m_bitstreamTimingCursor,
                            r.m_bitstreamTimingLastFrame, r.m_stream, r.m_streamStats, r.m_diskStore, r.m_diskLoader,
                            r.m_grass, r.m_grassSummary, r.m_grassVertices, r.m_grassIndices, r.m_grassMeshes,
                            r.m_grassYawBounds, r.m_grassInstances, r.m_grassDescriptors, r.m_grassVisible,
                            r.m_grassArgs, r.m_grassIndexBuffer, r.m_grassStats, r.m_grassStatsStaging,
                            r.m_summary, r.m_sceneCommitted, r.m_originalBatches,
                            r.m_animatedInstances, r.m_lastAnimTime, r.m_animDirty,
                            r.m_formInstances, r.m_instanceCookedMeta, r.m_persistentRefs, r.m_hiddenInstances,
                            r.m_objectPlacements, r.m_objectHandoff, r.m_activeXorInstances, r.m_hadWhitelistForms, r.m_objectDissolve,
                            r.m_bvhNodes, r.m_bvhRoots, r.m_assetBvhMeta, r.m_bvhIndirectArgs, r.m_bvhStats,
                            r.m_bvhStatsStaging, r.m_bvhSceneReady, r.m_bvhRanLastFrame, r.m_gpuBvhMinClustersActive,
                            r.m_bvhEligibleAssets, r.m_bvhFallbackReason, r.m_bitstreamFallbackReason,
                            r.m_compressedVramFallbackReason,
                            r.m_decodedCache.compressedVramWords, r.m_decodedCache.compressedClusterMeta,
                            r.m_decodedCache.compressedCanopies, r.m_decodedCache.clusterCacheSlot,
                            r.m_decodedCache.clusterTouchStamp, r.m_decodedCache.slotOwner,
                            r.m_decodedCache.slotLastUsedEpoch, r.m_decodedCache.missList,
                            r.m_decodedCache.victimSlots, r.m_decodedCache.decodeCmds,
                            r.m_decodedCache.cacheState, r.m_decodedCache.indirectArgs,
                            r.m_decodedCache.surveyOverflowScratch,
                            r.m_decodedCache.totalClusters, r.m_decodedCache.slotVertices,
                            r.m_decodedCache.slotTriangles, r.m_decodedCache.totalSlots,
                            r.m_decodedCache.usableSlots, r.m_decodedCache.maxMisses,
                            r.m_decodedCache.totalPoolVertices, r.m_decodedCache.totalPoolTriangles,
                            r.m_decodedCache.epoch, r.m_decodedCache.activePassEpoch,
                            r.m_decodedCache.clockOffset, r.m_decodedCache.tier1PinnedWords,
                            r.m_decodedCache.tier1PoolWords, r.m_decodedCache.tier1TotalWords,
                            r.m_decodedCache.decodedCacheBytes, r.m_decodedCache.readbackRing,
                            r.m_decodedCache.readbackCursor, r.m_decodedCache.lastTimingFrame);
        };
        auto incoming = resources(source);
        resources(*this).swap(incoming);
        ++m_sceneGeneration;
        m_distantSun.valid = false; // another scene, other casters
        source.m_uploadOwner = nullptr;
        InvalidateExternalHistory();
        InvalidateHiZHistory();
        return true;
    }

    void D3D11NaniteRenderer::InvalidateExternalHistory() noexcept
    {
        ResetPrewarm();
        m_distantSun.valid = false;
        m_cellHistory = {};
        for (auto& feedback : m_stream.readback)
            feedback.pending = false;
        m_lateColor.Reset();
        m_capturedColor.Reset();
        m_lateSceneDepth.Reset();
        m_latePostZ.Reset();
        m_maskedFog = m_fogMaskFits = m_fogBackdropReady = m_nativeTiesActive = false;
        m_lastWasWorldMap = false;
        // Let pending D3D queries finish through the normal GetData path,
        // without stalling the transition or publishing old measurements.
        for (auto& slot : m_querySlots)
            slot.retired = true;
        for (auto& slot : m_bitstreamTiming)
            if (slot.pending) slot.retired = true;
        for (auto& slot : m_decodedCache.readbackRing)
            if (slot.pending) slot.retired = true;
        // These staging copies have no timestamp queries to drain. New
        // copies are ordered after them on the same immediate context.
        for (auto& slot : m_skippedMain)
            slot.pending = false;
        m_rejectedMain.reset();
        m_rejectedWorldMap.reset();
        m_latestMainStats = {};
        m_latestStats = {};
        m_latestTimings = {};
    }

    std::uint32_t D3D11NaniteRenderer::AddAsset(const SnanAsset& asset, std::span<const std::uint32_t> materialDiffuseSlices,
        const SnanDiskSource& disk, std::span<const std::uint32_t> normalSlices, std::span<const std::uint32_t> glowSlices)
    {
        return AddAsset(SnanAsset(asset), materialDiffuseSlices, disk, normalSlices, glowSlices);
    }

    std::uint32_t D3D11NaniteRenderer::AddAsset(SnanAsset&& asset, std::span<const std::uint32_t> materialDiffuseSlices,
        const SnanDiskSource& disk, std::span<const std::uint32_t> normalSlices, std::span<const std::uint32_t> glowSlices)
    {
        m_pendingAssets.push_back(PendingAsset{ std::move(asset),
            std::vector<std::uint32_t>(materialDiffuseSlices.begin(), materialDiffuseSlices.end()),
            std::vector<std::uint32_t>(normalSlices.begin(), normalSlices.end()),
            std::vector<std::uint32_t>(glowSlices.begin(), glowSlices.end()), disk });
        m_sceneCommitted = false;
        return static_cast<std::uint32_t>(m_pendingAssets.size() - 1);
    }

    std::uint32_t D3D11NaniteRenderer::AddInstance(std::uint32_t assetIndex, const XMFLOAT4X4& world, std::uint32_t cellIndex,
        XMFLOAT2 snow, std::uint32_t condition, bool treePlacement, bool questTree, InstanceMaterials range,
        std::uint8_t emittanceIndex, RigidSpin spin, std::uint32_t formId, std::uint32_t worldFlags,
        std::int16_t cellX, std::int16_t cellY, std::uint32_t baseFormId, const std::array<float, 3>& rotation, float scale)
    {
        m_pendingInstances.push_back(PendingInstance{ assetIndex, world, cellIndex, snow, condition, treePlacement,
                                                      questTree, range, emittanceIndex, spin, formId, worldFlags, cellX, cellY,
                                                      baseFormId, rotation, scale });
        m_sceneCommitted = false;
        return static_cast<std::uint32_t>(m_pendingInstances.size() - 1);
    }

    bool D3D11NaniteRenderer::CommitScene(std::string* outError, std::span<const std::uint32_t> conditions)
    {
        bool bitstreamAllocFailed = false;
        if (CommitSceneImpl(true, outError, conditions, &bitstreamAllocFailed)) {
            return true;
        }
        if (bitstreamAllocFailed) {
            ResetStreamingState();
            if (outError) outError->clear();
            return CommitSceneImpl(false, outError, conditions, nullptr);
        }
        return false;
    }

    bool D3D11NaniteRenderer::CommitSceneImpl(bool allowBitstream, std::string* outError,
                                              std::span<const std::uint32_t> conditions, bool* outBitstreamAllocFailed)
    {
        if (outBitstreamAllocFailed) *outBitstreamAllocFailed = false;
        if (!m_device) {
            SetError(outError, "Renderer not initialized.");
            return false;
        }

        std::vector<SnanGpuVertex> vertices;
        std::vector<std::uint32_t> triangles;
        std::vector<SnanGpuCluster> clusters;
        std::vector<SnanGpuGroup> groups;
        // The GPU culler visits DAG groups directly. Spatial BVH nodes stay in the validated CPU asset.
        std::vector<NaniteAssetGpu> assetsGpu;
        std::vector<NaniteLevelGpu> levels;
        std::vector<std::uint32_t> sortedGroups;
        std::vector<NaniteMaterialGpu> materials;
        std::vector<std::uint32_t> assetMaterialBase;
        std::vector<std::uint32_t> assetMaterialCount;
        std::vector<std::uint32_t> treeSplits(m_pendingAssets.size());
        std::vector<TreeCanopy> canopies(m_pendingAssets.size());
        std::vector<bool> treeAssets(m_pendingAssets.size());
        for (const auto& instance : m_pendingInstances)
            if (instance.treePlacement && instance.assetIndex < treeAssets.size()) treeAssets[instance.assetIndex] = true;

        std::size_t totalVerts = 0, totalTris = 0, totalClusters = 0, totalGroups = 0;
        for (const auto& pa : m_pendingAssets) {
            totalVerts += pa.asset.vertices.size();
            totalTris += pa.asset.packedTriangles.size();
            totalClusters += pa.asset.clusters.size();
            totalGroups += pa.asset.groups.size();
        }
        if (totalClusters > kMaxClusterIndex) {
            SetError(outError, "Scene exceeds 2^24 clusters (VisibleTri record packing limit).");
            return false;
        }
        // Disk-backed (partial) assets only carry their root groups' geometry: they need the streaming pool and the
        // backing store their non-root groups are read from.
        std::vector<SnanDiskSource> assetDisk(m_pendingAssets.size());
        bool anyDisk = false;
        for (std::size_t ai = 0; ai < m_pendingAssets.size(); ++ai) {
            const SnanDiskSource& d = m_pendingAssets[ai].disk;
            if (!d.Valid()) {
                continue;
            }
            if (m_stream.poolBytesSetting == 0) {
                SetError(outError, "Disk-backed assets require geometry streaming (pool > 0).");
                return false;
            }
            if (!m_diskStore || d.fileIndex >= m_diskStore->files.size()) {
                SetError(outError, "Disk-backed asset references a file outside the DiskBackingStore.");
                return false;
            }
            assetDisk[ai] = d;
            anyDisk = true;
        }
        vertices.reserve(totalVerts);
        triangles.reserve(totalTris);
        clusters.reserve(totalClusters);
        groups.reserve(totalGroups);

        // Material bucket assignment. A bucket is one DrawInstancedIndirect per phase; its only fixed-function state
        // is the pipeline class (back-face culled vs. double-sided, opaque vs. alpha-tested PS). Small scenes keep one
        // bucket per material (per-material GPU telemetry); large worlds (> 64 materials, e.g. real Tamriel with
        // thousands of NIF materials) collapse to one bucket per pipeline class -> at most 4 draws per phase.
        std::size_t totalMaterials = 0;
        for (const auto& pa : m_pendingAssets) {
            totalMaterials += std::max<std::size_t>(pa.asset.materials.size(), 1u);
        }
        const bool perMaterialBuckets = totalMaterials <= kMaxMaterialBuckets;
        m_bucketClass.assign(kMaxMaterialBuckets, 0u);
        m_bucketCount = 0;
        std::uint32_t classBucket[4] = { kInvalidCell, kInvalidCell, kInvalidCell, kInvalidCell };
        auto assignBucket = [&](std::uint8_t cls) -> std::uint32_t {
            if (perMaterialBuckets) {
                m_bucketClass[m_bucketCount] = cls;
                return m_bucketCount++;
            }
            if (classBucket[cls] == kInvalidCell) {
                classBucket[cls] = m_bucketCount;
                m_bucketClass[m_bucketCount] = cls;
                ++m_bucketCount;
            }
            return classBucket[cls];
        };

        // Next-Gen M2: Opt-in 2-Tier Compressed VRAM Pool (supersedes Track 7 bitstream-only when active)
        // + Track 7 M2: Opt-in SNBC v1 bitstream eligibility, posExp computation, and pre-encoding.
        // Never mutates m_pendingAssets[ai].asset so repeated CommitScene calls stay idempotent.
        const bool streamingScene = m_stream.poolBytesSetting > 0 && totalGroups > 0;
        const bool tryCompressedVram = allowBitstream && m_config.compressedVramPool && totalClusters > 0 &&
                                       m_csBitstreamDecode != nullptr && m_decodedCache.ShadersReady();
        if (allowBitstream && m_config.compressedVramPool && !tryCompressedVram) {
            if (totalClusters == 0) {
                m_compressedVramFallbackReason = "empty scene (0 clusters)";
            } else if (!m_csBitstreamDecode || !m_decodedCache.ShadersReady()) {
                if (m_compressedVramFallbackReason.empty()) m_compressedVramFallbackReason = "CompressedVramPool shaders unavailable";
                spdlog::warn("[CompressedVramPool] {}; falling back to uncompressed pool.", m_compressedVramFallbackReason);
            }
        } else if (tryCompressedVram) {
            m_compressedVramFallbackReason.clear();
        }
        const bool tryBitstream = !tryCompressedVram && allowBitstream && m_config.naniteBitstreamCompression &&
                                  streamingScene && m_csBitstreamDecode != nullptr;
        if (!tryCompressedVram && allowBitstream && m_config.naniteBitstreamCompression && !tryBitstream) {
            if (!streamingScene) {
                m_bitstreamFallbackReason = "static upload (geometryPoolMB == 0 or no groups)";
                spdlog::warn("[NaniteBitstream] {}; keeping scene uncompressed with unsnapped roots.", m_bitstreamFallbackReason);
            } else if (!m_csBitstreamDecode) {
                if (m_bitstreamFallbackReason.empty()) m_bitstreamFallbackReason = "NaniteBitstreamDecodeCS unavailable";
                spdlog::warn("[NaniteBitstream] {}; keeping scene uncompressed with unsnapped roots.", m_bitstreamFallbackReason);
            }
        } else if (tryBitstream) {
            m_bitstreamFallbackReason.clear();
        }
        struct CompressedClusterBounds {
            float aabbMin[3]{};
            float aabbMax[3]{};
            float center[3]{};
            float radius = 0.0f;
            float coneApex[3]{};
            std::uint32_t packedCone = 0x7F000000u;
            bool valid = false;
        };
        std::vector<PreEncodedBitstreamAsset> preBitstream(m_pendingAssets.size());
        std::vector<std::vector<CompressedClusterBounds>> recomputedClusterBounds(tryCompressedVram ? m_pendingAssets.size() : 0u);
        std::vector<std::pair<bool, std::int8_t>> bvhSnapInfo(m_pendingAssets.size(), { false, 0 });
        for (std::size_t ai = 0; ai < m_pendingAssets.size(); ++ai) {
            if (treeAssets[ai]) {
                canopies[ai] = TreeCanopy::Measure(m_pendingAssets[ai].asset);
            }
        }
        bool compressedVramActive = tryCompressedVram;
        for (std::size_t ai = 0; ai < m_pendingAssets.size(); ++ai) {
            const SnanAsset& a = m_pendingAssets[ai].asset;
            if (a.clusters.empty() || a.groups.empty()) continue;

            if (compressedVramActive) {
                if (assetDisk[ai].isSnanV2 && !assetDisk[ai].snbcClusterSpans.empty() &&
                    assetDisk[ai].snbcClusterSpans.size() == a.clusters.size()) {
                    PreEncodedBitstreamAsset pe{};
                    pe.enabled = true;
                    pe.posExp = assetDisk[ai].snanV2PosExp;
                    pe.clusterOffset.assign(a.clusters.size(), 0xFFFFFFFFu);
                    pe.clusterWords.assign(a.clusters.size(), 0u);
                    const auto kept = DistantSun::KeptGroups(a);
                    for (std::size_t ci = 0; ci < a.clusters.size(); ++ci) {
                        const auto& c = a.clusters[ci];
                        const bool isPinned = c.parentGroup < kept.size() && kept[c.parentGroup];
                        const auto& cs = assetDisk[ai].snbcClusterSpans[ci];
                        if (isPinned) {
                            if (static_cast<std::uint64_t>(cs.wordOffset) + cs.wordCount > assetDisk[ai].snbcPinnedWords.size()) {
                                compressedVramActive = false;
                                m_compressedVramFallbackReason = ".snan v2 pinned cluster span out of bounds";
                                break;
                            }
                            pe.clusterOffset[ci] = cs.wordOffset;
                            pe.clusterWords[ci] = cs.wordCount;
                        } else {
                            pe.clusterWords[ci] = cs.wordCount;
                        }
                    }
                    if (!compressedVramActive) break;
                    preBitstream[ai] = std::move(pe);
                    bvhSnapInfo[ai] = { false, 0 };
                    continue;
                }

                std::int8_t posExp = 0;
                if (!ComputeAssetPositionExponent(a, posExp)) {
                    compressedVramActive = false;
                    m_compressedVramFallbackReason = "asset position range incompatible with SNBC power-of-two grid";
                    break;
                }
                PreEncodedBitstreamAsset pe{};
                pe.posExp = posExp;
                pe.clusterOffset.assign(a.clusters.size(), 0xFFFFFFFFu);
                pe.clusterWords.assign(a.clusters.size(), 0u);
                recomputedClusterBounds[ai].resize(a.clusters.size());
                const auto kept = DistantSun::KeptGroups(a);
                const bool diskAsset = assetDisk[ai].Valid();
                BitstreamEncodeConfig encCfg{};
                encCfg.profile = BitstreamProfile::HighPrecision;
                encCfg.stripAuxCanopyBits = (canopies[ai].density > 0.f);
                std::vector<std::uint32_t> rec;
                std::vector<SnanGpuVertex> snappedV;
                for (std::size_t ci = 0; ci < a.clusters.size(); ++ci) {
                    const auto& c = a.clusters[ci];
                    const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
                    const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
                    const bool isPinned = c.parentGroup < kept.size() && kept[c.parentGroup];
                    if (diskAsset && !isPinned) {
                        continue;
                    }
                    if (static_cast<std::size_t>(c.vertexOffset) + vc > a.vertices.size() ||
                        static_cast<std::size_t>(c.triangleOffset) + tc > a.packedTriangles.size()) {
                        compressedVramActive = false;
                        m_compressedVramFallbackReason = "cluster vertex/triangle range out of bounds";
                        break;
                    }
                    const auto srcV = std::span<const SnanGpuVertex>(a.vertices).subspan(c.vertexOffset, vc);
                    const auto srcT = std::span<const std::uint32_t>(a.packedTriangles).subspan(c.triangleOffset, tc);
                    const std::uint8_t lod = UnpackClusterLodLevel(c.packedMeta);
                    std::uint32_t vCheck = 0u, tCheck = 0u, wCheck = 0u;
                    if (!EncodeClusterBitstream(srcV, srcT, posExp, lod, encCfg, rec) ||
                        !ValidateClusterBitstream(rec, &vCheck, &tCheck, &wCheck) ||
                        vCheck != vc || tCheck != tc || wCheck != rec.size() || rec.size() > 4095u) {
                        compressedVramActive = false;
                        m_compressedVramFallbackReason = "SNBC v1 encode/validate failed for CompressedVramPool";
                        break;
                    }
                    pe.clusterOffset[ci] = static_cast<std::uint32_t>(pe.words.size());
                    pe.clusterWords[ci] = static_cast<std::uint32_t>(rec.size());
                    pe.words.insert(pe.words.end(), rec.begin(), rec.end());

                    snappedV.assign(srcV.begin(), srcV.end());
                    if (!SnapVerticesToPositionGrid(snappedV, posExp)) {
                        compressedVramActive = false;
                        m_compressedVramFallbackReason = "SnapVerticesToPositionGrid failed";
                        break;
                    }
                    auto& cb = recomputedClusterBounds[ai][ci];
                    for (int k = 0; k < 3; ++k) cb.aabbMin[k] = cb.aabbMax[k] = snappedV[0].pos[k];
                    for (std::size_t vi = 1; vi < snappedV.size(); ++vi) {
                        for (int k = 0; k < 3; ++k) {
                            cb.aabbMin[k] = std::min(cb.aabbMin[k], snappedV[vi].pos[k]);
                            cb.aabbMax[k] = std::max(cb.aabbMax[k], snappedV[vi].pos[k]);
                        }
                    }
                    std::copy_n(c.center, 3, cb.center);
                    cb.radius = InflateSnappedRadiusUp(c.radius, posExp);
                    const std::uint8_t cFlags = UnpackClusterFlags(c.packedMeta);
                    const std::uint16_t matIdx = UnpackClusterMaterial(c.packedMeta);
                    const std::uint32_t mFlags = matIdx < a.materials.size() ? a.materials[matIdx].flags : 0u;
                    const bool disableCone = ((cFlags & (kClusterFlagDoubleSided | kClusterFlagFoliage)) != 0u) ||
                                             ((mFlags & (kMaterialFlagDoubleSided | kMaterialFlagFoliage)) != 0u);
                    ComputeSnappedBackfaceCone(snappedV, srcT, cb.center, cb.radius, disableCone, cb.coneApex, cb.packedCone);
                    cb.valid = true;
                }
                if (!compressedVramActive) break;
                pe.enabled = true;
                preBitstream[ai] = std::move(pe);
                bvhSnapInfo[ai] = { true, posExp };
                continue;
            }

            if (!tryBitstream) continue;

            // Identify pinned (root / kept) groups matching BuildStreamingState's exact rule.
            const auto kept = DistantSun::KeptGroups(a);
            std::vector<std::uint8_t> hasParent(a.groups.size(), 0u);
            for (const auto& c : a.clusters) {
                if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < a.groups.size()) {
                    hasParent[static_cast<std::size_t>(c.refinedGroup)] = 1u;
                }
            }
            bool anyStreamable = false;
            for (std::size_t gi = 0; gi < a.groups.size(); ++gi) {
                const bool pinned = (hasParent[gi] == 0u) || (gi < kept.size() && kept[gi]);
                if (!pinned && a.groups[gi].clusterCount > 0u) {
                    anyStreamable = true;
                    break;
                }
            }
            if (!anyStreamable) continue; // root-only asset never streams; keep unsnapped & exact

            std::int8_t posExp = 0;
            if (assetDisk[ai].isSnanV2) {
                preBitstream[ai].enabled = true;
                preBitstream[ai].posExp = assetDisk[ai].snanV2PosExp;
                bvhSnapInfo[ai] = { false, 0 };
                continue;
            }
            if (!ComputeAssetPositionExponent(a, posExp)) continue;

            if (assetDisk[ai].Valid()) {
                std::vector<SnanGpuVertex> testVerts = a.vertices;
                if (!SnapVerticesToPositionGrid(testVerts, posExp)) continue;
                preBitstream[ai].enabled = true;
                preBitstream[ai].posExp = posExp;
                bvhSnapInfo[ai] = { true, posExp };
            } else {
                PreEncodedBitstreamAsset pe{};
                pe.posExp = posExp;
                pe.clusterOffset.assign(a.clusters.size(), 0xFFFFFFFFu);
                pe.clusterWords.assign(a.clusters.size(), 0u);
                BitstreamEncodeConfig encCfg{};
                encCfg.profile = BitstreamProfile::HighPrecision;
                encCfg.stripAuxCanopyBits = (canopies[ai].density > 0.f);
                bool allOk = true;
                std::vector<std::uint32_t> rec;
                for (std::size_t ci = 0; ci < a.clusters.size(); ++ci) {
                    const auto& c = a.clusters[ci];
                    const std::uint32_t vc = UnpackClusterVertexCount(c.packedCounts);
                    const std::uint32_t tc = UnpackClusterTriangleCount(c.packedCounts);
                    if (c.parentGroup >= a.groups.size() ||
                        static_cast<std::size_t>(c.vertexOffset) + vc > a.vertices.size() ||
                        static_cast<std::size_t>(c.triangleOffset) + tc > a.packedTriangles.size()) {
                        allOk = false;
                        break;
                    }
                    const bool pinned = (hasParent[c.parentGroup] == 0u) || (c.parentGroup < kept.size() && kept[c.parentGroup]);
                    if (pinned) continue;
                    const std::uint8_t lod = UnpackClusterLodLevel(c.packedMeta);
                    std::uint32_t vCheck = 0u, tCheck = 0u, wCheck = 0u;
                    if (!EncodeClusterBitstream(std::span<const SnanGpuVertex>(a.vertices).subspan(c.vertexOffset, vc),
                                                std::span<const std::uint32_t>(a.packedTriangles).subspan(c.triangleOffset, tc),
                                                posExp, lod, encCfg, rec) ||
                        !ValidateClusterBitstream(rec, &vCheck, &tCheck, &wCheck) ||
                        vCheck != vc || tCheck != tc || wCheck != rec.size()) {
                        allOk = false;
                        break;
                    }
                    pe.clusterOffset[ci] = static_cast<std::uint32_t>(pe.words.size());
                    pe.clusterWords[ci] = static_cast<std::uint32_t>(rec.size());
                    pe.words.insert(pe.words.end(), rec.begin(), rec.end());
                }
                if (allOk) {
                    std::vector<SnanGpuVertex> testVerts = a.vertices;
                    if (!SnapVerticesToPositionGrid(testVerts, posExp)) {
                        allOk = false;
                    }
                }
                if (allOk) {
                    pe.enabled = true;
                    preBitstream[ai] = std::move(pe);
                    bvhSnapInfo[ai] = { true, posExp };
                }
            }
        }
        if (tryCompressedVram && !compressedVramActive) {
            spdlog::warn("[CompressedVramPool] {}; falling back to uncompressed pool.", m_compressedVramFallbackReason);
            preBitstream.assign(m_pendingAssets.size(), PreEncodedBitstreamAsset{});
            recomputedClusterBounds.clear();
            bvhSnapInfo.assign(m_pendingAssets.size(), { false, 0 });
        }

        std::uint64_t diskOnlyVertices = 0, diskOnlyTriangles = 0;   // non-root geometry that stays in the .snan files
        for (std::size_t ai = 0; ai < m_pendingAssets.size(); ++ai) {
            const SnanAsset& a = m_pendingAssets[ai].asset;
            const auto vBase = static_cast<std::uint32_t>(vertices.size());
            const auto tBase = static_cast<std::uint32_t>(triangles.size());
            const auto cBase = static_cast<std::uint32_t>(clusters.size());
            const auto gBase = static_cast<std::uint32_t>(groups.size());
            const bool isV2Disk = assetDisk[ai].isSnanV2;
            const bool bsEnabled = preBitstream[ai].enabled && !isV2Disk;
            const std::int8_t bsExp = preBitstream[ai].posExp;
            const float bsHalfStep = bsEnabled ? BitstreamPowerOfTwoFloat(static_cast<std::int32_t>(bsExp) - 1) : 0.0f;

            const auto kept = DistantSun::KeptGroups(a);
            const bool diskAsset = assetDisk[ai].Valid();
            std::vector<std::pair<std::uint32_t, std::uint32_t>> cpuFallbackOffsets;
            if (!compressedVramActive) {
                if (isV2Disk && a.vertices.empty() && !assetDisk[ai].snbcPinnedWords.empty() &&
                    assetDisk[ai].snbcClusterSpans.size() == a.clusters.size()) {
                    cpuFallbackOffsets.resize(a.clusters.size(), { 0u, 0u });
                    std::vector<SnanGpuVertex> decV;
                    std::vector<std::uint32_t> decT;
                    for (std::size_t ci = 0; ci < a.clusters.size(); ++ci) {
                        const auto& c = a.clusters[ci];
                        if (!(c.parentGroup < kept.size() && kept[c.parentGroup])) continue;
                        const auto& cs = assetDisk[ai].snbcClusterSpans[ci];
                        if (static_cast<std::uint64_t>(cs.wordOffset) + cs.wordCount > assetDisk[ai].snbcPinnedWords.size() ||
                            !DecodeClusterBitstream(std::span<const std::uint32_t>(assetDisk[ai].snbcPinnedWords).subspan(cs.wordOffset, cs.wordCount), decV, decT)) {
                            SetError(outError, "CPU fallback decode of .snan v2 pinned cluster failed.");
                            return false;
                        }
                        cpuFallbackOffsets[ci] = { static_cast<std::uint32_t>(vertices.size()), static_cast<std::uint32_t>(triangles.size()) };
                        vertices.insert(vertices.end(), decV.begin(), decV.end());
                        triangles.insert(triangles.end(), decT.begin(), decT.end());
                    }
                    if (treeAssets[ai] && canopies[ai].density > 0.f) {
                        for (auto& v : std::span(vertices).subspan(vBase))
                            v.aux = canopies[ai].Encode(v.pos[0], v.pos[1], v.pos[2], v.aux);
                    }
                } else {
                    vertices.insert(vertices.end(), a.vertices.begin(), a.vertices.end());
                    if (bsEnabled) {
                        (void)SnapVerticesToPositionGrid(std::span<SnanGpuVertex>(vertices).subspan(vBase), bsExp);
                    }
                    if (treeAssets[ai]) {
                        const auto& canopy = canopies[ai];
                        if (canopy.density > 0.f) {
                            for (auto& v : std::span(vertices).subspan(vBase))
                                v.aux = canopy.Encode(v.pos[0], v.pos[1], v.pos[2], v.aux);
                        }
                    }
                    triangles.insert(triangles.end(), a.packedTriangles.begin(), a.packedTriangles.end());
                }
            }

            for (std::size_t ci = 0; ci < a.clusters.size(); ++ci) {
                SnanGpuCluster c = a.clusters[ci];
                if (compressedVramActive) {
                    if (isV2Disk) {
                        if (!assetDisk[ai].snanV2RecomputedCones) {
                            c.packedCone = (c.packedCone & 0x00FFFFFFu) | 0x7F000000u;
                        }
                    } else if (ai < recomputedClusterBounds.size() && ci < recomputedClusterBounds[ai].size() &&
                               recomputedClusterBounds[ai][ci].valid) {
                        const auto& cb = recomputedClusterBounds[ai][ci];
                        std::copy_n(cb.aabbMin, 3, c.aabbMin);
                        std::copy_n(cb.aabbMax, 3, c.aabbMax);
                        std::copy_n(cb.center, 3, c.center);
                        c.radius = cb.radius;
                        std::copy_n(cb.coneApex, 3, c.coneApex);
                        c.packedCone = cb.packedCone;
                    } else if (bsEnabled) {
                        for (int k = 0; k < 3; ++k) {
                            c.aabbMin[k] -= bsHalfStep;
                            c.aabbMax[k] += bsHalfStep;
                        }
                        c.radius = InflateSnappedRadiusUp(c.radius, bsExp);
                        c.packedCone = (c.packedCone & 0x00FFFFFFu) | 0x7F000000u;
                    }
                    diskOnlyVertices += UnpackClusterVertexCount(c.packedCounts);
                    diskOnlyTriangles += UnpackClusterTriangleCount(c.packedCounts);
                } else {
                    if (bsEnabled) {
                        for (int k = 0; k < 3; ++k) {
                            c.aabbMin[k] -= bsHalfStep;
                            c.aabbMax[k] += bsHalfStep;
                        }
                        c.radius = InflateSnappedRadiusUp(c.radius, bsExp);
                        c.packedCone = (c.packedCone & 0x00FFFFFFu) | 0x7F000000u;
                    }
                    if (!cpuFallbackOffsets.empty() && c.parentGroup < kept.size() && kept[c.parentGroup]) {
                        c.vertexOffset = cpuFallbackOffsets[ci].first;
                        c.triangleOffset = cpuFallbackOffsets[ci].second;
                    } else if (!diskAsset || (c.parentGroup < kept.size() && kept[c.parentGroup])) {
                        c.vertexOffset += vBase;
                        c.triangleOffset += tBase;
                    } else {
                        diskOnlyVertices += UnpackClusterVertexCount(c.packedCounts);
                        diskOnlyTriangles += UnpackClusterTriangleCount(c.packedCounts);
                    }
                }
                c.parentGroup += gBase;
                if (c.refinedGroup >= 0) {
                    c.refinedGroup += static_cast<std::int32_t>(gBase);
                }
                clusters.push_back(c);
            }
            for (SnanGpuGroup g : a.groups) {
                // GroupCullCS tests residency and projected error once for the entire
                // range. Validate its ownership before trusting that result per cluster.
                const auto end = static_cast<std::size_t>(g.clusterOffset) + g.clusterCount;
                if (end > a.clusters.size()) {
                    SetError(outError, "Cluster range exceeds the asset.");
                    return false;
                }
                const auto owner = groups.size() - gBase;
                for (std::size_t ci = g.clusterOffset; ci < end; ++ci) {
                    if (a.clusters[ci].parentGroup != owner) {
                        SetError(outError, "Cluster range disagrees with parentGroup.");
                        return false;
                    }
                }
                if (bsEnabled) {
                    g.radius = InflateSnappedRadiusUp(g.radius, bsExp);
                }
                if (kept[owner]) g.depth |= DistantSun::keptGroup;
                if (g.clusterCount) {
                    const auto m = UnpackClusterMaterial(a.clusters[g.clusterOffset].packedMeta);
                    if (m < a.materials.size() && (a.materials[m].flags & kMaterialFlagAlphaTest)) g.depth |= DistantSun::leafGroup;
                }
                g.clusterOffset += cBase;
                groups.push_back(g);
            }

            // Materials.
            assetMaterialBase.push_back(static_cast<std::uint32_t>(materials.size()));
            std::vector<SnanMaterialRecord> mats = a.materials;
            if (mats.empty()) {
                mats.push_back(SnanMaterialRecord{});
            }
            assetMaterialCount.push_back(static_cast<std::uint32_t>(mats.size()));
            const auto& slices = m_pendingAssets[ai].diffuseSlices;
            for (std::size_t mi = 0; mi < mats.size(); ++mi) {
                mats[mi].RepairLegacyPbrEmission();
                const auto& m = mats[mi];
                NaniteMaterialGpu gm{};
                std::memcpy(gm.baseColor, m.baseColor, sizeof(gm.baseColor));
                const std::uint32_t slice = mi < slices.size() ? std::min(slices[mi], kMaxDiffuseSlice) : 0u;
                gm.flags = (m.flags & 0xFFFFu) | (slice << kMaterialSliceShift);
                gm.alphaThreshold = std::clamp(m.alphaThreshold, 0.0f, 1.0f);
                const auto& glows = m_pendingAssets[ai].glowSlices;
                const bool isOpaqueMat = (m.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend)) == 0u;
                const bool isOwnEmit = isOpaqueMat && (m.flags & kMaterialFlagOwnEmit) != 0u &&
                                       (m.flags & kMaterialFlagExternalGlow) == 0u;
                std::uint32_t glowSlice = 0u;
                if (isOpaqueMat) {
                    if (mi < glows.size()) {
                        glowSlice = std::min(glows[mi], 255u);
                    } else if ((m.flags & kMaterialFlagExternalGlow) != 0u && glows.empty()) {
                        glowSlice = 1u;
                    }
                }
                if (isOwnEmit) {
                    gm.flags &= ~kMaterialFlagExternalGlow;
                    gm.flags |= kMaterialFlagOwnEmit;
                    const float em = std::clamp(m.emissiveMultiple, 0.0f, 8.0f);
                    const std::uint32_t emQ = em > 0.0f
                        ? std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::lround(em * (255.0f / 8.0f))), 1u, 255u)
                        : 0u;
                    gm.specGlossHalf = (glowSlice & 0xFFu) | ((emQ & 0xFFu) << 8u);
                } else if (glowSlice > 0u) {
                    gm.flags &= ~kMaterialFlagOwnEmit;
                    gm.flags |= kMaterialFlagExternalGlow;
                    const float em = std::clamp(m.emissiveMultiple, 0.0f, 4.0f);
                    const std::uint32_t emQ = em > 0.0f
                        ? std::clamp<std::uint32_t>(static_cast<std::uint32_t>(std::lround(em * (255.0f / 4.0f))), 1u, 255u)
                        : 0u;
                    gm.specGlossHalf = (glowSlice & 0xFFu) | ((emQ & 0xFFu) << 8u);
                } else {
                    gm.flags &= ~(kMaterialFlagExternalGlow | kMaterialFlagOwnEmit);
                    gm.specGlossHalf = PackSurfaceHighlight(m.specularStrength, m.glossiness, m.normalMaskMean);
                    // Only opaque, non-emissive materials have a spare threshold word.
                    if (isOpaqueMat) {
                        const auto raw = PackSurfaceHighlight(m.specularStrength, m.glossiness, 1.f);
                        std::memcpy(&gm.alphaThreshold, &raw, sizeof(raw));
                    }
                }
                std::uint8_t cls = 0u;
                if ((m.flags & kMaterialFlagDoubleSided) != 0u) {
                    cls |= kBucketDoubleSided;
                }
                if ((m.flags & (kMaterialFlagAlphaTest | kMaterialFlagAlphaBlend)) != 0u) {
                    cls |= kBucketAlphaTest;
                }
                gm.bucket = static_cast<std::uint16_t>(assignBucket(cls));
                const auto& normals = m_pendingAssets[ai].normalSlices;
                if (mi < normals.size() && normals[mi] < 2u * D3D11_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION)
                    gm.normalSlice = static_cast<std::uint16_t>(normals[mi]);
                materials.push_back(gm);
            }

            // DAG levels: groups bucketed by depth, listed contiguously in SortedGroups.
            std::uint32_t maxDepth = 0;
            for (const auto& g : a.groups) {
                maxDepth = std::max(maxDepth, g.depth);
            }
            const std::uint32_t levelCount = a.groups.empty() ? 0u : std::min(maxDepth + 1u, kMaxDagLevels);
            NaniteAssetGpu ag{};
            ag.levelOffset = static_cast<std::uint32_t>(levels.size());
            ag.levelCount = levelCount;
            ag.groupOffset = gBase;
            ag.groupCount = static_cast<std::uint32_t>(a.groups.size());
            ag.clusterOffset = cBase;
            ag.clusterCount = static_cast<std::uint32_t>(a.clusters.size());
            for (std::uint32_t l = 0; l < levelCount; ++l) {
                NaniteLevelGpu lv{};
                lv.groupListOffset = static_cast<std::uint32_t>(sortedGroups.size());
                lv.maxGroupError = 0.0f;
                lv.minRefinedError = FLT_MAX;
                for (std::size_t gi = 0; gi < a.groups.size(); ++gi) {
                    const auto& g = a.groups[gi];
                    const std::uint32_t lvl = std::min(g.depth, kMaxDagLevels - 1u);
                    if (lvl != l) {
                        continue;
                    }
                    sortedGroups.push_back(gBase + static_cast<std::uint32_t>(gi));
                    ++lv.groupCount;
                    lv.maxGroupError = std::max(lv.maxGroupError, g.error);
                    for (std::uint32_t ci = 0; ci < g.clusterCount; ++ci) {
                        const auto& c = a.clusters[g.clusterOffset + ci];
                        const float re = c.refinedGroup < 0 ? 0.0f : a.groups[static_cast<std::size_t>(c.refinedGroup)].error;
                        lv.minRefinedError = std::min(lv.minRefinedError, re);
                    }
                }
                if (lv.groupCount == 0) {
                    lv.minRefinedError = 0.0f;
                }
                levels.push_back(lv);
            }

            // Conservative bounds: AABB over (possibly snapped) vertices & (possibly inflated) cluster boxes,
            // LOD sphere containing every (possibly inflated) group/cluster sphere.
            float mn[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
            float mx[3] = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (const auto& v : std::span(vertices).subspan(vBase)) {
                for (int k = 0; k < 3; ++k) {
                    mn[k] = std::min(mn[k], v.pos[k]);
                    mx[k] = std::max(mx[k], v.pos[k]);
                }
            }
            for (const auto& c : std::span(clusters).subspan(cBase)) {
                for (int k = 0; k < 3; ++k) {
                    mn[k] = std::min(mn[k], c.aabbMin[k]);
                    mx[k] = std::max(mx[k], c.aabbMax[k]);
                }
            }
            if (a.vertices.empty() && a.clusters.empty()) {
                for (int k = 0; k < 3; ++k) {
                    mn[k] = 0.0f;
                    mx[k] = 0.0f;
                }
            }
            MergedSphere s;
            for (int k = 0; k < 3; ++k) {
                s.c[k] = 0.5f * (mn[k] + mx[k]);
            }
            auto grow = [&](const float* c, float r) {
                const float dx = c[0] - s.c[0], dy = c[1] - s.c[1], dz = c[2] - s.c[2];
                s.r = std::max(s.r, std::sqrt(dx * dx + dy * dy + dz * dz) + r);
            };
            for (int k = 0; k < 8; ++k) {
                const float corner[3] = { (k & 1) ? mx[0] : mn[0], (k & 2) ? mx[1] : mn[1], (k & 4) ? mx[2] : mn[2] };
                grow(corner, 0.0f);
            }
            for (const auto& g : std::span(groups).subspan(gBase)) {
                grow(g.center, g.radius);
            }
            for (const auto& c : std::span(clusters).subspan(cBase)) {
                grow(c.center, c.radius);
            }
            std::memcpy(ag.aabbMin, mn, sizeof(mn));
            std::memcpy(ag.aabbMax, mx, sizeof(mx));
            ag.lodSphere[0] = s.c[0];
            ag.lodSphere[1] = s.c[1];
            ag.lodSphere[2] = s.c[2];
            ag.lodSphere[3] = s.r * 1.0001f;
            if (m_config.indexedObjects && ag.levelCount > 1u) {
                treeSplits[ai] = TreeSupportSplit(a, gBase, mx[2] - mn[2]);
            }
            assetsGpu.push_back(ag);
        }

        // The bounds record stores a 32-bit absolute mask address. Zero
        // means unconditional. The first 65536 bits belong to the grid.
        constexpr auto gridBits = kCellMaskWords * 32u;
        if (conditions.size() > ((1ull << 32) - gridBits) / 32u) {
            SetError(outError, "Condition bitset exceeds mask address space.");
            return false;
        }
        // Instances.
        std::vector<NaniteInstanceGpu> instances;
        instances.reserve(m_pendingInstances.size());
        std::vector<InstanceBoundsGpu> bounds;
        bounds.reserve(m_pendingInstances.size());
        m_animatedInstances.clear();
        m_lastAnimTime = 0.0f;
        m_animDirty = false;
        m_formInstances.clear();
        m_instanceCookedMeta.clear();
        m_instanceCookedMeta.reserve(m_pendingInstances.size());
        m_persistentRefs.clear();
        m_objectPlacements.clear();
        m_objectHandoff.clear();
        m_activeXorInstances.clear();
        m_scratchXorInstances.clear();
        m_hadWhitelistForms = false;
        m_objectDissolve.clear();
        m_cellCount = 0;
        for (const auto& pi : m_pendingInstances) {
            if (pi.assetIndex >= assetsGpu.size()) {
                SetError(outError, "Instance references an invalid asset index.");
                return false;
            }
            const NaniteAssetGpu& ag = assetsGpu[pi.assetIndex];
            const XMFLOAT4X4& m = pi.world;
            NaniteInstanceGpu gi{};
            InstanceBoundsGpu box{};
            const float w0[4] = { m._11, m._21, m._31, m._41 };
            const float w1[4] = { m._12, m._22, m._32, m._42 };
            const float w2[4] = { m._13, m._23, m._33, m._43 };
            std::memcpy(gi.world0, w0, sizeof(w0));
            std::memcpy(gi.world1, w1, sizeof(w1));
            std::memcpy(gi.world2, w2, sizeof(w2));

            const float sx = std::sqrt(m._11 * m._11 + m._12 * m._12 + m._13 * m._13);
            const float sy = std::sqrt(m._21 * m._21 + m._22 * m._22 + m._23 * m._23);
            const float sz = std::sqrt(m._31 * m._31 + m._32 * m._32 + m._33 * m._33);
            const float maxS = std::max({ sx, sy, sz });
            const float minS = std::min({ sx, sy, sz });
            gi.maxScale = maxS;
            gi.flags = (minS <= 0.0f || maxS / minS > 1.001f) ? kInstanceFlagNonUniformScale : kInstanceFlagNone;
            if (pi.questTree && (!pi.condition || !pi.treePlacement || pi.cellIndex != kInvalidCell)) {
                SetError(outError, "Independent quest tree requires a live visibility bit.");
                return false;
            }
            if (pi.condition) {
                if (pi.condition > conditions.size() * 32u) {
                    SetError(outError, "Instance references a missing condition word.");
                    return false;
                }
                box.condition = gridBits + pi.condition - 1u;
            }

            // Column-vector normal matrix = inverse of the row-vector 3x3 block.
            const XMMATRIX a3 = XMMatrixSet(m._11, m._12, m._13, 0.0f, m._21, m._22, m._23, 0.0f, m._31, m._32, m._33, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
            XMVECTOR det;
            const XMMATRIX inv = XMMatrixInverse(&det, a3);
            XMFLOAT4X4 invF;
            XMStoreFloat4x4(&invF, inv);
            const float n0[4] = { invF._11, invF._12, invF._13, 0.0f };
            const float n1[4] = { invF._21, invF._22, invF._23, 0.0f };
            const float n2[4] = { invF._31, invF._32, invF._33, 0.0f };
            std::memcpy(gi.normal0, n0, sizeof(n0));
            std::memcpy(gi.normal1, n1, sizeof(n1));
            std::memcpy(gi.normal2, n2, sizeof(n2));
            gi.normal0[3] = pi.snow.x;
            gi.normal1[3] = pi.snow.y;
            gi.normal2[3] = XMVectorGetX(det) < 0 ? -1.0f : 1.0f;

            const float* c = ag.lodSphere;
            if (pi.spin.Active()) {
                gi.flags |= kInstanceFlagAnimated;
                // Rotation-invariant conservative sphere centered at the local spin pivot so frustum & Hi-Z culling
                // remain exact at every angle without rewriting m_instanceBounds every frame.
                const float* p = pi.spin.pivot;
                const float dx = c[0] - p[0], dy = c[1] - p[1], dz = c[2] - p[2];
                const float rSpin = std::sqrt(dx * dx + dy * dy + dz * dz) + c[3];
                box.worldSphere[0] = w0[0] * p[0] + w0[1] * p[1] + w0[2] * p[2] + w0[3];
                box.worldSphere[1] = w1[0] * p[0] + w1[1] * p[1] + w1[2] * p[2] + w1[3];
                box.worldSphere[2] = w2[0] * p[0] + w2[1] * p[1] + w2[2] * p[2] + w2[3];
                box.worldSphere[3] = rSpin * maxS;
            } else {
                box.worldSphere[0] = w0[0] * c[0] + w0[1] * c[1] + w0[2] * c[2] + w0[3];
                box.worldSphere[1] = w1[0] * c[0] + w1[1] * c[1] + w1[2] * c[2] + w1[3];
                box.worldSphere[2] = w2[0] * c[0] + w2[1] * c[1] + w2[2] * c[2] + w2[3];
                box.worldSphere[3] = c[3] * maxS;
            }

            gi.assetIndex = pi.assetIndex;
            const auto available = assetMaterialCount[pi.assetIndex];
            const auto range = pi.materials;
            if (range.offset > available || range.count > available - range.offset || (range.offset && !range.count)) {
                SetError(outError, "Instance material range exceeds its asset.");
                return false;
            }
            gi.materialBase = assetMaterialBase[pi.assetIndex] + range.offset;
            gi.materialCount = range.count ? range.count : available;
            // A single coverage rule must apply across the whole refinement graph.
            // Keep opaque, mixed and single-sided assets on the existing exact cut.
            constexpr auto foliage = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
            if (gi.materialCount == 1 && ag.levelCount > 1 && (materials[gi.materialBase].flags & foliage) == foliage) {
                gi.flags |= kInstanceFlagFoliageTransition;
            }
            if (pi.treePlacement && canopies[pi.assetIndex].density > 0.f) gi.flags |= kInstanceFlagTreePlacement;
            if (pi.treePlacement) gi.flags |= kInstanceFlagTreeSway;
            const bool fullLod = (pi.worldFlags & 0x10000u) != 0u;
            if (fullLod) gi.flags |= kInstanceFlagFullLod;
            gi.flags |= (static_cast<std::uint32_t>(pi.emittanceIndex) << kInstanceFlagEmittanceShift);
            gi.treeSupportSplit = pi.treePlacement && (pi.cellIndex != kInvalidCell || pi.questTree)
                ? treeSplits[pi.assetIndex] : 0u;
            box.cellIndex = pi.cellIndex;
            if (pi.cellIndex != kInvalidCell) {
                m_cellCount = std::max(m_cellCount, pi.cellIndex + 1u);
            }
            const auto instIdx = static_cast<std::uint32_t>(instances.size());
            if (pi.spin.Active()) {
                m_animatedInstances.push_back(AnimatedInstance{ instIdx, pi.world, pi.spin, gi });
                if (pi.spin.phase != 0.0f) {
                    m_animDirty = true;
                }
            }
            bool addedObjectPlacement = false;
            if (pi.formId != 0u) {
                m_formInstances.push_back({pi.formId, instIdx, pi.cellIndex, box.condition});
                if (fullLod || (pi.worldFlags & 0x400u)) {
                    m_persistentRefs.push_back(PersistentRefCandidate{
                        pi.formId, pi.cellX, pi.cellY, static_cast<std::uint8_t>(fullLod), {},
                        pi.baseFormId, { pi.world._41, pi.world._42, pi.world._43 }, pi.rotation, pi.scale });
                } else if (pi.cellIndex < gridBits && !pi.questTree && !pi.spin.Active()) {
                    m_objectPlacements.push_back({pi.cellIndex, pi.formId, instIdx});
                    gi.flags |= kInstanceFlagShadowOverlap;
                    addedObjectPlacement = true;
                }
            }
            InstanceCookedMeta cookedMeta{};
            cookedMeta.baseFormId = pi.baseFormId;
            cookedMeta.worldFlags = pi.worldFlags;
            cookedMeta.pos = { pi.world._41, pi.world._42, pi.world._43 };
            cookedMeta.rot = pi.rotation;
            cookedMeta.scale = pi.scale > 0.0f ? pi.scale : 1.0f;
            std::uint32_t matOr = 0u;
            std::uint32_t matAnd = gi.materialCount > 0u ? 0xFFFFu : 0u;
            for (std::uint32_t mIdx = 0; mIdx < gi.materialCount; ++mIdx) {
                const std::uint32_t mFlags = materials[gi.materialBase + mIdx].flags & 0xFFFFu;
                matOr |= mFlags;
                matAnd &= mFlags;
            }
            cookedMeta.materialFlagsOr = static_cast<std::uint16_t>(matOr);
            cookedMeta.materialFlagsAnd = static_cast<std::uint16_t>(matAnd);
            if (pi.snow.x != 0.0f || pi.snow.y != 0.0f) cookedMeta.flags |= InstanceCookedMeta::kHasSnow;
            if (pi.spin.Active()) cookedMeta.flags |= InstanceCookedMeta::kAnimated;
            if (pi.questTree) cookedMeta.flags |= InstanceCookedMeta::kQuestTree;
            if (addedObjectPlacement) cookedMeta.flags |= InstanceCookedMeta::kObjectPlacement;
            m_instanceCookedMeta.push_back(cookedMeta);
            instances.push_back(gi);
            bounds.push_back(box);
        }
        std::sort(m_formInstances.begin(), m_formInstances.end());
        std::sort(m_objectPlacements.begin(), m_objectPlacements.end());
        std::sort(m_persistentRefs.begin(), m_persistentRefs.end(),
            [](const PersistentRefCandidate& a, const PersistentRefCandidate& b) { return a.formId < b.formId; });
        m_persistentRefs.erase(
            std::unique(m_persistentRefs.begin(), m_persistentRefs.end(),
                [](const PersistentRefCandidate& a, const PersistentRefCandidate& b) { return a.formId == b.formId; }),
            m_persistentRefs.end());
        m_hiddenInstances.clear();
        m_hiddenFormIdSet.clear();
        m_scratchHiddenInstances.clear();
        m_scratchHiddenFormInstances.clear();
        m_instanceCount = static_cast<std::uint32_t>(instances.size());
        // Always covers the full live-Skyrim 256x256 cell window so ActiveCellMask uploads map 1:1.
        if (!conditions.empty() && m_cellCount > gridBits) {
            SetError(outError, "Conditional scenes require the Skyrim cell grid.");
            return false;
        }
        const auto cellWords = std::max<std::size_t>(kCellMaskWords, (static_cast<std::size_t>(m_cellCount) + 31u) / 32u);
        const auto instWords = (static_cast<std::size_t>(m_instanceCount) + 31u) / 32u;
        m_cellWords = cellWords;
        m_conditionWords = conditions.size();
        m_instanceMaskOffset = cellWords + conditions.size();
        m_instanceMaskWords = instWords;
        m_cellBits.assign(m_instanceMaskOffset + m_instanceMaskWords, 0xFFFFFFFFu);
        // Two more independent bit planes: temporary cell exceptions, then what blends over the game's copy.
        m_cellBits.resize(m_cellBits.size() + 2u * m_instanceMaskWords, 0u);
        std::copy(conditions.begin(), conditions.end(), m_cellBits.begin() + m_cellWords);
        m_phase2InstanceCapacity = std::max(m_instanceCount, 1u);

        // Geometry: static full upload, or pinned roots + fixed-size streaming pool (BuildStreamingState moves the
        // vertex / triangle arrays into the CPU backing store and patches the pinned clusters' offsets).
        ResetStreamingState();
        // Totals include the disk-resident non-root geometry of partial assets (what a static upload would need).
        const auto vertexCount = static_cast<std::uint32_t>(std::min<std::uint64_t>(vertices.size() + diskOnlyVertices, 0xFFFFFFFFull));
        const auto triangleCount = static_cast<std::uint32_t>(std::min<std::uint64_t>(triangles.size() + diskOnlyTriangles, 0xFFFFFFFFull));
        const std::uint64_t staticGeometryBytes = static_cast<std::uint64_t>(vertexCount) * sizeof(SnanGpuVertex) + static_cast<std::uint64_t>(triangleCount) * 4u;
        const bool streaming = m_stream.poolBytesSetting > 0 && !groups.empty();
        // A static upload can show the entire original cut without changing the
        // adaptive DAG. Append one compact list per mesh to the existing SRV.
        // Bound each batch for the worst case (every placement enabled and
        // every cluster on screen), independently of cell and parent masks.
        m_originalBatches.clear();
        if (!streaming && !anyDisk && !instances.empty()) {
            struct Range { std::uint32_t offset{}, count{}; std::uint64_t triangles{}; };
            std::vector<Range> ranges(assetsGpu.size());
            const auto groupWords = sortedGroups.size();
            for (std::size_t i = 0; i < assetsGpu.size(); ++i) {
                auto& r = ranges[i];
                r.offset = static_cast<UINT>(sortedGroups.size());
                const auto& asset = assetsGpu[i];
                for (UINT j = 0; j < asset.clusterCount; ++j) {
                    const auto id = asset.clusterOffset + j;
                    if (clusters[id].refinedGroup != -1) continue;
                    sortedGroups.push_back(id);
                    ++r.count;
                    r.triangles += UnpackClusterTriangleCount(clusters[id].packedCounts);
                }
            }
            std::uint32_t clusterLimit = std::min(m_config.candidateCapacity, m_config.survivorCapacity);
            if (compressedVramActive) {
                std::uint32_t maxV = 1u, maxT = 1u;
                for (const auto& c : clusters) {
                    maxV = std::max<std::uint32_t>(maxV, UnpackClusterVertexCount(c.packedCounts));
                    maxT = std::max<std::uint32_t>(maxT, UnpackClusterTriangleCount(c.packedCounts));
                }
                const std::uint64_t slotB = static_cast<std::uint64_t>(maxV) * sizeof(SnanGpuVertex) + static_cast<std::uint64_t>(maxT) * 4ull;
                const std::uint64_t cacheB = static_cast<std::uint64_t>(std::clamp(m_config.decodedCacheMB, 8u, 256u)) << 20u;
                const std::uint32_t totalS = static_cast<std::uint32_t>(std::max<std::uint64_t>(2ull, cacheB / std::max<std::uint64_t>(1ull, slotB)));
                const std::uint32_t usableS = m_forceDecodedCacheUsableSlotsForTests ? m_forceDecodedCacheUsableSlotsForTests : (totalS - 1u);
                clusterLimit = std::min(clusterLimit, std::min(usableS, 65535u));
            }
            std::uint64_t n = 0, tris = 0;
            for (UINT i = 0; i < m_instanceCount; ++i) {
                auto& inst = instances[i];
                const auto& r = ranges[inst.assetIndex];
                if (!r.triangles || r.count > clusterLimit || r.triangles > m_config.visibleTriangleCapacity) {
                    // Keep adaptive rendering available on unusually small buffers.
                    m_originalBatches.clear();
                    sortedGroups.resize(groupWords);
                    break;
                }
                if (!i || n + r.count > clusterLimit || tris + r.triangles > m_config.visibleTriangleCapacity) {
                    m_originalBatches.push_back({ i, 0 });
                    n = tris = 0;
                }
                inst.originalOffset = r.offset;
                inst.originalCount = r.count;
                n += r.count;
                tris += r.triangles;
                ++m_originalBatches.back().count;
            }
        }
        bool ok = true;
        if (anyDisk && !streaming) {
            SetError(outError, "Disk-backed assets require a non-empty streaming scene.");
            return false;
        }
        if (compressedVramActive) {
            ok = BuildCompressedVramResources(streaming, vertices, triangles, clusters, groups, assetsGpu,
                                              std::move(assetDisk), std::move(canopies), std::move(preBitstream),
                                              outError, outBitstreamAllocFailed);
        } else if (streaming) {
            ok = BuildStreamingState(vertices, triangles, clusters, groups, assetsGpu, std::move(assetDisk),
                                     std::move(canopies), std::move(preBitstream), outError, outBitstreamAllocFailed);
        } else {
            ok = CreateStructuredBuffer(m_vertices, sizeof(SnanGpuVertex), static_cast<std::uint32_t>(vertices.size()), vertices.data(), false, outError) &&
                 CreateStructuredBuffer(m_triangles, 4u, static_cast<std::uint32_t>(triangles.size()), triangles.data(), false, outError) &&
                 CreateStructuredBuffer(m_residency, 4u, 0u, &kZeroWord, false, outError) &&
                 CreateRawBuffer(m_stats, kStatCount * 4u, true, false, false, outError);
        }
        // The shadow cache draws the kept groups only: no disk offsets or
        // streamable cluster data are safe for it. Roots are the coarsest.
        for (auto& g : groups) g.depth |= DistantSun::rootGroup;
        for (const auto& c : clusters)
            if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < groups.size())
                groups[c.refinedGroup].depth &= ~DistantSun::rootGroup;
        m_distantSun.valid = false;
        const bool clustersNeedUav = streaming || m_stream.compressedVramPool;
        ok = ok &&
            CreateStructuredBuffer(m_clusters, sizeof(SnanGpuCluster), static_cast<std::uint32_t>(clusters.size()), clusters.data(), clustersNeedUav, outError) &&
            CreateStructuredBuffer(m_groups, sizeof(SnanGpuGroup), static_cast<std::uint32_t>(groups.size()), groups.data(), false, outError) &&
            CreateStructuredBuffer(m_assets, sizeof(NaniteAssetGpu), static_cast<std::uint32_t>(assetsGpu.size()), assetsGpu.data(), false, outError) &&
            CreateStructuredBuffer(m_levels, sizeof(NaniteLevelGpu), static_cast<std::uint32_t>(levels.size()), levels.data(), false, outError) &&
            CreateStructuredBuffer(m_sortedGroups, 4u, static_cast<std::uint32_t>(sortedGroups.size()), sortedGroups.data(), false, outError) &&
            CreateStructuredBuffer(m_materials, sizeof(NaniteMaterialGpu), static_cast<std::uint32_t>(materials.size()), materials.data(), false, outError) &&
            CreateStructuredBuffer(m_instances, sizeof(NaniteInstanceGpu), m_instanceCount, instances.data(), false, outError) &&
            CreateStructuredBuffer(m_instanceBounds, sizeof(InstanceBoundsGpu), m_instanceCount, bounds.data(), false, outError) &&
            CreateStructuredBuffer(m_cellMask, 4u, static_cast<std::uint32_t>(m_cellBits.size()), m_cellBits.data(), false, outError) &&
            CreateStructuredBuffer(m_phase2Instances, 4u, m_phase2InstanceCapacity, nullptr, true, outError);
        if (!ok) {
            ResetStreamingState();
            return false;
        }

        // Part 3A: Opt-in GPU hierarchical BVH node/root forest validation & upload.
        // Any malformed BVH falls back cleanly to flat culling rather than aborting CommitScene (M5).
        m_bvhNodes = {};
        m_bvhRoots = {};
        m_assetBvhMeta = {};
        m_bvhIndirectArgs = {};
        m_bvhStats = {};
        m_bvhStatsStaging.Reset();
        m_bvhSceneReady = false;
        m_bvhRanLastFrame = false;
        m_gpuBvhMinClustersActive = 0u;
        m_bvhEligibleAssets = 0u;
        m_bvhFallbackReason.clear();
        std::uint64_t bvhGpuBytes = 0ull;
        if (m_config.gpuBvhCull) {
            auto buildBvh = [&](std::string& bvhErr) -> bool {
                std::vector<SnanGpuBvhNode> allBvhNodes;
                std::vector<std::pair<std::uint32_t, std::uint32_t>> allBvhRoots;
                std::vector<std::pair<std::uint32_t, std::uint32_t>> allAssetBvhMeta;
                allAssetBvhMeta.reserve(m_pendingAssets.size());

                auto finiteSphere = [](const float c[3], float r) {
                    return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]) &&
                           std::isfinite(r) && r >= 0.0f;
                };
                auto expandSphere = [](SnanGpuBvhNode& dst, const float c[3], float r) {
                    const float dx = c[0] - dst.center[0];
                    const float dy = c[1] - dst.center[1];
                    const float dz = c[2] - dst.center[2];
                    dst.radius = std::max(dst.radius, std::sqrt(dx * dx + dy * dy + dz * dz) + r);
                };
                auto groupMinRefined = [&](const SnanAsset& a, std::uint32_t gi) -> float {
                    const auto& grp = a.groups[gi];
                    float mn = FLT_MAX;
                    for (std::uint32_t ci = 0u; ci < grp.clusterCount; ++ci) {
                        const auto& cl = a.clusters[grp.clusterOffset + ci];
                        const float re = cl.refinedGroup < 0 ? 0.0f : a.groups[static_cast<std::size_t>(cl.refinedGroup)].error;
                        mn = std::min(mn, re);
                    }
                    return grp.clusterCount ? mn : 0.0f;
                };

                std::uint32_t eligibleAssets = 0u;
                for (std::size_t ai = 0; ai < m_pendingAssets.size(); ++ai) {
                    const SnanAsset& a = m_pendingAssets[ai].asset;
                    if (a.clusters.size() < m_config.gpuBvhMinClusters) {
                        // Hybrid GpuBvhCull: small assets stay on the zero-overhead flat GroupCullCS path.
                        allAssetBvhMeta.emplace_back(0u, 0u);
                        continue;
                    }
                    ++eligibleAssets;
                    const std::uint32_t gBase = assetsGpu[ai].groupOffset;
                    const std::uint32_t cBase = assetsGpu[ai].clusterOffset;
                    const bool bsInflate = bvhSnapInfo[ai].first;
                    const std::int8_t bsExp = bvhSnapInfo[ai].second;
                    const std::uint32_t bvhBase = static_cast<std::uint32_t>(allBvhNodes.size());
                    const std::uint32_t rootOffset = static_cast<std::uint32_t>(allBvhRoots.size());

                    if (a.bvhNodes.empty()) {
                        for (std::uint32_t gi = 0u; gi < a.groups.size(); ++gi) {
                            const auto& grp = groups[gBase + gi];
                            if (!finiteSphere(grp.center, grp.radius) || !std::isfinite(grp.error) || grp.error < 0.0f) {
                                bvhErr = "GPU BVH: non-finite or negative group bounds/error.";
                                return false;
                            }
                            SnanGpuBvhNode leaf{};
                            std::copy_n(grp.center, 3, leaf.center);
                            leaf.radius = grp.radius;
                            leaf.error = grp.error;
                            leaf.groupIndex = static_cast<std::int32_t>(gBase + gi);
                            for (std::uint32_t ci = 0u; ci < grp.clusterCount; ++ci) {
                                const auto& cl = clusters[cBase + a.groups[gi].clusterOffset + ci];
                                if (!finiteSphere(cl.center, cl.radius)) {
                                    bvhErr = "GPU BVH: non-finite or negative cluster bounds.";
                                    return false;
                                }
                                expandSphere(leaf, cl.center, cl.radius);
                            }
                            const std::uint32_t nodeIdx = static_cast<std::uint32_t>(allBvhNodes.size());
                            allBvhNodes.push_back(leaf);
                            allBvhRoots.emplace_back(nodeIdx, std::bit_cast<std::uint32_t>(groupMinRefined(a, gi)));
                        }
                    } else {
                        if (a.submeshes.empty()) {
                            bvhErr = "GPU BVH: asset has bvhNodes without submesh records.";
                            return false;
                        }
                        std::vector<SnanGpuBvhNode> localNodes = a.bvhNodes;
                        if (bsInflate) {
                            for (auto& ln : localNodes) {
                                ln.radius = InflateSnappedRadiusUp(ln.radius, bsExp);
                            }
                        }
                        std::vector<std::uint8_t> nodeState(localNodes.size(), 0u); // 0=unvisited, 1=active, 2=done
                        std::vector<std::uint32_t> groupSeen(a.groups.size(), 0u);
                        std::vector<float> nodeMinRef(localNodes.size(), FLT_MAX);
                        std::vector<std::uint32_t> nodePeakStack(localNodes.size(), 1u);
                        std::vector<std::uint32_t> localRoots;

                        for (const auto& sm : a.submeshes) {
                            if (static_cast<std::uint64_t>(sm.bvhNodeOffset) + sm.bvhNodeCount > localNodes.size() ||
                                sm.levelCount > sm.bvhNodeCount) {
                                bvhErr = "GPU BVH: submesh bvhNode range out of bounds.";
                                return false;
                            }
                            for (std::uint32_t l = 0u; l < sm.levelCount; ++l) {
                                const std::uint32_t rIdx = sm.bvhNodeOffset + l;
                                const auto& rn = localNodes[rIdx];
                                if (rn.groupIndex < 0 && rn.childCount == 0u) {
                                    continue; // Skip explicit empty MiniDagBuilder level root.
                                }
                                localRoots.push_back(rIdx);
                            }
                        }

                        struct Frame { std::uint32_t idx; std::uint32_t depth; bool post; };
                        std::vector<Frame> stack;
                        for (const std::uint32_t rIdx : localRoots) {
                            stack.push_back({ rIdx, 1u, false });
                            while (!stack.empty()) {
                                const Frame fr = stack.back();
                                stack.pop_back();
                                if (fr.idx >= localNodes.size()) {
                                    bvhErr = "GPU BVH: node index out of bounds.";
                                    return false;
                                }
                                if (fr.depth > 64u) {
                                    bvhErr = "GPU BVH: traversal depth exceeds SM5.0 stack limit (64).";
                                    return false;
                                }
                                auto& n = localNodes[fr.idx];
                                if (fr.post) {
                                    nodeState[fr.idx] = 2u;
                                    float minRef = FLT_MAX;
                                    float maxChildErr = 0.0f;
                                    std::uint32_t peakStack = n.childCount;
                                    for (std::uint32_t c = 0u; c < n.childCount; ++c) {
                                        const auto& ch = localNodes[n.childOffset + c];
                                        expandSphere(n, ch.center, ch.radius);
                                        minRef = std::min(minRef, nodeMinRef[n.childOffset + c]);
                                        maxChildErr = std::max(maxChildErr, ch.error);
                                        peakStack = std::max(peakStack, c + nodePeakStack[n.childOffset + c]);
                                    }
                                    if (!std::isfinite(n.radius) || n.error < maxChildErr * (1.0f - 1e-5f)) {
                                        bvhErr = "GPU BVH: internal node error lower than child error or radius non-finite (M3).";
                                        return false;
                                    }
                                    if (peakStack > 64u) {
                                        bvhErr = "GPU BVH: peak traversal stack occupancy exceeds SM5.0 limit of 64 (M4).";
                                        return false;
                                    }
                                    nodePeakStack[fr.idx] = peakStack;
                                    nodeMinRef[fr.idx] = (minRef == FLT_MAX) ? 0.0f : minRef;
                                    continue;
                                }
                                if (nodeState[fr.idx] == 1u) {
                                    bvhErr = "GPU BVH: cycle detected in bvhNodes.";
                                    return false;
                                }
                                if (nodeState[fr.idx] == 2u) {
                                    bvhErr = "GPU BVH: duplicate visit / shared node detected in bvhNodes.";
                                    return false;
                                }
                                if (!finiteSphere(n.center, n.radius) || !std::isfinite(n.error) || n.error < 0.0f) {
                                    bvhErr = "GPU BVH: non-finite or negative node bounds/error (M3).";
                                    return false;
                                }
                                if (n.groupIndex >= 0) {
                                    if (n.childCount != 0u || static_cast<std::size_t>(n.groupIndex) >= a.groups.size()) {
                                        bvhErr = "GPU BVH: invalid leaf node groupIndex or childCount.";
                                        return false;
                                    }
                                    const auto gi = static_cast<std::uint32_t>(n.groupIndex);
                                    ++groupSeen[gi];
                                    const auto& grp = groups[gBase + gi];
                                    if (!finiteSphere(grp.center, grp.radius) || !std::isfinite(grp.error) || grp.error < 0.0f ||
                                        n.error < grp.error * (1.0f - 1e-5f)) {
                                        bvhErr = "GPU BVH: leaf node error lower than group error or group bounds non-finite (M3).";
                                        return false;
                                    }
                                    expandSphere(n, grp.center, grp.radius);
                                    for (std::uint32_t ci = 0u; ci < grp.clusterCount; ++ci) {
                                        const auto& cl = clusters[cBase + a.groups[gi].clusterOffset + ci];
                                        if (!finiteSphere(cl.center, cl.radius)) {
                                            bvhErr = "GPU BVH: non-finite or negative cluster bounds (M3).";
                                            return false;
                                        }
                                        expandSphere(n, cl.center, cl.radius);
                                    }
                                    if (!std::isfinite(n.radius)) {
                                        bvhErr = "GPU BVH: expanded leaf radius non-finite (M3).";
                                        return false;
                                    }
                                    nodePeakStack[fr.idx] = 1u;
                                    nodeMinRef[fr.idx] = groupMinRefined(a, gi);
                                    nodeState[fr.idx] = 2u;
                                } else {
                                    if (n.childCount == 0u ||
                                        static_cast<std::uint64_t>(n.childOffset) + n.childCount > localNodes.size()) {
                                        bvhErr = "GPU BVH: internal node child range out of bounds.";
                                        return false;
                                    }
                                    if (n.childCount > 64u) {
                                        bvhErr = "GPU BVH: node childCount exceeds SM5.0 stack limit of 64 (M4).";
                                        return false;
                                    }
                                    nodeState[fr.idx] = 1u;
                                    stack.push_back({ fr.idx, fr.depth, true });
                                    for (std::uint32_t c = 0u; c < n.childCount; ++c) {
                                        stack.push_back({ n.childOffset + c, fr.depth + 1u, false });
                                    }
                                }
                            }
                        }

                        for (std::size_t gi = 0; gi < groupSeen.size(); ++gi) {
                            if (groupSeen[gi] != 1u) {
                                bvhErr = "GPU BVH: group coverage mismatch (expected each group visited exactly once).";
                                return false;
                            }
                        }

                        for (auto& n : localNodes) {
                            if (n.groupIndex >= 0) {
                                n.groupIndex += static_cast<std::int32_t>(gBase);
                            } else if (n.childCount > 0u) {
                                n.childOffset += bvhBase;
                            }
                            allBvhNodes.push_back(n);
                        }
                        for (const std::uint32_t rIdx : localRoots) {
                            allBvhRoots.emplace_back(bvhBase + rIdx, std::bit_cast<std::uint32_t>(nodeMinRef[rIdx]));
                        }
                    }

                    const std::uint32_t rootCount = static_cast<std::uint32_t>(allBvhRoots.size()) - rootOffset;
                    allAssetBvhMeta.emplace_back(rootOffset, rootCount);
                }

                if (allBvhNodes.size() > 0x7FFFFFFFull) {
                    bvhErr = "GPU BVH: node count exceeds 31-bit traversal stack encoding.";
                    return false;
                }
                if (allBvhNodes.empty()) {
                    allBvhNodes.push_back(SnanGpuBvhNode{});
                }
                if (allBvhRoots.empty()) {
                    allBvhRoots.emplace_back(0u, 0u);
                }
                if (allAssetBvhMeta.empty()) {
                    allAssetBvhMeta.emplace_back(0u, 0u);
                }

                const bool bvhOk =
                    CreateStructuredBuffer(m_bvhNodes, sizeof(SnanGpuBvhNode), static_cast<std::uint32_t>(allBvhNodes.size()), allBvhNodes.data(), false, &bvhErr) &&
                    CreateStructuredBuffer(m_bvhRoots, 8u, static_cast<std::uint32_t>(allBvhRoots.size()), allBvhRoots.data(), false, &bvhErr) &&
                    CreateStructuredBuffer(m_assetBvhMeta, 8u, static_cast<std::uint32_t>(allAssetBvhMeta.size()), allAssetBvhMeta.data(), false, &bvhErr) &&
                    CreateRawBuffer(m_bvhIndirectArgs, 16u, true, false, true, &bvhErr) &&
                    CreateRawBuffer(m_bvhStats, 32u, true, false, false, &bvhErr);
                if (!bvhOk) {
                    return false;
                }
                D3D11_BUFFER_DESC stgDesc{};
                stgDesc.ByteWidth = 32u;
                stgDesc.Usage = D3D11_USAGE_STAGING;
                stgDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                if (FAILED(m_device->CreateBuffer(&stgDesc, nullptr, m_bvhStatsStaging.ReleaseAndGetAddressOf()))) {
                    bvhErr = "Failed to create BVH stats staging buffer.";
                    return false;
                }
                m_bvhEligibleAssets = eligibleAssets;
                bvhGpuBytes = allBvhNodes.size() * sizeof(SnanGpuBvhNode) +
                              allBvhRoots.size() * 8u + allAssetBvhMeta.size() * 8u + 16u + 32u;
                return true;
            };

            std::string bvhErr;
            if (buildBvh(bvhErr)) {
                m_bvhSceneReady = true;
                m_gpuBvhMinClustersActive = m_config.gpuBvhMinClusters;
            } else {
                m_bvhNodes = {};
                m_bvhRoots = {};
                m_assetBvhMeta = {};
                m_bvhIndirectArgs = {};
                m_bvhStats = {};
                m_bvhStatsStaging.Reset();
                m_bvhSceneReady = false;
                m_bvhEligibleAssets = 0u;
                m_gpuBvhMinClustersActive = 0u;
                m_bvhFallbackReason = bvhErr;
                bvhGpuBytes = 0ull;
            }
        }

        m_summary = SceneGpuSummary{};
        m_summary.assetCount = static_cast<std::uint32_t>(assetsGpu.size());
        m_summary.instanceCount = m_instanceCount;
        m_summary.clusterCount = static_cast<std::uint32_t>(clusters.size());
        m_summary.groupCount = static_cast<std::uint32_t>(groups.size());
        m_summary.vertexCount = vertexCount;
        m_summary.triangleCount = triangleCount;
        m_summary.materialCount = static_cast<std::uint32_t>(materials.size());
        m_summary.bucketCount = m_bucketCount;
        m_summary.streaming = streaming;
        m_summary.staticGeometryBytes = staticGeometryBytes;
        m_summary.geometryBytes = m_stream.compressedVramPool
            ? (static_cast<std::uint64_t>(m_decodedCache.tier1TotalWords) * 4ull + m_decodedCache.decodedCacheBytes)
            : (streaming
                ? (m_stream.compact
                       ? (static_cast<std::uint64_t>(m_stream.pinnedVertices) + m_stream.poolVertices) * sizeof(SnanGpuVertex) +
                         (static_cast<std::uint64_t>(m_stream.pinnedTriangles) + m_stream.poolTriangles) * 4u
                       : (static_cast<std::uint64_t>(m_stream.pinnedVertices) + static_cast<std::uint64_t>(m_stream.slotCount) * m_stream.slotVertices) * sizeof(SnanGpuVertex) +
                         (static_cast<std::uint64_t>(m_stream.pinnedTriangles) + static_cast<std::uint64_t>(m_stream.slotCount) * m_stream.slotTriangles) * 4u)
                : staticGeometryBytes);
        const std::uint64_t streamingOverheadBytes = streaming
            ? static_cast<std::uint64_t>(m_stream.residencyBits.size()) * 4u + static_cast<std::uint64_t>(m_stream.groupWords) * 16u * (1u + kQueryRingSize) +
              static_cast<std::uint64_t>(m_stream.uploadDataCapacityWords) * 4u +
              static_cast<std::uint64_t>(m_stream.uploadCmdCapacity) * 16u +
              static_cast<std::uint64_t>(m_stream.bitstreamUploadCmdCapacity) * sizeof(BitstreamDecodeCmdGpu)
            : 0u;
        m_summary.visibleTriangleBytes = std::uint64_t(m_config.PhysicalTriangleCapacity()) * (m_config.indexedObjects ? 12u : 8u);
        m_summary.candidateBytes = std::uint64_t(m_config.candidateCapacity) * 16u;
        m_summary.clusterScratchBytes = std::uint64_t(std::max(m_config.chunkCapacity, m_config.survivorCapacity)) * 16u;
        m_summary.gpuBytes = m_summary.geometryBytes + streamingOverheadBytes + bvhGpuBytes + clusters.size() * sizeof(SnanGpuCluster) +
                             groups.size() * sizeof(SnanGpuGroup) +
                             instances.size() * sizeof(NaniteInstanceGpu) + bounds.size() * sizeof(InstanceBoundsGpu) +
                             m_summary.clusterScratchBytes + m_summary.candidateBytes + m_summary.visibleTriangleBytes;

        m_cellMaskDirty = false;
        m_sceneCommitted = true;
        ++m_sceneGeneration;
        ForgetHiZ();
        RefreshStreamingStats();
        return true;
    }

    bool D3D11NaniteRenderer::ReadbackAssetGpuBoundsForTests(std::uint32_t assetIndex, float outAabbMin[3],
                                                            float outAabbMax[3], float outLodSphere[4]) const
    {
        if (!m_device || !m_context || !m_assets.buffer || assetIndex >= m_summary.assetCount) {
            return false;
        }
        D3D11_BUFFER_DESC sd{};
        sd.ByteWidth = sizeof(NaniteAssetGpu);
        sd.Usage = D3D11_USAGE_STAGING;
        sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Buffer> staging;
        if (FAILED(m_device->CreateBuffer(&sd, nullptr, staging.GetAddressOf()))) {
            return false;
        }
        D3D11_BOX srcBox{};
        srcBox.left = assetIndex * static_cast<UINT>(sizeof(NaniteAssetGpu));
        srcBox.right = srcBox.left + static_cast<UINT>(sizeof(NaniteAssetGpu));
        srcBox.top = 0u;
        srcBox.bottom = 1u;
        srcBox.front = 0u;
        srcBox.back = 1u;
        m_context->CopySubresourceRegion(staging.Get(), 0u, 0u, 0u, 0u, m_assets.buffer.Get(), 0u, &srcBox);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(staging.Get(), 0u, D3D11_MAP_READ, 0u, &mapped)) || !mapped.pData) {
            return false;
        }
        NaniteAssetGpu ag{};
        std::memcpy(&ag, mapped.pData, sizeof(ag));
        m_context->Unmap(staging.Get(), 0u);
        std::copy_n(ag.aabbMin, 3, outAabbMin);
        std::copy_n(ag.aabbMax, 3, outAabbMax);
        std::copy_n(ag.lodSphere, 4, outLodSphere);
        return true;
    }

    void D3D11NaniteRenderer::ReleaseSceneSourceData()
    {
        std::vector<PendingAsset>().swap(m_pendingAssets);
        std::vector<PendingInstance>().swap(m_pendingInstances);
    }

    void D3D11NaniteRenderer::SetCellVisible(std::uint32_t cellIndex, bool visible)
    {
        const std::size_t word = cellIndex / 32u;
        if (word >= m_cellWords) {
            return;
        }
        const std::uint32_t bit = 1u << (cellIndex % 32u);
        const std::uint32_t before = m_cellBits[word];
        m_cellBits[word] = visible ? (before | bit) : (before & ~bit);
        if (m_cellBits[word] != before) {
            m_cellMaskDirty = true;
        }
    }

    void D3D11NaniteRenderer::SetCellVisibilityMask(std::span<const std::uint32_t> words)
    {
        const std::size_t n = std::min(words.size(), m_cellWords);
        if (n != 0 && std::memcmp(m_cellBits.data(), words.data(), n * sizeof(std::uint32_t)) != 0) {
            std::memcpy(m_cellBits.data(), words.data(), n * sizeof(std::uint32_t));
            m_cellMaskDirty = true;
        }
    }

    bool D3D11NaniteRenderer::SetConditionVisibilityMask(std::span<const std::uint32_t> words)
    {
        if (words.size() != m_conditionWords || !m_sceneCommitted)
            return false;
        auto first = m_cellBits.begin() + m_cellWords;
        if (!std::equal(words.begin(), words.end(), first)) {
            std::copy(words.begin(), words.end(), first);
            m_cellMaskDirty = m_conditionsDirty = true;
        }
        return true;
    }

    std::span<const ObjectPlacement> D3D11NaniteRenderer::ObjectPlacements(std::uint32_t cell) const
    {
        if (!m_sceneCommitted || cell >= kCellMaskWords * 32u) return {};
        const auto first = std::lower_bound(m_objectPlacements.begin(), m_objectPlacements.end(), ObjectPlacement{cell, 0, 0});
        const auto last = std::lower_bound(first, m_objectPlacements.end(), ObjectPlacement{cell + 1u, 0, 0});
        return {first, last};
    }

    PlacementCoverage D3D11NaniteRenderer::PhotoCoverage(std::uint32_t form, std::uint32_t cell) const
    {
        if (!m_sceneCommitted || !form) return PlacementCoverage::Missing;
        auto it = std::lower_bound(m_formInstances.begin(), m_formInstances.end(), FormInstance{form, 0, 0, 0});
        if (it == m_formInstances.end() || it->form != form) return PlacementCoverage::Missing;
        // Use the current enable-parent bits for every split piece. The cell
        // and live-ref masks still describe the previous pass (possibly a
        // reflection), and are rebuilt from this decision before drawing.
        for (; it != m_formInstances.end() && it->form == form; ++it) {
            if (cell >= kCellMaskWords * 32u || it->cell != cell ||
                (it->condition && !(m_cellBits[it->condition >> 5u] & (1u << (it->condition & 31u)))))
                return PlacementCoverage::Unavailable;
        }
        return PlacementCoverage::Eligible;
    }

    CookedPlacementQuery D3D11NaniteRenderer::QueryCookedPlacement(
        std::uint32_t formId, std::uint32_t baseFormId,
        const std::array<float, 3>& pos, const std::array<float, 3>& rot, float scale) const noexcept
    {
        CookedPlacementQuery out{};
        if (!m_sceneCommitted || !formId) return out;
        auto it = std::lower_bound(m_formInstances.begin(), m_formInstances.end(), FormInstance{formId, 0, 0, 0});
        if (it == m_formInstances.end() || it->form != formId) return out;

        if (!std::isfinite(scale) || !(scale > 0.0f)) {
            out.status = CookedMatchStatus::TransformMismatch;
            return out;
        }
        const float normScale = scale;
        const float scaleTol = std::max(0.005f, 0.02f * normScale);
        constexpr float kPosTol = 2.0f;
        constexpr float kRotTol = 0.02f;
        constexpr float kTwoPi = 6.28318530717958647692f;
        auto angleMatch = [](float a, float b) noexcept {
            const float diff = std::remainder(a - b, kTwoPi);
            return std::abs(diff) <= kRotTol;
        };
        bool allObjPlacement = true;
        std::uint32_t matAnd = 0xFFFFu;
        for (; it != m_formInstances.end() && it->form == formId; ++it) {
            // Strict fail-closed: any cooked enable-parent condition (even if currently enabled) is quest/state-toggled
            // and must stay on vanilla Creation Engine draws.
            if (it->condition != 0u) {
                out.status = CookedMatchStatus::DisabledCondition;
                return out;
            }
            if (it->instance >= m_instanceCookedMeta.size()) {
                out.status = CookedMatchStatus::Missing;
                return out;
            }
            const auto& meta = m_instanceCookedMeta[it->instance];
            if ((meta.flags & (InstanceCookedMeta::kAnimated | InstanceCookedMeta::kQuestTree)) != 0u) {
                out.status = CookedMatchStatus::AnimatedOrQuest;
                return out;
            }
            // A base-only mismatch can be provisional before a seasonal model
            // is queued. Require a single cooked base and check every piece's
            // transform before reporting a usable placement in that case.
            if (!out.instanceCount) out.cookedBaseFormId = meta.baseFormId;
            if (meta.baseFormId != out.cookedBaseFormId) {
                out.status = CookedMatchStatus::BaseMismatch;
                return out;
            }
            if (!(std::abs(meta.pos[0] - pos[0]) <= kPosTol) ||
                !(std::abs(meta.pos[1] - pos[1]) <= kPosTol) ||
                !(std::abs(meta.pos[2] - pos[2]) <= kPosTol) ||
                !angleMatch(meta.rot[0], rot[0]) ||
                !angleMatch(meta.rot[1], rot[1]) ||
                !angleMatch(meta.rot[2], rot[2]) ||
                !(std::abs(meta.scale - normScale) <= scaleTol)) {
                out.status = CookedMatchStatus::TransformMismatch;
                return out;
            }
            ++out.instanceCount;
            out.materialFlagsOr |= meta.materialFlagsOr;
            matAnd &= meta.materialFlagsAnd;
            out.worldFlags |= meta.worldFlags;
            out.hasSnow = out.hasSnow || ((meta.flags & InstanceCookedMeta::kHasSnow) != 0u);
            allObjPlacement = allObjPlacement && ((meta.flags & InstanceCookedMeta::kObjectPlacement) != 0u);
        }
        out.materialFlagsAnd = out.instanceCount > 0u ? matAnd : 0u;
        out.inObjectPlacements = allObjPlacement && out.instanceCount > 0u;
        if (out.instanceCount)
            out.status = baseFormId && baseFormId == out.cookedBaseFormId
                ? CookedMatchStatus::Matched : CookedMatchStatus::BaseMismatch;
        return out;
    }

    void D3D11NaniteRenderer::UpdateObjectHandoff(std::span<const ObjectPlacement> objects,
                                                  std::span<const ObjectPlacement> dissolve,
                                                  std::span<const std::uint32_t> whitelistForms)
    {
        if (!m_sceneCommitted || m_instanceMaskWords == 0) return;

        const bool objectsUnchanged = std::ranges::equal(m_objectHandoff, objects);
        const bool dissolveUnchanged = std::ranges::equal(m_objectDissolve, dissolve);
        // Fast-path when active-cell whitelist is inactive now and previously (zero default-OFF per-frame sorting).
        if (whitelistForms.empty() && !m_hadWhitelistForms && objectsUnchanged && dissolveUnchanged) {
            return;
        }
        m_hadWhitelistForms = !whitelistForms.empty();

        // Plane 1: per-instance cell-visibility XOR bitplane (object handoff union active-cell whitelist).
        if (!objectsUnchanged) {
            m_objectHandoff.clear();
            m_objectHandoff.reserve(objects.size());
            for (const auto& obj : objects) {
                if (obj.instance < m_instanceCount &&
                    std::binary_search(m_objectPlacements.begin(), m_objectPlacements.end(), obj)) {
                    m_objectHandoff.push_back(obj);
                }
            }
        }
        m_scratchXorInstances.clear();
        m_scratchXorInstances.reserve(m_objectHandoff.size() + whitelistForms.size());
        for (const auto& obj : m_objectHandoff) {
            m_scratchXorInstances.push_back(obj.instance);
        }
        m_scratchWhitelistAll.clear();
        m_scratchWhitelistVisible.clear();
        if (!whitelistForms.empty()) {
            constexpr std::uint32_t kGridBits = kCellMaskWords * 32u;
            m_scratchWhitelistAll.reserve(whitelistForms.size());
            for (const std::uint32_t formId : whitelistForms) {
                if (!formId) continue;
                auto it = std::lower_bound(m_formInstances.begin(), m_formInstances.end(),
                                           FormInstance{formId, 0, 0, 0});
                for (; it != m_formInstances.end() && it->form == formId; ++it) {
                    if (it->instance >= m_instanceCount) continue;
                    m_scratchWhitelistAll.push_back(it->instance);
                    // Enforce final visibility (cellVis ^ xorBit) == 1 for every whitelisted instance:
                    // excluded cells need XOR=1; already-visible cells need XOR=0 (overriding any ObjectHandoff hide).
                    const bool cellExcluded = it->cell < kGridBits &&
                        ((m_cellBits[it->cell >> 5u] & (1u << (it->cell & 31u))) == 0u);
                    if (cellExcluded) {
                        m_scratchXorInstances.push_back(it->instance);
                    } else {
                        m_scratchWhitelistVisible.push_back(it->instance);
                    }
                }
            }
            std::sort(m_scratchWhitelistAll.begin(), m_scratchWhitelistAll.end());
            m_scratchWhitelistAll.erase(std::unique(m_scratchWhitelistAll.begin(), m_scratchWhitelistAll.end()),
                                        m_scratchWhitelistAll.end());
            if (!m_scratchWhitelistVisible.empty()) {
                std::sort(m_scratchWhitelistVisible.begin(), m_scratchWhitelistVisible.end());
                m_scratchWhitelistVisible.erase(
                    std::unique(m_scratchWhitelistVisible.begin(), m_scratchWhitelistVisible.end()),
                    m_scratchWhitelistVisible.end());
                std::erase_if(m_scratchXorInstances, [&](std::uint32_t idx) {
                    return std::binary_search(m_scratchWhitelistVisible.begin(), m_scratchWhitelistVisible.end(), idx);
                });
            }
        }
        std::sort(m_scratchXorInstances.begin(), m_scratchXorInstances.end());
        m_scratchXorInstances.erase(
            std::unique(m_scratchXorInstances.begin(), m_scratchXorInstances.end()),
            m_scratchXorInstances.end());

        const std::size_t xorBase = m_instanceMaskOffset + m_instanceMaskWords;
        if (m_scratchXorInstances != m_activeXorInstances) {
            for (const std::uint32_t idx : m_activeXorInstances) {
                m_cellBits[xorBase + (idx >> 5u)] &= ~(1u << (idx & 31u));
            }
            for (const std::uint32_t idx : m_scratchXorInstances) {
                m_cellBits[xorBase + (idx >> 5u)] |= (1u << (idx & 31u));
            }
            m_activeXorInstances.swap(m_scratchXorInstances);
            m_cellMaskDirty = true;
        }

        // Plane 2: dissolve crossfade mask (never dither-dissolve an instance whose native draw is suppressed).
        const std::size_t dissolveBase = m_instanceMaskOffset + 2u * m_instanceMaskWords;
        m_scratchDissolve.clear();
        if (!dissolve.empty()) {
            m_scratchDissolve.reserve(dissolve.size());
            for (const auto& obj : dissolve) {
                if (!m_scratchWhitelistAll.empty() &&
                    std::binary_search(m_scratchWhitelistAll.begin(), m_scratchWhitelistAll.end(), obj.instance)) {
                    continue;
                }
                if (std::binary_search(m_objectPlacements.begin(), m_objectPlacements.end(), obj)) {
                    m_scratchDissolve.push_back(obj);
                }
            }
        }
        if (m_scratchDissolve != m_objectDissolve) {
            for (const auto& obj : m_objectDissolve)
                m_cellBits[dissolveBase + (obj.instance >> 5u)] &= ~(1u << (obj.instance & 31u));
            m_objectDissolve.swap(m_scratchDissolve);
            for (const auto& obj : m_objectDissolve)
                m_cellBits[dissolveBase + (obj.instance >> 5u)] |= 1u << (obj.instance & 31u);
            m_cellMaskDirty = true;
        }
    }

    void D3D11NaniteRenderer::SetHiddenInstances(std::span<const std::uint32_t> instanceIndices)
    {
        if (!m_sceneCommitted || m_instanceMaskWords == 0)
            return;
        m_scratchHiddenInstances.clear();
        m_scratchHiddenInstances.reserve(instanceIndices.size());
        for (const std::uint32_t idx : instanceIndices) {
            if (idx < m_instanceCount)
                m_scratchHiddenInstances.push_back(idx);
        }
        std::sort(m_scratchHiddenInstances.begin(), m_scratchHiddenInstances.end());
        m_scratchHiddenInstances.erase(
            std::unique(m_scratchHiddenInstances.begin(), m_scratchHiddenInstances.end()),
            m_scratchHiddenInstances.end());
        if (m_scratchHiddenInstances == m_hiddenInstances)
            return;
        for (const std::uint32_t oldIdx : m_hiddenInstances) {
            m_cellBits[m_instanceMaskOffset + (oldIdx >> 5)] |= (1u << (oldIdx & 31u));
        }
        for (const std::uint32_t newIdx : m_scratchHiddenInstances) {
            m_cellBits[m_instanceMaskOffset + (newIdx >> 5)] &= ~(1u << (newIdx & 31u));
        }
        m_hiddenInstances.swap(m_scratchHiddenInstances);
        m_cellMaskDirty = true;
    }

    void D3D11NaniteRenderer::SetHiddenFormIds(std::span<const std::uint32_t> formIds)
    {
        m_hiddenFormIdSet.assign(formIds.begin(), formIds.end());
        std::sort(m_hiddenFormIdSet.begin(), m_hiddenFormIdSet.end());
        m_hiddenFormIdSet.erase(std::unique(m_hiddenFormIdSet.begin(), m_hiddenFormIdSet.end()), m_hiddenFormIdSet.end());
        if (!m_sceneCommitted || m_instanceMaskWords == 0 || m_formInstances.empty()) {
            if (!m_hiddenInstances.empty())
                SetHiddenInstances({});
            return;
        }
        m_scratchHiddenFormInstances.clear();
        m_scratchHiddenFormInstances.reserve(formIds.size());
        for (const std::uint32_t fid : formIds) {
            if (!fid) continue;
            auto it = std::lower_bound(m_formInstances.begin(), m_formInstances.end(), FormInstance{fid, 0, 0, 0});
            while (it != m_formInstances.end() && it->form == fid) {
                m_scratchHiddenFormInstances.push_back(it->instance);
                ++it;
            }
        }
        SetHiddenInstances(m_scratchHiddenFormInstances);
    }

    bool D3D11NaniteRenderer::SetTerrain(world::TerrainHeightfield field, bool synchronous,
                                        world::TerrainHeightfield casters) noexcept
    {
        m_terrainBinding = {};
        m_terrain.reset();
        if (field.samples.empty()) return true;
        try {
            m_terrain = std::make_unique<TerrainLighting>(std::move(field), synchronous, std::move(casters));
            return true;
        } catch (...) {
            return false;
        }
    }

    bool D3D11NaniteRenderer::SetCellWater(std::span<const float> heights) noexcept
    {
        m_cellWater.Reset();
        if (heights.empty()) return true;
        if (!m_device || heights.size() != std::size_t(kCellGridSide) * kCellGridSide) return false;
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = desc.Height = kCellGridSide;
        desc.Format = DXGI_FORMAT_R32_FLOAT;
        desc.MipLevels = desc.ArraySize = desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        const D3D11_SUBRESOURCE_DATA data{heights.data(), kCellGridSide * sizeof(float), 0};
        ComPtr<ID3D11Texture2D> texture;
        return SUCCEEDED(m_device->CreateTexture2D(&desc, &data, &texture)) &&
               SUCCEEDED(m_device->CreateShaderResourceView(texture.Get(), nullptr, &m_cellWater));
    }

    namespace {
        UINT QuerySrvMinDim(ID3D11ShaderResourceView* srv) noexcept
        {
            if (!srv) return 0u;
            ComPtr<ID3D11Resource> res;
            srv->GetResource(res.ReleaseAndGetAddressOf());
            ComPtr<ID3D11Texture2D> tex;
            if (!res || FAILED(res.As(&tex)) || !tex) return 0u;
            D3D11_TEXTURE2D_DESC td{};
            tex->GetDesc(&td);
            return std::min(td.Width, td.Height);
        }

        // The stream cache shares one resolution floor across both banks.
        UINT AtlasFallbackDim(ID3D11ShaderResourceView* primary, ID3D11ShaderResourceView* overflow) noexcept
        {
            const UINT first = QuerySrvMinDim(primary);
            const UINT second = QuerySrvMinDim(overflow);
            if (!first) return second ? second : 128u;
            return second ? std::min(first, second) : first;
        }
    }

    void D3D11NaniteRenderer::SetNormalAtlas(ID3D11ShaderResourceView* primary, ID3D11ShaderResourceView* overflow)
    {
        m_normalAtlasSrv = primary;
        m_normalOverflowSrv = overflow;
        m_normalAtlasDim = AtlasFallbackDim(primary, overflow);
        if (m_materialStream) m_materialStream->SetFallbackDims(m_diffuseAtlasDim, m_normalAtlasDim);
    }

    void D3D11NaniteRenderer::SetDiffuseAtlas(ID3D11ShaderResourceView* atlasSrv, ID3D11ShaderResourceView* overflowSrv)
    {
        if (m_diffuseAtlasSrv.Get() != atlasSrv || m_overflowAtlasSrv.Get() != overflowSrv)
            m_distantSun.valid = false;
        m_diffuseAtlasSrv = atlasSrv;
        m_overflowAtlasSrv = overflowSrv;
        m_diffuseAtlasDim = AtlasFallbackDim(atlasSrv, overflowSrv);
        if (m_materialStream) m_materialStream->SetFallbackDims(m_diffuseAtlasDim, m_normalAtlasDim);
    }

    void D3D11NaniteRenderer::SetGlowAtlas(ID3D11ShaderResourceView* glowSrv)
    {
        m_ownedGlowTex.Reset();
        m_glowAtlasSrv = glowSrv;
    }

    bool D3D11NaniteRenderer::UploadGlowAtlas(std::span<const std::vector<std::uint8_t>> ddsBlobs, std::string* outError)
    {
        SetGlowAtlas(nullptr);
        if (!m_device || !m_context || !m_vsFullscreen || ddsBlobs.empty()) {
            return true;
        }
        const UINT slices = static_cast<UINT>(std::min<std::size_t>(ddsBlobs.size(), 255u));
        // Keep RGBA8 + GenerateMips (no compute BC1 encode or cross-format R32G32_UINT->BC1 copies,
        // which triggered DXGI_ERROR_DEVICE_HUNG / nvlddmkm Event 153 on some D3D11 driver/hook stacks).
        // Use 512x512 up to 16 maps (<= 22.7 MiB) and 256x256 above 16 maps (~17.3 MiB for 51 maps).
        const bool fullRes = slices <= 16u;
        const UINT glowSize = fullRes ? 512u : 256u;
        const UINT glowMips = fullRes ? 10u : 9u;
        auto& psBlit = m_psGlowBlit[fullRes ? 1 : 0];
        if (!psBlit) {
            const D3D_SHADER_MACRO macros[] = { { "SIZE", fullRes ? "512.0f" : "256.0f" }, {} };
            static constexpr char kBlitPs[] =
                "Texture2D<float4> Src : register(t0);\n"
                "SamplerState Smp : register(s0);\n"
                "float4 main(float4 p : SV_Position) : SV_Target {\n"
                "    return Src.Sample(Smp, p.xy * (1.0f / SIZE));\n"
                "}\n";
            ComPtr<ID3DBlob> code, errs;
            const HRESULT hr = D3DCompile(kBlitPs, sizeof(kBlitPs) - 1, "GlowBlitPS", macros, nullptr,
                "main", "ps_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errs);
            if (FAILED(hr) || FAILED(m_device->CreatePixelShader(code->GetBufferPointer(), code->GetBufferSize(),
                                                                 nullptr, psBlit.ReleaseAndGetAddressOf()))) {
                SetError(outError, "Failed to compile glow atlas blit shader.");
                return false;
            }
        }
        D3D11_TEXTURE2D_DESC td{};
        td.Width = glowSize;
        td.Height = glowSize;
        td.MipLevels = glowMips;
        td.ArraySize = 1u + slices;
        td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        td.SampleDesc.Count = 1;
        td.Usage = D3D11_USAGE_DEFAULT;
        td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
        ComPtr<ID3D11Texture2D> arrayTex;
        if (const HRESULT hr = m_device->CreateTexture2D(&td, nullptr, &arrayTex); FAILED(hr)) {
            SetError(outError, "Failed to create glow atlas Texture2DArray: " + HrToString(hr));
            return false;
        }
        ComPtr<ID3D11ShaderResourceView> arraySrv;
        const CD3D11_SHADER_RESOURCE_VIEW_DESC srvd(D3D11_SRV_DIMENSION_TEXTURE2DARRAY, td.Format, 0, glowMips, 0, td.ArraySize);
        if (const HRESULT hr = m_device->CreateShaderResourceView(arrayTex.Get(), &srvd, &arraySrv); FAILED(hr)) {
            SetError(outError, "Failed to create glow atlas SRV: " + HrToString(hr));
            return false;
        }

        const float black[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const D3D11_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(glowSize), static_cast<float>(glowSize), 0.0f, 1.0f };
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->RSSetViewports(1, &vp);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        m_context->PSSetShader(psBlit.Get(), nullptr, 0);
        ID3D11SamplerState* smp = m_samplerLinearWrap.Get();
        m_context->PSSetSamplers(0, 1, &smp);
        ID3D11ShaderResourceView* const noSrv = nullptr;

        for (UINT s = 0; s < td.ArraySize; ++s) {
            D3D11_RENDER_TARGET_VIEW_DESC rtvd{};
            rtvd.Format = td.Format;
            rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
            rtvd.Texture2DArray.MipSlice = 0;
            rtvd.Texture2DArray.FirstArraySlice = s;
            rtvd.Texture2DArray.ArraySize = 1;
            ComPtr<ID3D11RenderTargetView> rtv;
            if (const HRESULT rtvHr = m_device->CreateRenderTargetView(arrayTex.Get(), &rtvd, &rtv); FAILED(rtvHr)) {
                m_context->OMSetRenderTargets(0, nullptr, nullptr);
                m_context->PSSetShaderResources(0, 1, &noSrv);
                m_context->VSSetShader(nullptr, nullptr, 0);
                m_context->PSSetShader(nullptr, nullptr, 0);
                SetError(outError, "Failed to create glow atlas RTV for slice " + std::to_string(s) + ": " + HrToString(rtvHr));
                return false;
            }
            // Slice 0 and maps that cannot be read stay black.
            m_context->ClearRenderTargetView(rtv.Get(), black);
            if (s == 0u || ddsBlobs[s - 1u].empty()) {
                continue;
            }
            ComPtr<ID3D11ShaderResourceView> srcSrv;
            const auto& blob = ddsBlobs[s - 1u];
            const HRESULT ddsHr = DirectX::CreateDDSTextureFromMemoryEx(
                m_device.Get(), blob.data(), blob.size(), 0,
                D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0,
                DirectX::DDS_LOADER_IGNORE_SRGB, nullptr, &srcSrv);
            if (FAILED(ddsHr) || !srcSrv) {
                srcSrv.Reset();
                const HRESULT removed = m_device->GetDeviceRemovedReason();
                if (FAILED(removed)) {
                    m_context->OMSetRenderTargets(0, nullptr, nullptr);
                    m_context->PSSetShaderResources(0, 1, &noSrv);
                    m_context->VSSetShader(nullptr, nullptr, 0);
                    m_context->PSSetShader(nullptr, nullptr, 0);
                    SetError(outError, "D3D11 device removed during glow atlas slice " + std::to_string(s) + ": " + HrToString(removed));
                    return false;
                }
                continue;
            }
            ID3D11RenderTargetView* rtvs[1] = { rtv.Get() };
            m_context->OMSetRenderTargets(1, rtvs, nullptr);
            ID3D11ShaderResourceView* srvs[1] = { srcSrv.Get() };
            m_context->PSSetShaderResources(0, 1, srvs);
            m_context->Draw(3, 0);
            m_context->OMSetRenderTargets(0, nullptr, nullptr);
            m_context->PSSetShaderResources(0, 1, &noSrv);
        }
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->PSSetShaderResources(0, 1, &noSrv);
        m_context->VSSetShader(nullptr, nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
        m_context->GenerateMips(arraySrv.Get());

        const HRESULT removed = m_device->GetDeviceRemovedReason();
        if (FAILED(removed)) {
            SetError(outError, "D3D11 device removed during glow atlas upload: " + HrToString(removed));
            return false;
        }

        m_ownedGlowTex = std::move(arrayTex);
        m_glowAtlasSrv = std::move(arraySrv);
        return true;
    }

    void D3D11NaniteRenderer::ClearFxCatalog()
    {
        m_fx = FxState{};
    }

    bool D3D11NaniteRenderer::UploadFxCatalog(const world::FxCatalog* catalog, const world::ParentCatalog* parents,
                                              std::string* outError, const world::EmittanceCatalog* emittance)
    {
        ClearFxCatalog();
        if (!catalog || catalog->instances.empty() || catalog->vertices.empty() ||
            catalog->indices.empty() || catalog->materials.empty() || catalog->submeshes.empty() ||
            catalog->assets.empty()) {
            return true;
        }
        if (!m_device || !m_context) {
            SetError(outError, "Renderer device/context not initialized for FX upload.");
            return false;
        }

        FxState fx;
        if (!CreateStructuredBuffer(fx.vertices, sizeof(world::FxVertex),
                                    static_cast<std::uint32_t>(catalog->vertices.size()),
                                    catalog->vertices.data(), false, outError) ||
            !CreateStructuredBuffer(fx.materials, sizeof(world::FxMaterial),
                                    static_cast<std::uint32_t>(catalog->materials.size()),
                                    catalog->materials.data(), false, outError)) {
            return false;
        }

        {
            D3D11_BUFFER_DESC ibd{};
            ibd.ByteWidth = static_cast<UINT>(catalog->indices.size() * sizeof(std::uint32_t));
            ibd.Usage = D3D11_USAGE_IMMUTABLE;
            ibd.BindFlags = D3D11_BIND_INDEX_BUFFER;
            D3D11_SUBRESOURCE_DATA init{ catalog->indices.data(), 0u, 0u };
            const HRESULT hr = m_device->CreateBuffer(&ibd, &init, fx.indexBuffer.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, "Failed to create FX index buffer: " + HrToString(hr));
                return false;
            }
        }

        {
            const UINT side = std::clamp<UINT>(catalog->textureSize, 1u, 512u);
            const UINT arraySize = static_cast<UINT>(catalog->textures.size() + 1u);
            D3D11_TEXTURE2D_DESC td{};
            td.Width = side;
            td.Height = side;
            td.MipLevels = 0; // full mip chain generated via GenerateMips
            td.ArraySize = arraySize;
            td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
            td.MiscFlags = D3D11_RESOURCE_MISC_GENERATE_MIPS;
            HRESULT hr = m_device->CreateTexture2D(&td, nullptr, fx.atlasTex.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, "Failed to create FX texture array: " + HrToString(hr));
                return false;
            }
            fx.atlasTex->GetDesc(&td);
            D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
            srvd.Format = td.Format;
            srvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            srvd.Texture2DArray.MostDetailedMip = 0;
            srvd.Texture2DArray.MipLevels = td.MipLevels;
            srvd.Texture2DArray.FirstArraySlice = 0;
            srvd.Texture2DArray.ArraySize = arraySize;
            hr = m_device->CreateShaderResourceView(fx.atlasTex.Get(), &srvd, fx.atlasSrv.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, "Failed to create FX texture array SRV: " + HrToString(hr));
                return false;
            }
            const UINT rowPitch = side * 4u;
            const UINT slicePitch = rowPitch * side;
            std::vector<std::uint8_t> whiteSlice(slicePitch, 0xFFu);
            m_context->UpdateSubresource(fx.atlasTex.Get(), D3D11CalcSubresource(0, 0, td.MipLevels),
                                         nullptr, whiteSlice.data(), rowPitch, slicePitch);
            for (UINT s = 0; s < catalog->textures.size(); ++s) {
                const auto& rgba = catalog->textures[s].rgba;
                if (rgba.size() == slicePitch) {
                    m_context->UpdateSubresource(fx.atlasTex.Get(), D3D11CalcSubresource(0, s + 1u, td.MipLevels),
                                                 nullptr, rgba.data(), rowPitch, slicePitch);
                }
            }
            m_context->GenerateMips(fx.atlasSrv.Get());
        }

        fx.assets.reserve(catalog->assets.size());
        for (const auto& a : catalog->assets) {
            fx.assets.push_back({ a.firstSubmesh, a.submeshCount, a.kind });
        }
        fx.submeshes.reserve(catalog->submeshes.size());
        for (const auto& sm : catalog->submeshes) {
            const auto& mat = catalog->materials[sm.materialIndex];
            FxCpuSubmesh csm{};
            csm.materialIndex = sm.materialIndex;
            csm.vertexOffset = sm.vertexOffset;
            csm.indexOffset = sm.indexOffset;
            csm.indexCount = sm.indexCount;
            std::memcpy(csm.pivot, sm.pivot, sizeof(csm.pivot));
            csm.additive = (mat.flags & world::kFxFlagAdditive) != 0u;
            csm.doubleSided = (mat.flags & world::kFxFlagDoubleSided) != 0u;
            // A fire can have thousands of triangles inside a few distant pixels.
            // Use actual indexed positions. Billboard vertices rotate in VSMain.
            if (sm.indexCount >= 3u * 512u && !(mat.flags & world::kFxFlagBillboardZ) &&
                std::size_t(sm.indexOffset) + sm.indexCount <= catalog->indices.size()) {
                csm.testDepth = true;
                XMVECTOR lo = XMVectorReplicate(FLT_MAX), hi = XMVectorReplicate(-FLT_MAX);
                for (UINT j = 0; j < sm.indexCount; ++j) {
                    const auto v = std::size_t(sm.vertexOffset) + catalog->indices[sm.indexOffset + j];
                    if (v >= catalog->vertices.size()) { csm.testDepth = false; break; }
                    const auto& pos = catalog->vertices[v].pos;
                    const auto p = XMVectorSet(pos[0], pos[1], pos[2], 0);
                    lo = XMVectorMin(lo, p);
                    hi = XMVectorMax(hi, p);
                }
                XMStoreFloat3(&csm.lo, lo);
                XMStoreFloat3(&csm.hi, hi);
            }
            fx.submeshes.push_back(csm);
        }

        fx.instances.reserve(catalog->instances.size());
        for (const auto& fi : catalog->instances) {
            if (fi.fxAssetIndex >= catalog->assets.size()) continue;
            const auto& asset = catalog->assets[fi.fxAssetIndex];
            const XMMATRIX wm = XMMatrixScaling(fi.scale, fi.scale, fi.scale) *
                                XMMatrixRotationZ(-fi.rot[2]) * XMMatrixRotationY(-fi.rot[1]) * XMMatrixRotationX(-fi.rot[0]) *
                                XMMatrixTranslation(fi.pos[0], fi.pos[1], fi.pos[2]);
            XMFLOAT4X4 m{};
            XMStoreFloat4x4(&m, wm);

            FxCpuInstance ci{};
            ci.world0[0] = m._11; ci.world0[1] = m._21; ci.world0[2] = m._31; ci.world0[3] = m._41;
            ci.world1[0] = m._12; ci.world1[1] = m._22; ci.world1[2] = m._32; ci.world1[3] = m._42;
            ci.world2[0] = m._13; ci.world2[1] = m._23; ci.world2[2] = m._33; ci.world2[3] = m._43;
            const XMVECTOR cLocal = XMVectorSet(asset.boundsCenter[0], asset.boundsCenter[1], asset.boundsCenter[2], 1.0f);
            XMFLOAT3 cWorld{};
            XMStoreFloat3(&cWorld, XMVector3TransformCoord(cLocal, wm));
            ci.sphereCenter[0] = cWorld.x;
            ci.sphereCenter[1] = cWorld.y;
            ci.sphereCenter[2] = cWorld.z;
            ci.sphereRadius = std::max(1.0f, asset.boundsRadius * fi.scale);
            ci.assetIndex = fi.fxAssetIndex;
            ci.cellIndex = CellGridIndex(fi.cellX, fi.cellY);
            ci.formId = fi.formId;
            if (parents && fi.enableParentFormId) {
                if (const auto cond = ParentCondition(*parents, fi.enableParentFormId, fi.enableParentFlags))
                    ci.condition = *cond;
            }
            const auto kind = static_cast<world::DistantFxKind>(asset.kind);
            if (kind == world::DistantFxKind::Window) {
                ci.windowSource = emittance ? emittance->IndexFor(fi.formId) : 0;
                if (!ci.windowSource) {
                    // The retained Dragonsreach HD proxy has authored panes but
                    // no XEMI link. Keep unlinked copies elsewhere dark.
                    if (catalog->worldspaceFormId != 0x3cu || fi.formId != 0x5d2beu) continue;
                    ci.windowSource = -1;
                }
            }
            if (kind == world::DistantFxKind::Waterfall) ci.maxDistance = 260000.0f;
            else if (kind == world::DistantFxKind::Rapids) ci.maxDistance = 150000.0f;
            else ci.maxDistance = 110000.0f;
            ci.maxDistHalf = DirectX::PackedVector::XMConvertFloatToHalf(ci.maxDistance * (1.0f / 16.0f));
            fx.instances.push_back(ci);
        }

        fx.ready = !fx.instances.empty();
        m_fx = std::move(fx);
        return true;
    }

    void D3D11NaniteRenderer::CullFxBatches(const ExternalRenderParams& view)
    {
        const auto& vp = view.viewport;
        if (vp.TopLeftX < 0.f || vp.TopLeftY < 0.f || vp.TopLeftX + vp.Width > float(view.rtWidth) || vp.TopLeftY + vp.Height > float(view.rtHeight) ||
            vp.TopLeftX != std::floor(vp.TopLeftX) || vp.TopLeftY != std::floor(vp.TopLeftY) ||
            vp.Width != std::floor(vp.Width) || vp.Height != std::floor(vp.Height) ||
            m_fx.stagedInstances.size() > std::max(m_config.chunkCapacity, m_config.survivorCapacity))
            return;
        double a{}, b{};
        ComPtr<ID3D11Resource> depth;
        ComPtr<ID3D11Texture2D> mainTex;
        if (!SceneDepthViews(view, depth, false) || !PerspectiveDepth(view.viewProj, a, b) ||
            FAILED(depth.As(&mainTex))) return;
        D3D11_TEXTURE2D_DESC mainDesc{};
        mainTex->GetDesc(&mainDesc);
        if (mainDesc.Width != view.rtWidth || mainDesc.Height != view.rtHeight) return;

        // A pixel hidden in the main DSV may be visible in the copy. Require a
        // matching, sampleable depth plane for each target or keep direct draws.
        ComPtr<ID3D11ShaderResourceView> copy = view.skyrimDepthSRV;
        if (view.mainCopyRTV && view.mainCopyDSV && view.mainCopyDSV != view.skyrimDSV) {
            D3D11_DEPTH_STENCIL_VIEW_DESC dsv{};
            view.mainCopyDSV->GetDesc(&dsv);
            if (dsv.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D || dsv.Texture2D.MipSlice) return;
            ComPtr<ID3D11Resource> resource;
            ComPtr<ID3D11Texture2D> tex;
            view.mainCopyDSV->GetResource(&resource);
            if (FAILED(resource.As(&tex))) return;
            D3D11_TEXTURE2D_DESC td{};
            tex->GetDesc(&td);
            if (!(td.BindFlags & D3D11_BIND_SHADER_RESOURCE) || td.ArraySize != 1 || td.SampleDesc.Count != 1 ||
                td.Width != view.rtWidth || td.Height != view.rtHeight) return;
            D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srv.Texture2D.MipLevels = 1;
            if (td.Format == DXGI_FORMAT_R32_TYPELESS) srv.Format = DXGI_FORMAT_R32_FLOAT;
            else if (td.Format == DXGI_FORMAT_R24G8_TYPELESS) srv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
            else if (td.Format == DXGI_FORMAT_R32G8X24_TYPELESS) srv.Format = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
            else return;
            if (FAILED(m_device->CreateShaderResourceView(tex.Get(), &srv, copy.ReleaseAndGetAddressOf()))) return;
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        if (FAILED(m_context->Map(m_fxCullCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) return;
        auto& cb = *static_cast<FxCullConstants*>(map.pData);
        cb.viewProj = view.viewProj;
        cb.origin = view.posAdjust;
        cb.size = {vp.Width, vp.Height};
        cb.corner = {vp.TopLeftX, vp.TopLeftY};
        cb.reversed = b > 0;
        UINT count = 0;
        for (auto& batch : m_fx.batches) {
            const auto& sm = m_fx.submeshes[batch.submeshIndex];
            if (!sm.testDepth || batch.instanceCount > 128u) continue;
            batch.indirectOffset = count * 20u;
            cb.batches[count++] = {sm.lo, batch.instanceBase, sm.hi, batch.instanceCount, sm.indexCount, sm.indexOffset, {}};
            if (count == std::size(cb.batches)) break;
        }
        m_context->Unmap(m_fxCullCb.Get(), 0);
        if (!count) return;
        ID3D11ShaderResourceView* inputs[]{view.skyrimDepthSRV, copy.Get(), m_fx.instanceSrv.Get()};
        ID3D11UnorderedAccessView* outputs[]{m_clusterScratch.uav.Get(), m_indirectArgs.uav.Get()};
        m_context->CSSetShaderResources(0, 3, inputs);
        m_context->CSSetUnorderedAccessViews(0, 2, outputs, nullptr);
        m_context->CSSetConstantBuffers(2, 1, m_fxCullCb.GetAddressOf());
        m_context->CSSetShader(m_csFxCull.Get(), nullptr, 0);
        m_context->Dispatch(count, 1, 1);
        ++m_dispatchesLastFrame;
        UnbindCompute();
    }

    void D3D11NaniteRenderer::DrawFxPass(ID3D11RenderTargetView* rtv, ID3D11DepthStencilView* dsv,
                                         const D3D11_VIEWPORT& vp, const XMFLOAT4X4& viewProj,
                                         const XMFLOAT3& origin, bool cameraRelative, bool reverseZ, bool frontCCW,
                                         const ExternalRenderParams* main)
    {
        m_fx.drawnInstancesLastFrame = 0;
        if (!m_fx.ready || !rtv || !m_vsFx || !m_psFx || !m_fxCb || !m_context)
            return;

        m_fx.visiblePairs.clear();
        m_fx.stagedInstances.clear();
        m_fx.batches.clear();

        const float camX = m_frame.cameraPos.x;
        const float camY = m_frame.cameraPos.y;
        const float camZ = m_frame.cameraPos.z;
        const auto& planes = m_frame.frustumPlanes;

        std::uint32_t visibleInstCount = 0;
        for (std::uint32_t ii = 0; ii < static_cast<std::uint32_t>(m_fx.instances.size()); ++ii) {
            auto& inst = m_fx.instances[ii];
            // A window cut from the same mesh must follow the opaque draw,
            // even when it covers a loaded cell or a live large reference.
            // Resolve against the current scene (FX can outlive a scene swap).
            if (inst.windowSource) {
                inst.windowOwner = UINT32_MAX;
                if (m_frame.geometryOptions & 64u) {
                    const auto it = std::lower_bound(m_formInstances.begin(), m_formInstances.end(),
                                                     FormInstance{inst.formId, 0, 0, 0});
                    if (it != m_formInstances.end() && it->form == inst.formId && it->cell == inst.cellIndex &&
                        (it + 1 == m_formInstances.end() || (it + 1)->form != inst.formId))
                        inst.windowOwner = it->instance;
                }
            }
            // Active cell exclusion (1 = distant visible, 0 = native loaded cell).
            if (inst.windowOwner == UINT32_MAX && inst.cellIndex != kInvalidCell) {
                const std::size_t word = inst.cellIndex >> 5u;
                if (word < m_cellWords && word < m_cellBits.size() &&
                    ((m_cellBits[word] >> (inst.cellIndex & 31u)) & 1u) == 0u) {
                    continue;
                }
            }
            // Enable-parent visibility bit (1-based).
            if (inst.condition > 0u && m_conditionWords > 0u) {
                const std::uint32_t bit = inst.condition - 1u;
                const std::size_t word = m_cellWords + (bit >> 5u);
                if (word < m_cellBits.size() && ((m_cellBits[word] >> (bit & 31u)) & 1u) == 0u) {
                    continue;
                }
            }
            // Live native-3D LargeRef / IsFullLOD exclusion.
            if (inst.windowOwner == UINT32_MAX && inst.formId != 0u && !m_hiddenFormIdSet.empty() &&
                std::binary_search(m_hiddenFormIdSet.begin(), m_hiddenFormIdSet.end(), inst.formId)) {
                continue;
            }
            const float dx = inst.sphereCenter[0] - camX;
            const float dy = inst.sphereCenter[1] - camY;
            const float dz = inst.sphereCenter[2] - camZ;
            const float maxR = inst.maxDistance + inst.sphereRadius;
            if (dx * dx + dy * dy + dz * dz > maxR * maxR) {
                continue;
            }
            bool inside = true;
            for (int p = 0; p < 6; ++p) {
                const float dist = planes[p].x * inst.sphereCenter[0] +
                                   planes[p].y * inst.sphereCenter[1] +
                                   planes[p].z * inst.sphereCenter[2] + planes[p].w;
                if (dist < -inst.sphereRadius) {
                    inside = false;
                    break;
                }
            }
            if (!inside) continue;

            ++visibleInstCount;
            const auto& asset = m_fx.assets[inst.assetIndex];
            for (std::uint32_t s = 0; s < asset.submeshCount; ++s) {
                m_fx.visiblePairs.emplace_back(asset.firstSubmesh + s, ii);
            }
        }
        m_fx.drawnInstancesLastFrame = visibleInstCount;
        if (m_fx.visiblePairs.empty()) return;

        // Sort: AlphaBlend before Additive, then by doubleSided and submeshIndex for clean instancing.
        std::sort(m_fx.visiblePairs.begin(), m_fx.visiblePairs.end(), [&](const auto& a, const auto& b) {
            const auto& sa = m_fx.submeshes[a.first];
            const auto& sb = m_fx.submeshes[b.first];
            if (sa.additive != sb.additive) return !sa.additive && sb.additive;
            if (sa.doubleSided != sb.doubleSided) return !sa.doubleSided && sb.doubleSided;
            return a.first < b.first;
        });

        m_fx.stagedInstances.reserve(m_fx.visiblePairs.size());
        std::size_t idx = 0;
        while (idx < m_fx.visiblePairs.size()) {
            const std::uint32_t subIdx = m_fx.visiblePairs[idx].first;
            const auto& sm = m_fx.submeshes[subIdx];
            const std::uint32_t base = static_cast<std::uint32_t>(m_fx.stagedInstances.size());
            while (idx < m_fx.visiblePairs.size() && m_fx.visiblePairs[idx].first == subIdx) {
                const auto& inst = m_fx.instances[m_fx.visiblePairs[idx].second];
                FxDrawInstanceGpu gpu{};
                std::memcpy(gpu.world0, inst.world0, sizeof(gpu.world0));
                std::memcpy(gpu.world1, inst.world1, sizeof(gpu.world1));
                std::memcpy(gpu.world2, inst.world2, sizeof(gpu.world2));
                // Windows cannot be billboards. Share the unused pivot with VSMain.
                if (inst.windowSource) {
                    gpu.pivot[0] = float(inst.windowSource);
                    gpu.pivot[1] = std::bit_cast<float>(inst.windowOwner);
                } else std::memcpy(gpu.pivot, sm.pivot, sizeof(gpu.pivot));
                gpu.materialAndFade = (sm.materialIndex & 0xFFFFu) | (static_cast<std::uint32_t>(inst.maxDistHalf) << 16u);
                m_fx.stagedInstances.push_back(gpu);
                ++idx;
            }
            m_fx.batches.push_back({ subIdx, base,
                                     static_cast<std::uint32_t>(m_fx.stagedInstances.size()) - base,
                                     sm.additive, sm.doubleSided });
        }

        const std::uint32_t needed = static_cast<std::uint32_t>(m_fx.stagedInstances.size());
        if (needed > m_fx.instanceCapacity) {
            const std::uint32_t cap = std::max(needed + needed / 2u, 256u);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = cap * sizeof(FxDrawInstanceGpu);
            bd.Usage = D3D11_USAGE_DYNAMIC;
            bd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            bd.StructureByteStride = sizeof(FxDrawInstanceGpu);
            ComPtr<ID3D11Buffer> buf;
            ComPtr<ID3D11ShaderResourceView> srv;
            if (FAILED(m_device->CreateBuffer(&bd, nullptr, &buf))) return;
            D3D11_SHADER_RESOURCE_VIEW_DESC srvd{};
            srvd.Format = DXGI_FORMAT_UNKNOWN;
            srvd.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
            srvd.Buffer.NumElements = cap;
            if (FAILED(m_device->CreateShaderResourceView(buf.Get(), &srvd, &srv))) return;
            m_fx.instanceBuffer = std::move(buf);
            m_fx.instanceSrv = std::move(srv);
            m_fx.instanceCapacity = cap;
        }
        {
            D3D11_MAPPED_SUBRESOURCE map{};
            if (FAILED(m_context->Map(m_fx.instanceBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &map)))
                return;
            std::memcpy(map.pData, m_fx.stagedInstances.data(), needed * sizeof(FxDrawInstanceGpu));
            m_context->Unmap(m_fx.instanceBuffer.Get(), 0);
        }

        if (main) CullFxBatches(*main);
        DrawFxBatches(rtv, dsv, vp, viewProj, origin, cameraRelative, reverseZ, frontCCW);
        if (main && main->mainCopyRTV)
            DrawFxBatches(main->mainCopyRTV, main->mainCopyDSV ? main->mainCopyDSV : dsv,
                          vp, viewProj, origin, cameraRelative, reverseZ, frontCCW);
    }

    void D3D11NaniteRenderer::DrawFxBatches(ID3D11RenderTargetView* rtv, ID3D11DepthStencilView* dsv,
                                            const D3D11_VIEWPORT& vp, const XMFLOAT4X4& viewProj,
                                            const XMFLOAT3& origin, bool cameraRelative, bool reverseZ, bool frontCCW)
    {
        ID3D11RenderTargetView* rtvs[1] = { rtv };
        m_context->OMSetRenderTargets(1, rtvs, dsv);
        m_context->OMSetDepthStencilState(
            dsv ? (reverseZ ? m_dsReadOnlyReverse.Get() : m_dsReadOnlyStandard.Get()) : m_dsDisabled.Get(), 0);
        m_context->RSSetViewports(1, &vp);
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->IASetIndexBuffer(m_fx.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
        m_context->VSSetShader(m_vsFx.Get(), nullptr, 0);
        m_context->PSSetShader(m_psFx.Get(), nullptr, 0);

        ID3D11Buffer* cbs[4] = { m_frameCb.Get(), nullptr, m_fxCb.Get(), m_emittanceCb.Get() };
        m_context->VSSetConstantBuffers(0, 4, cbs);
        m_context->PSSetConstantBuffers(0, 3, cbs);

        ID3D11ShaderResourceView* vsSrvs[] = { m_fx.vertices.srv.Get(), m_fx.materials.srv.Get(), m_fx.instanceSrv.Get(),
            m_clusterScratch.srv.Get(), m_instances.srv.Get(), m_instanceBounds.srv.Get(), m_cellMask.srv.Get() };
        m_context->VSSetShaderResources(0, ARRAYSIZE(vsSrvs), vsSrvs);

        ID3D11ShaderResourceView* psSrvs[4] = { nullptr, m_fx.materials.srv.Get(), nullptr, m_fx.atlasSrv.Get() };
        m_context->PSSetShaderResources(0, 4, psSrvs);
        ID3D11ShaderResourceView* terrainSrvs[2] = { m_terrainBinding.current, m_terrainBinding.previous };
        m_context->PSSetShaderResources(14, 2, terrainSrvs);

        ID3D11SamplerState* samplers[2] = { m_samplerLinearWrap.Get(), m_samplerLinearClamp.Get() };
        m_context->PSSetSamplers(0, 2, samplers);

        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        int lastBlend = -1;
        int lastDouble = -1;
        for (const auto& batch : m_fx.batches) {
            const int wantBlend = batch.additive ? 1 : 0;
            if (wantBlend != lastBlend) {
                m_context->OMSetBlendState(batch.additive ? m_bsFxAdditive.Get() : m_bsFxAlpha.Get(), blendFactor, 0xFFFFFFFFu);
                lastBlend = wantBlend;
            }
            const int wantDouble = batch.doubleSided ? 1 : 0;
            if (wantDouble != lastDouble) {
                m_context->RSSetState(batch.doubleSided
                    ? (frontCCW ? m_rsCullNoneCCW.Get() : m_rsCullNone.Get())
                    : (frontCCW ? m_rsCullBackCCW.Get() : m_rsCullBackCW.Get()));
                lastDouble = wantDouble;
            }
            const auto& sm = m_fx.submeshes[batch.submeshIndex];
            D3D11_MAPPED_SUBRESOURCE map{};
            if (FAILED(m_context->Map(m_fxCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &map))) continue;
            {
                auto* cb = static_cast<FxPassConstants*>(map.pData);
                cb->viewProj = viewProj;
                cb->origin[0] = origin.x;
                cb->origin[1] = origin.y;
                cb->origin[2] = origin.z;
                cb->timeSec = m_fxTime;
                cb->cameraRelative = cameraRelative ? 1u : 0u;
                cb->vertexOffset = sm.vertexOffset;
                cb->instanceBase = batch.instanceBase;
                cb->compacted = batch.indirectOffset != UINT_MAX;
                m_context->Unmap(m_fxCb.Get(), 0);
            }
            if (batch.indirectOffset != UINT_MAX)
                m_context->DrawIndexedInstancedIndirect(m_indirectArgs.buffer.Get(), batch.indirectOffset);
            else
                m_context->DrawIndexedInstanced(sm.indexCount, batch.instanceCount, sm.indexOffset, 0, 0);
        }

        ID3D11ShaderResourceView* nullSrvs[ARRAYSIZE(vsSrvs)] = {};
        m_context->VSSetShaderResources(0, ARRAYSIZE(nullSrvs), nullSrvs);
        m_context->PSSetShaderResources(0, 4, nullSrvs);
        m_context->PSSetShaderResources(14, 2, nullSrvs);
        m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->VSSetShader(nullptr, nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
    }

    void D3D11NaniteRenderer::UploadCellMaskIfDirty()
    {
        if (m_cellMaskDirty && m_cellMask.buffer) {
            // With every object casting, it does not matter who draws it: only a condition changes the map.
            if (std::exchange(m_conditionsDirty, false) || m_distantSun.casters != DistantSun::Casters::All)
                m_distantSun.valid = false;
            m_context->UpdateSubresource(m_cellMask.buffer.Get(), 0, nullptr, m_cellBits.data(), 0, 0);
            m_cellMaskDirty = false;
            m_reuseStale = true;
        }
    }

    void D3D11NaniteRenderer::UpdateAnimatedInstances(float timeSeconds)
    {
        const float t = std::isfinite(timeSeconds) ? timeSeconds : 0.0f;
        m_fxTime = t;
        if (m_animatedInstances.empty() || !m_context || !m_instances.buffer) {
            return;
        }
        if (!m_animDirty && t == m_lastAnimTime) {
            return;
        }
        constexpr float kTwoPi = 6.28318530717958647692f;
        for (const auto& a : m_animatedInstances) {
            const float axLen2 = a.spin.axis[0] * a.spin.axis[0] + a.spin.axis[1] * a.spin.axis[1] +
                                 a.spin.axis[2] * a.spin.axis[2];
            if (axLen2 < 1e-8f) {
                continue;
            }
            const float theta = std::fmod(a.spin.phase + t * a.spin.omega, kTwoPi);
            const XMVECTOR pivot = XMVectorSet(a.spin.pivot[0], a.spin.pivot[1], a.spin.pivot[2], 0.0f);
            const XMVECTOR axis = XMVector3Normalize(XMVectorSet(a.spin.axis[0], a.spin.axis[1], a.spin.axis[2], 0.0f));
            const XMMATRIX mSpin = XMMatrixTranslationFromVector(XMVectorNegate(pivot)) *
                                   XMMatrixRotationNormal(axis, theta) *
                                   XMMatrixTranslationFromVector(pivot);
            XMFLOAT4X4 m;
            XMStoreFloat4x4(&m, mSpin * XMLoadFloat4x4(&a.baseWorld));

            NaniteInstanceGpu gi = a.templateGpu;
            const float w0[4] = { m._11, m._21, m._31, m._41 };
            const float w1[4] = { m._12, m._22, m._32, m._42 };
            const float w2[4] = { m._13, m._23, m._33, m._43 };
            std::memcpy(gi.world0, w0, sizeof(w0));
            std::memcpy(gi.world1, w1, sizeof(w1));
            std::memcpy(gi.world2, w2, sizeof(w2));

            const XMMATRIX a3 = XMMatrixSet(m._11, m._12, m._13, 0.0f, m._21, m._22, m._23, 0.0f,
                                            m._31, m._32, m._33, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
            XMVECTOR det;
            const XMMATRIX inv = XMMatrixInverse(&det, a3);
            XMFLOAT4X4 invF;
            XMStoreFloat4x4(&invF, inv);
            gi.normal0[0] = invF._11; gi.normal0[1] = invF._12; gi.normal0[2] = invF._13;
            gi.normal1[0] = invF._21; gi.normal1[1] = invF._22; gi.normal1[2] = invF._23;
            gi.normal2[0] = invF._31; gi.normal2[1] = invF._32; gi.normal2[2] = invF._33;
            gi.normal2[3] = XMVectorGetX(det) < 0 ? -1.0f : 1.0f;

            const UINT byteOffset = a.instanceIndex * static_cast<UINT>(sizeof(NaniteInstanceGpu));
            const D3D11_BOX box{ byteOffset, 0u, 0u, byteOffset + static_cast<UINT>(sizeof(NaniteInstanceGpu)), 1u, 1u };
            m_context->UpdateSubresource(m_instances.buffer.Get(), 0u, &box, &gi, 0u, 0u);
        }
        m_lastAnimTime = t;
        m_animDirty = false;
    }

    bool D3D11NaniteRenderer::IsCellVisible(std::uint32_t cellIndex) const
    {
        const std::size_t word = cellIndex / 32u;
        if (word >= m_cellWords) {
            return true;
        }
        return (m_cellBits[word] >> (cellIndex % 32u)) & 1u;
    }

    // =========================================================================================
    // Frame
    // =========================================================================================
    void D3D11NaniteRenderer::UpdateFrameConstants(const Camera& camera, const RenderSettings& settings)
    {
        const XMVECTOR eye = XMLoadFloat3(&camera.position);
        XMVECTOR fwd = XMVector3Normalize(XMLoadFloat3(&camera.forward));
        XMVECTOR up = XMVector3Normalize(XMLoadFloat3(&camera.up));
        if (XMVectorGetX(XMVector3LengthSq(XMVector3Cross(fwd, up))) < 1e-8f) {
            up = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
            if (XMVectorGetX(XMVector3LengthSq(XMVector3Cross(fwd, up))) < 1e-8f) {
                up = XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        // Skyrim's world is right-handed (X east, Y north, Z up): a right-handed view keeps east on the right of
        // the screen when looking north (a left-handed LookTo would mirror the world).
        const XMMATRIX view = XMMatrixLookToRH(eye, fwd, up);
        const float aspect = static_cast<float>(m_viewW) / static_cast<float>(std::max(m_viewH, 1u));
        const XMMATRIX proj = settings.reverseZ
            ? XMMatrixPerspectiveFovRH(camera.fovYRadians, aspect, camera.zFar, camera.zNear)
            : XMMatrixPerspectiveFovRH(camera.fovYRadians, aspect, camera.zNear, camera.zFar);
        const XMMATRIX vp = XMMatrixMultiply(view, proj);

        NaniteFrameConstants& f = m_frame;
        f = NaniteFrameConstants{};
        m_terrainBinding = {};
        f.cameraPos = camera.position;
        f.zNear = camera.zNear;
        f.zFar = camera.zFar;
        if (camera.recorded) {
            const auto& p = *camera.recorded;
            if (settings.reverseZ) f.zFar = std::max(f.zFar, f.zNear * 2.f);
            const auto relative = settings.reverseZ ? ToReverseZ(p.viewProj, f.zNear, f.zFar) : p.viewProj;
            f.viewProj = PreTranslate(relative, {-p.posAdjust.x, -p.posAdjust.y, -p.posAdjust.z});
            f.projY = p.projY;
        } else {
            XMStoreFloat4x4(&f.viewProj, vp);
            XMFLOAT4X4 projF;
            XMStoreFloat4x4(&projF, proj);
            f.projY = projF._22;
        }
        ExtractFrustumPlanes(f.viewProj, f.frustumPlanes);

        XMStoreFloat3(&f.sunDir, XMVector3Normalize(XMVectorSet(0.45f, -0.35f, 0.82f, 0.0f)));
        f.sunColor = { 1.05f, 0.98f, 0.88f };
        f.ambientStrength = 0.55f;
        f.skyColor = { 0.62f, 0.72f, 0.88f };
        f.groundColor = { 0.32f, 0.30f, 0.26f };
        f.fogColor = { kSkyColor[0], kSkyColor[1], kSkyColor[2] };
        f.fogDensity = 3.0e-6f;
        f.fogMode = 0u;
        f.fogClamp = 1.0f;
        if (m_virtualTerrain && m_terrain) {
            m_terrainBinding = m_terrain->Prepare(m_device.Get(), f.sunDir);
            f.terrainScaleBias = m_terrainBinding.scaleBias;
            f.terrainBlend = m_terrainBinding.blend;
        }
        f.windowGlow = { settings.windowGlowColor.x, settings.windowGlowColor.y, settings.windowGlowColor.z, 0.0f };
        f.treeWind = settings.isWorldMap ? XMFLOAT4{ 0.0f, 0.0f, 0.0f, 0.0f } : settings.treeWind;
        f.treeSwayDisableDist = (!settings.isWorldMap && std::isfinite(settings.treeSwayDisableDistance) && settings.treeSwayDisableDistance > 0.0f)
            ? settings.treeSwayDisableDistance : 0.0f;
        f.foliageColorAdjust = { m_treeBrightness, m_treeSaturation, m_grassBrightness, m_grassSaturation };
        f.objectColorAdjust = { m_objectBrightness, m_objectSaturation, 0.f, 0.f };
        f.instanceMaskWordOffset = m_hiddenInstances.empty() ? 0u : static_cast<std::uint32_t>(m_instanceMaskOffset);
        UpdateEmittanceConstants(settings.windowGlowColor, settings.emittancePalette);
    }

    void D3D11NaniteRenderer::UpdateEmittanceConstants(const XMFLOAT3& fallbackGlow,
                                                       const std::array<XMFLOAT4, 256>* palette)
    {
        if (!m_context || !m_emittanceCb) return;
        std::array<XMFLOAT4, 256> next{};
        if (palette) {
            next = *palette;
        } else {
            next[0] = { fallbackGlow.x, fallbackGlow.y, fallbackGlow.z, 0.0f };
        }
        if (!m_emittanceDirty && std::memcmp(next.data(), m_lastEmittance.data(), sizeof(next)) == 0)
            return;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_emittanceCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, next.data(), sizeof(next));
            m_context->Unmap(m_emittanceCb.Get(), 0);
            m_lastEmittance = next;
            m_emittanceDirty = false;
        }
    }

    void D3D11NaniteRenderer::FinalizeFrameConstants(const RenderSettings& settings, bool reverseZ, bool useHiZ, bool sceneSeed)
    {
        NaniteFrameConstants& f = m_frame;
        const bool prevValid = useHiZ && Hiz().valid;
        f.prevViewProj = prevValid ? Hiz().viewProj : f.viewProj;
        f.screenWidth = static_cast<float>(m_viewW);
        f.screenHeight = static_cast<float>(m_viewH);
        f.errorThresholdPx = std::max(settings.errorThresholdPx, 0.01f);
        f.reverseZ = reverseZ ? 1u : 0u;
        f.enableHiZ = useHiZ ? 1u : 0u;
        f.enableBackfaceCone = settings.enableBackfaceCone ? 1u : 0u;
        f.debugMode = static_cast<std::uint32_t>(settings.debugMode);
        f.prevHiZValid = prevValid || sceneSeed ? 1u : 0u;
        f.hizMipCount = std::min(HiZLevelCount(m_viewW, m_viewH), Hiz().mipCount);
        f.instanceCount = m_sceneCommitted ? m_instanceCount : 0u;
        f.chunkCapacity = m_config.chunkCapacity;
        f.candidateCapacity = m_config.candidateCapacity;
        f.survivorCapacity = m_config.survivorCapacity;
        f.visibleTriCapacity = m_config.visibleTriangleCapacity;
        f.phase2InstanceCapacity = m_phase2InstanceCapacity;
        f.streamingEnabled = (m_stream.enabled && m_sceneCommitted) ? 1u : 0u;
        f.streamGroupWords = m_stream.groupWords;
        f.assetResidentWordOffset = m_stream.groupWords;
        f.foliageColorAdjust = { m_treeBrightness, m_treeSaturation, m_grassBrightness, m_grassSaturation };
        f.objectColorAdjust = { m_objectBrightness, m_objectSaturation, 0.f, 0.f };

        UploadFrameConstants(f);
    }

    void D3D11NaniteRenderer::UploadFrameConstants(const NaniteFrameConstants& f)
    {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_frameCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, &f, sizeof(f));
            m_context->Unmap(m_frameCb.Get(), 0);
        }
    }


    void D3D11NaniteRenderer::SetDispatchConstants(std::uint32_t phase, std::initializer_list<std::uint32_t> params)
    {
        NaniteDispatchConstants dc{};
        dc.phase = phase;
        std::size_t i = 0;
        for (const std::uint32_t p : params) {
            if (i < 7) {
                dc.params[i++] = p;
            }
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_dispatchCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, &dc, sizeof(dc));
            m_context->Unmap(m_dispatchCb.Get(), 0);
        }
    }

    void D3D11NaniteRenderer::BindCullResources(bool bindIndirectArgsUav)
    {
        ID3D11UnorderedAccessView* uavs[8] = {
            m_workState.uav.Get(), m_stats.uav.Get(),
            m_softwareRaster && !m_indexedCoverage ? m_swSurvivors.uav.Get() : nullptr, m_candidates.uav.Get(),
            m_clusterScratch.uav.Get(), m_phase2Instances.uav.Get(),
            bindIndirectArgsUav ? m_indirectArgs.uav.Get() : nullptr, m_visibleTris.uav.Get()
        };
        m_context->CSSetUnorderedAccessViews(0, 8, uavs, nullptr);
        ID3D11ShaderResourceView* srvs[12] = {
            m_instances.srv.Get(), m_assets.srv.Get(), m_levels.srv.Get(), m_sortedGroups.srv.Get(),
            m_groups.srv.Get(), m_clusters.srv.Get(), m_materials.srv.Get(), m_cellMask.srv.Get(), Hiz().srvAll.Get(),
            m_residency.srv.Get(), m_config.indexedObjects ? m_triangles.srv.Get() : nullptr, m_instanceBounds.srv.Get()
        };
        m_context->CSSetShaderResources(0, 12, srvs);
        ID3D11Buffer* cbs[2] = { m_frameCb.Get(), m_dispatchCb.Get() };
        m_context->CSSetConstantBuffers(0, 2, cbs);
    }

    void D3D11NaniteRenderer::UnbindCompute()
    {
        ID3D11UnorderedAccessView* nullUavs[8] = {};
        ID3D11ShaderResourceView* nullSrvs[12] = {};
        m_context->CSSetUnorderedAccessViews(0, 8, nullUavs, nullptr);
        m_context->CSSetShaderResources(0, 12, nullSrvs);
        m_context->CSSetShader(nullptr, nullptr, 0);
    }

    void D3D11NaniteRenderer::Dispatch2D(std::uint32_t groups)
    {
        if (groups == 0) {
            return;
        }
        const std::uint32_t x = std::min(groups, kDispatchRowGroups);
        const std::uint32_t y = (groups + kDispatchRowGroups - 1u) / kDispatchRowGroups;
        m_context->Dispatch(x, y, 1);
        ++m_dispatchesLastFrame;
    }

    void D3D11NaniteRenderer::BuildIndirectArgs(std::uint32_t counterOffset, std::uint32_t capacity, std::uint32_t itemsPerGroup, std::uint32_t argsOffset)
    {
        SetDispatchConstants(1u, { counterOffset, capacity, itemsPerGroup, argsOffset });
        BindCullResources(true);
        m_context->CSSetShader(m_csBuildArgs.Get(), nullptr, 0);
        m_context->Dispatch(1, 1, 1);
        ++m_dispatchesLastFrame;
    }

    void D3D11NaniteRenderer::RunCullPhase(std::uint32_t phase, const OriginalBatch* originals)
    {
        const bool p2 = phase == 2u;
        const bool bvhActive = m_gpuBvhActiveThisFrame && !originals;
        if (originals) {
            m_bvhRanLastFrame = false;
        } else if (!p2) {
            m_bvhRanLastFrame = bvhActive;
        }
        ID3D11Buffer* argsBuf = m_indirectArgs.buffer.Get();
        ID3D11ShaderResourceView* bvhSrvs[3] = { m_bvhNodes.srv.Get(), m_bvhRoots.srv.Get(), m_assetBvhMeta.srv.Get() };
        ID3D11ShaderResourceView* nullBvhSrvs[3] = {};
        if (bvhActive && !p2 && m_bvhStats.uav) {
            const UINT zeros[4] = { 0u, 0u, 0u, 0u };
            m_context->ClearUnorderedAccessViewUint(m_bvhStats.uav.Get(), zeros);
        }

        // 1. Instance cull. Both phases use the same instance bounds.
        if (originals) {
            SetDispatchConstants(1u, { originals->first, originals->count });
            BindCullResources(false);
            m_context->CSSetShader(m_csOriginals.Get(), nullptr, 0);
            Dispatch2D(originals->count);
        } else if (!p2) {
            if (bvhActive) {
                SetDispatchConstants(1u, { m_gpuBvhMinClustersActive });
            } else {
                SetDispatchConstants(1u, {});
            }
            BindCullResources(false);
            if (bvhActive) {
                m_context->CSSetShaderResources(12, 3, bvhSrvs);
                ID3D11UnorderedAccessView* statUav = m_bvhStats.uav.Get();
                m_context->CSSetUnorderedAccessViews(7, 1, &statUav, nullptr);
                m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csBvhInstanceCull.Get() : m_csBvhInstanceCull.Get(), nullptr, 0);
            } else {
                m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csInstanceCull.Get() : m_csInstanceCull.Get(), nullptr, 0);
            }
            Dispatch2D((m_instanceCount + 63u) / 64u);
            if (m_frame.geometryOptions & 2u) {
                if (bvhActive) {
                    m_context->CSSetShaderResources(12, 3, nullBvhSrvs);
                    BindCullResources(false);
                }
                const auto& t = m_stream.lead;
                const auto& q = m_stream.inverseTurn;
                SetDispatchConstants(1u, { std::bit_cast<UINT>(t.x), std::bit_cast<UINT>(t.y), std::bit_cast<UINT>(t.z),
                    std::bit_cast<UINT>(q.x), std::bit_cast<UINT>(q.y), std::bit_cast<UINT>(q.z), std::bit_cast<UINT>(q.w) });
                m_context->CSSetShader(m_csPredict.Get(), nullptr, 0);
                Dispatch2D((m_instanceCount + 63u) / 64u);
            }
        } else {
            BuildIndirectArgs(ws::kP2Instances, m_phase2InstanceCapacity, 64u, args::kP2InstanceCull);
            if (bvhActive) {
                SetDispatchConstants(2u, { m_gpuBvhMinClustersActive });
            } else {
                SetDispatchConstants(2u, {});
            }
            BindCullResources(false);
            if (bvhActive) {
                m_context->CSSetShaderResources(12, 3, bvhSrvs);
                ID3D11UnorderedAccessView* statUav = m_bvhStats.uav.Get();
                m_context->CSSetUnorderedAccessViews(7, 1, &statUav, nullptr);
                m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csBvhInstanceCull.Get() : m_csBvhInstanceCull.Get(), nullptr, 0);
            } else {
                m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csInstanceCull.Get() : m_csInstanceCull.Get(), nullptr, 0);
            }
            m_context->DispatchIndirect(argsBuf, args::kP2InstanceCull);
            ++m_dispatchesLastFrame;
        }

        // 2. Group cull (fixed: 1 thread group / chunk of 64 groups; hybrid BVH: GroupCullCS for small assets +
        //    BvhTraverseCS for large assets >= m_gpuBvhMinClustersActive, with fail-closed overlap guard).
        if (!originals) {
            if (bvhActive) {
                SetDispatchConstants(phase, {});
                BindCullResources(true);
                ID3D11UnorderedAccessView* bvhArgsUav = m_bvhIndirectArgs.uav.Get();
                ID3D11UnorderedAccessView* statUav = m_bvhStats.uav.Get();
                m_context->CSSetUnorderedAccessViews(2, 1, &bvhArgsUav, nullptr);
                m_context->CSSetUnorderedAccessViews(7, 1, &statUav, nullptr);
                m_context->CSSetShader(m_csBvhBuildArgs.Get(), nullptr, 0);
                m_context->Dispatch(1, 1, 1);
                ++m_dispatchesLastFrame;

                // BindCullResources(false) unbinds both IndirectArgs (u6) and BvhIndirectArgs (u2) before DispatchIndirect.
                BindCullResources(false);
                m_context->CSSetShader(m_csGroupCull.Get(), nullptr, 0);
                m_context->DispatchIndirect(argsBuf, p2 ? args::kP2GroupCull : args::kP1GroupCull);
                ++m_dispatchesLastFrame;

                m_context->CSSetShaderResources(12, 3, bvhSrvs);
                m_context->CSSetUnorderedAccessViews(7, 1, &statUav, nullptr);
                m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csBvhTraverse.Get() : m_csBvhTraverse.Get(), nullptr, 0);
                m_context->DispatchIndirect(m_bvhIndirectArgs.buffer.Get(), 0u);
                ++m_dispatchesLastFrame;
                m_context->CSSetShaderResources(12, 3, nullBvhSrvs);
            } else {
                BuildIndirectArgs(p2 ? ws::kP2Chunks : ws::kP1Chunks, m_config.chunkCapacity, 1u, p2 ? args::kP2GroupCull : args::kP1GroupCull);
                SetDispatchConstants(phase, {});
                BindCullResources(false);
                m_context->CSSetShader(m_csGroupCull.Get(), nullptr, 0);
                m_context->DispatchIndirect(argsBuf, p2 ? args::kP2GroupCull : args::kP1GroupCull);
                ++m_dispatchesLastFrame;
            }
        }

        // 3. Cluster cull (one thread per candidate).
        const UINT coverage = m_indexedCoverage && !p2;
        BuildIndirectArgs(p2 ? ws::kP2Candidates : ws::kP1Candidates, m_config.candidateCapacity, 64u, p2 ? args::kP2ClusterCull : args::kP1ClusterCull);
        std::uint32_t alpha[2]{};
        if (m_config.compactWorkBuffers) {
            static_assert(kMaxMaterialBuckets == 64);
            for (std::uint32_t b = 0; b < m_bucketCount; ++b)
                if (m_bucketClass[b] & kBucketAlphaTest) alpha[b >> 5] |= 1u << (b & 31u);
            SetDispatchConstants(phase, { 0u, alpha[0], alpha[1], coverage });
        } else {
            SetDispatchConstants(phase, { 0u, 0u, 0u, coverage });
        }
        BindCullResources(false);
        auto* cull = m_wpoCutoffActive ? m_wpo.csClusterCull.Get() : m_csClusterCull.Get();
        if (m_softwareRaster && !p2) {
            cull = coverage
                ? (m_wpoCutoffActive ? m_wpo.csCoverageCull.Get() : m_csCoverageCull.Get())
                : (m_softwareRasterMasked
                    ? (m_wpoCutoffActive ? m_wpo.csHybridCullMasked.Get() : m_csHybridCullMasked.Get())
                    : (m_wpoCutoffActive ? m_wpo.csHybridCull.Get() : m_csHybridCull.Get()));
        }
        m_context->CSSetShader(cull, nullptr, 0);
        m_context->DispatchIndirect(argsBuf, p2 ? args::kP2ClusterCull : args::kP1ClusterCull);
        ++m_dispatchesLastFrame;

        // 4. Bucket prefix -> draw args.
        BindCullResources(true);
        auto* prefixCs = m_csBucketPrefix.Get();
        if (m_softwareRaster && !p2) {
            prefixCs = m_softwareRasterMasked ? m_csHybridPrefixMasked.Get() : m_csHybridPrefix.Get();
        }
        m_context->CSSetShader(prefixCs, nullptr, 0);
        m_context->Dispatch(1, 1, 1);
        ++m_dispatchesLastFrame;

        // 4b. Next-Gen M2: Demand-decode any uncached active clusters into Tier-2 LRU cache before EmitTrianglesCS / EmitCoveredCS / SwRasterCS.
        if (m_stream.compressedVramPool) {
            UnbindCompute();
            EnsureActiveClustersDecoded(false, false, phase, m_softwareRaster && !p2 && !originals);
            // Restore exact phase dispatch constants for EmitTrianglesCS / EmitCoveredCS (docs/SNAN_V2_FORMAT.md §4.3 step 7).
            SetDispatchConstants(phase, { 0u, alpha[0], alpha[1], coverage });
        }

        // 5. Indexed coverage emits the first window itself, including
        // the unfiltered fallback if a camera cut outgrew the window.
        if (!coverage) {
            BindCullResources(false);
            m_context->CSSetShader(m_csEmitTriangles.Get(), nullptr, 0);
            m_context->DispatchIndirect(argsBuf, p2 ? args::kP2Emit : args::kP1Emit);
            ++m_dispatchesLastFrame;
        }

        UnbindCompute();
    }

    void D3D11NaniteRenderer::DrawPhase(std::uint32_t phase, const RenderSettings& settings, const PassTargets& t, bool skipOpaque)
    {
        if (skipOpaque) {
            bool anyAlpha = false;
            for (std::uint32_t b = 0; b < m_bucketCount; ++b) {
                if ((m_bucketClass[b] & kBucketAlphaTest) != 0u) {
                    anyAlpha = true;
                    break;
                }
            }
            if (!anyAlpha) return;
        }
        if (!m_config.compactWorkBuffers) {
            DrawWindow(phase, settings, t, phase - 1u, skipOpaque);
            return;
        }
        if (skipOpaque) {
            // DrawPhaseOpaqueVisWrite advanced m_visibleTris across windows 1..N-1.
            // Re-emit window 0 so alpha-tested buckets in window 0 read valid indices.
            SetDispatchConstants(phase, { 0u });
            BindCullResources(false);
            m_context->CSSetShader(m_csEmitTriangles.Get(), nullptr, 0);
            m_context->DispatchIndirect(m_indirectArgs.buffer.Get(), phase == 2u ? args::kP2Emit : args::kP1Emit);
            ++m_dispatchesLastFrame;
            UnbindCompute();
        }
        // The prefix pass already built every window's arguments. Later windows
        // reuse this phase's survivors and dispatch zero groups when empty.
        DrawWindow(phase, settings, t, 0u, skipOpaque);
        for (UINT w = 1; w < m_config.compactIndexWindows; ++w) {
            SetDispatchConstants(phase, { w * m_config.PhysicalTriangleCapacity() });
            BindCullResources(false);
            m_context->CSSetShader(m_csEmitTriangles.Get(), nullptr, 0);
            m_context->DispatchIndirect(m_indirectArgs.buffer.Get(), args::kSecondIndexWindowEmit + (w - 1u) * 12u);
            ++m_dispatchesLastFrame;
            UnbindCompute();
            DrawWindow(phase, settings, t, w, skipOpaque);
        }
    }

    ID3D11SamplerState* D3D11NaniteRenderer::BindObjectTextures()
    {
        ID3D11ShaderResourceView* atlas[] = {
            m_glowAtlasSrv ? m_glowAtlasSrv.Get() : m_fallbackGlowSrv.Get(),
            m_diffuseAtlasSrv ? m_diffuseAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            m_normalAtlasSrv.Get(), m_normalOverflowSrv.Get(),
            m_terrainBinding.current, m_terrainBinding.previous
        };
        m_context->PSSetShaderResources(9, 7, atlas);
        ID3D11SamplerState* leaves = m_opaqueSamplers[0] ? m_opaqueSamplers[0].Get() : m_samplerLinearWrap.Get();
        m_context->PSSetSamplers(2, 1, &leaves);
        ID3D11SamplerState* detailed = m_opaqueDetail ? m_opaqueSamplers[m_opaqueDetail - 1].Get() : nullptr;
        if (m_opaqueDetail == 2u && m_opaqueSamplers[0]) {
            // An upscaler sharpens the game's anisotropic samplers as they are bound, but only those
            // without a bias of their own. Take the same bias when one is active, so distant rock is as
            // crisp as nearby rock. Mode 2's fixed bias remains when nothing changes ours, such as at
            // native resolution.
            ComPtr<ID3D11SamplerState> bound;
            m_context->PSSetSamplers(0, 1, m_opaqueSamplers[0].GetAddressOf());
            m_context->PSGetSamplers(0, 1, &bound);
            D3D11_SAMPLER_DESC desc{};
            if (bound) bound->GetDesc(&desc);
            if (desc.MipLODBias != 0.0f) detailed = m_opaqueSamplers[0].Get();
            m_upscalerMipBias = desc.MipLODBias;
        }
        return detailed;
    }

    bool D3D11NaniteRenderer::UpdateDrawConstants(const PassTargets& t, UINT b, UINT phase, bool detailed)
    {
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_drawCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
        const NaniteDrawConstants data{ b, phase,
            m_enableNormals && m_normalAtlasSrv ? (m_normalOverflowSrv ? 2u : 1u) : 0u,
            (m_enableSnow ? 1u | m_snowColor : 0u) | (detailed ? 2u : 0u) |
            (t.composite && t.composite->finerNeedles ? 8u : 0u) |
            (t.composite && t.composite->smoothCellHandoff ? 16u : 0u),
            m_snowStrength, m_invCanopyFadeDistance };
        std::memcpy(mapped.pData, &data, sizeof(data));
        m_context->Unmap(m_drawCb.Get(), 0);
        return true;
    }

    void D3D11NaniteRenderer::DrawWindow(std::uint32_t phase, const RenderSettings& settings, const PassTargets& t,
                                        std::uint32_t drawTable, bool skipOpaque)
    {
        // Overdraw needs additive, depth-disabled draws. Replay just this window before
        // its indirect indices are reused, then let the ordinary lit draw own depth.
        if (t.inspect == DebugMode::Overdraw) {
            auto count = t;
            count.inspect = DebugMode::Lit;
            count.gbuffer = count.material = false;
            count.rtvs[0] = m_inspection.rtv.Get();
            count.rtvCount = 1;
            count.dsv = nullptr;
            auto mode = settings;
            mode.debugMode = DebugMode::Overdraw;
            // Reuse the ordinary overdraw shader without adding a branch to reflection shaders.
            auto constants = m_frame;
            constants.debugMode = std::uint32_t(mode.debugMode);
            UploadFrameConstants(constants);
            DrawWindow(phase, mode, count, drawTable);
            UploadFrameConstants(m_frame);
        }
        const bool inspect = t.inspect != DebugMode::Lit && t.inspect != DebugMode::Overdraw;
        const bool overdraw = settings.debugMode == DebugMode::Overdraw;
        m_context->OMSetRenderTargets(t.rtvCount + UINT(inspect), t.rtvs, t.dsv);
        m_context->RSSetViewports(1, &t.viewport);
        m_context->OMSetDepthStencilState(overdraw ? m_dsDisabled.Get() : t.depthState, 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m_context->OMSetBlendState(overdraw ? m_bsAdditive.Get() : m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);

        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        const bool lit = (t.gbuffer || !m_external) && !m_frame.enableClipPlane && settings.debugMode == DebugMode::Lit;
        const auto* photo = lit && t.rtvCount == 2 && t.composite && t.composite->fullGeometry &&
            !t.composite->isWaterReflection && FullGeometryBatches() ? t.composite->photoTextures : nullptr;
        if (photo) photo->Bind(m_context.Get());
        if (m_config.indexedObjects)
            m_context->IASetIndexBuffer(m_visibleTris.buffer.Get(), DXGI_FORMAT_R32_UINT, 0);
        ID3D11ShaderResourceView* srvs[9] = {
            m_config.indexedObjects ? m_clusterScratch.srv.Get() : m_visibleTris.srv.Get(), m_clusters.srv.Get(), m_vertices.srv.Get(), m_triangles.srv.Get(),
            m_instances.srv.Get(), m_materials.srv.Get(), m_workState.srv.Get(), m_cellMask.srv.Get(), m_instanceBounds.srv.Get()
        };
        m_context->VSSetShaderResources(0, 9, srvs);
        ID3D11SamplerState* detailed = BindObjectTextures();
        ID3D11Buffer* cbs[4] = { m_frameCb.Get(), nullptr, m_drawCb.Get(), m_emittanceCb.Get() };
        m_context->VSSetConstantBuffers(0, 3, cbs);
        m_context->PSSetConstantBuffers(0, 4, cbs);
        if (photo && photo->survey) {
            // Same conservative conversion as the native Hi-Z seed. A
            // null scene view means no assumptions about Skyrim's depth.
            SetDispatchConstants(t.sceneDepth ? 1u : 0u, {std::bit_cast<UINT>(t.sceneDepthScale),
                                                        std::bit_cast<UINT>(t.sceneDepthOffset)});
            m_context->PSSetConstantBuffers(1, 1, m_dispatchCb.GetAddressOf());
            ID3D11ShaderResourceView* depth[] = {photo->opaqueDepth.Get(), t.sceneDepth};
            m_context->PSSetShaderResources(16, 2, depth);
        }

        ID3D11RasterizerState* bothSides = t.frontCCW ? m_rsCullNoneCCW.Get() : m_rsCullNone.Get();
        ID3D11RasterizerState* cullBack = t.frontCCW ? m_rsCullBackCCW.Get() : m_rsCullBackCW.Get();
        ID3D11RasterizerState* bothSidesAlpha = t.reverseZ
            ? (t.frontCCW ? m_rsCullNoneCCWAlpha.Get() : m_rsCullNoneAlpha.Get())
            : bothSides;
        ID3D11RasterizerState* cullBackAlpha = t.reverseZ
            ? (t.frontCCW ? m_rsCullBackCCWAlpha.Get() : m_rsCullBackCWAlpha.Get())
            : cullBack;
        const int gbuffer = t.gbuffer ? 1 : 0;
        // Indexed lit draws get their bucket offset from the indirect args. Only the
        // normal atlas and snow flags remain live in this variant's draw constants.
        bool needConstants = true;
        // Single-sided alpha-tested surfaces (roof tiles, wall caps, architectural decals)
        // benefit from 4x anisotropic filtering without negative mip bias so grazing planes
        // stay crisp without thinning double-sided foliage cards.
        ID3D11SamplerState* const alphaSingleSidedSampler =
            (m_opaqueDetail > 0u && m_opaqueSamplers[0]) ? m_opaqueSamplers[0].Get() : m_samplerLinearWrap.Get();
        const bool useStreamMat = m_streamedMaterialsActive && lit && !inspect && !overdraw && !photo && !t.photoDepthOnly;
        // Opaque buckets first (early-Z, streamed materials with [earlydepthstencil]), alpha-tested cutouts last (.satl fitted alpha).
        for (int alphaPass = skipOpaque ? 1 : 0; alphaPass < 2; ++alphaPass) {
            if (alphaPass && t.photoDepthOnly) break;
            const bool streamOpaquePass = useStreamMat && (alphaPass == 0);
            if (streamOpaquePass)
                m_materialStream->BindPixelResources(m_context.Get());
            if (alphaPass && t.reverseZ && !overdraw && t.depthState == m_dsReverse.Get()) {
                m_context->OMSetDepthStencilState(m_dsReverseEqual.Get(), 0);
            }
            ID3D11SamplerState* boundSampler = !alphaPass && detailed ? detailed : m_samplerLinearWrap.Get();
            m_context->PSSetSamplers(0, 1, &boundSampler);
            m_context->VSSetShader(lit && !inspect
                ? (m_wpoCutoffActive ? m_wpo.vsLit[alphaPass].Get() : m_vsLit[alphaPass].Get())
                : (m_wpoCutoffActive ? m_wpo.vsDraw[alphaPass].Get() : m_vsDraw[alphaPass].Get()), nullptr, 0);
            m_context->PSSetShader(t.photoDepthOnly ? nullptr : photo ? photo->ps[alphaPass].Get() :
                                   inspect ? m_psInspect[t.material][alphaPass].Get() :
                                   streamOpaquePass && t.material ? m_psStreamNativeMaterial.Get() :
                                   streamOpaquePass ? m_psStreamLit[gbuffer].Get() :
                                   lit && t.material ? m_native.material[alphaPass].Get() :
                                   lit ? m_psLit[gbuffer][alphaPass].Get() : m_psDraw[gbuffer][alphaPass].Get(), nullptr, 0);
            for (std::uint32_t b = 0; b < m_bucketCount; ++b) {
                const std::uint8_t cls = m_bucketClass[b];
                const bool alpha = (cls & kBucketAlphaTest) != 0u;
                if (alpha != (alphaPass != 0)) {
                    continue;
                }
                if (alphaPass) {
                    ID3D11SamplerState* wantSampler = (cls & kBucketDoubleSided) != 0u
                        ? m_samplerLinearWrap.Get()
                        : alphaSingleSidedSampler;
                    if (wantSampler != boundSampler) {
                        m_context->PSSetSamplers(0, 1, &wantSampler);
                        boundSampler = wantSampler;
                    }
                }
                ID3D11RasterizerState* rs = alphaPass
                    ? ((cls & kBucketDoubleSided) != 0u ? bothSidesAlpha : cullBackAlpha)
                    : ((cls & kBucketDoubleSided) != 0u ? bothSides : cullBack);
                m_context->RSSetState(rs);
                if (needConstants && UpdateDrawConstants(t, b, phase, detailed != nullptr))
                    needConstants = !lit || !m_config.indexedObjects;
                const UINT record = drawTable * kMaxMaterialBuckets + b;
                if (m_config.indexedObjects)
                    m_context->DrawIndexedInstancedIndirect(m_indirectArgs.buffer.Get(), args::kDrawBase + record * 20u);
                else
                    m_context->DrawInstancedIndirect(m_indirectArgs.buffer.Get(), args::kDrawBase + record * 16u);
                ++m_drawCallsLastFrame;
            }
            if (streamOpaquePass)
                m_materialStream->UnbindPixelResources(m_context.Get());
        }

        ID3D11ShaderResourceView* nullSrvs[9] = {};
        if (photo) photo->Unbind(m_context.Get());
        if (m_config.indexedObjects)
            m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
        m_context->VSSetShaderResources(0, 9, nullSrvs);
        m_context->PSSetShaderResources(9, 7, nullSrvs);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
    }

    std::uint64_t D3D11NaniteRenderer::VisibilityStorageBytes() const noexcept
    {
        std::uint64_t bytes = 0;
        for (const auto* resource : { &m_swSurvivors, &m_visPacked, &m_visDepth, &m_visPayload,
                                      &m_visTileLists, &m_visTileCounts, &m_visTileDrawArgs }) {
            if (!resource->buffer) continue;
            D3D11_BUFFER_DESC desc{};
            resource->buffer->GetDesc(&desc);
            bytes += desc.ByteWidth;
        }
        bytes += VideoMemoryBytes(m_unifiedVisIdTex.Get());
        return bytes;
    }

    struct PreparedSwRasterShaders
    {
        bool wantOpaqueNvapi = false;
        bool wantMasked = false;
        bool maskedReady = false;
        bool streamedMaterials = false;
        bool nvapiSupported = false;
        std::uint64_t generation = 0u;
        double compileMs = 0.0;
        std::string maskedError;

        ComPtr<ID3D11ComputeShader> csSwPacked;
        ComPtr<ID3D11ComputeShader> csHybridCullMasked;
        ComPtr<ID3D11ComputeShader> csHybridPrefixMasked;
        ComPtr<ID3D11ComputeShader> csSwDepthMasked;
        ComPtr<ID3D11ComputeShader> csSwPayloadMasked;
        ComPtr<ID3D11ComputeShader> csSwPackedMasked;
        ComPtr<ID3D11PixelShader> psVisResolveMasked[3];
        ComPtr<ID3D11PixelShader> psStreamVisResolveMasked[3];
        ComPtr<ID3D11PixelShader> psInspectResolveMasked[2];

        // Bytecode fallback when device has D3D11_CREATE_DEVICE_SINGLETHREADED.
        std::vector<std::uint8_t> bcSwPacked;
        std::vector<std::uint8_t> bcHybridCullMasked;
        std::vector<std::uint8_t> bcHybridPrefixMasked;
        std::vector<std::uint8_t> bcSwDepthMasked;
        std::vector<std::uint8_t> bcSwPayloadMasked;
        std::vector<std::uint8_t> bcSwPackedMasked;
        std::vector<std::uint8_t> bcVisResolveMasked[3];
        std::vector<std::uint8_t> bcStreamVisResolveMasked[3];
        std::vector<std::uint8_t> bcInspectResolveMasked[2];
    };

    void PreparedSwRasterShadersDeleter::operator()(PreparedSwRasterShaders* p) const noexcept
    {
        delete p;
    }

    PreparedSwRasterShadersPtr D3D11NaniteRenderer::PrepareSwRasterShadersOffThread(
        ID3D11Device* device, const std::filesystem::path& shaderDir, const RendererConfig& cfg,
        bool wantOpaqueNvapi, bool wantMasked, std::uint64_t generation, std::string* outError)
    {
        if (shaderDir.empty()) {
            SetError(outError, "PrepareSwRasterShadersOffThread: empty shaderDir.");
            return nullptr;
        }
        if (!wantOpaqueNvapi && !wantMasked) {
            return nullptr;
        }
        const auto t0 = std::chrono::steady_clock::now();
        PreparedSwRasterShadersPtr out(new PreparedSwRasterShaders());
        out->wantOpaqueNvapi = wantOpaqueNvapi;
        out->wantMasked = wantMasked;
        out->streamedMaterials = cfg.streamedMaterials;
        out->generation = generation;

        const bool mtDevice = device && ((device->GetCreationFlags() & D3D11_CREATE_DEVICE_SINGLETHREADED) == 0u);
        const bool nvapiOk = device && QueryNvapiUint64AtomicSupported(device, nullptr);
        out->nvapiSupported = nvapiOk;

        constexpr UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        std::unordered_map<std::wstring, std::uint64_t> hashes;
        std::string fingerprint;
        if (!ScanShaderDirectory(shaderDir, false, hashes, fingerprint, nullptr)) {
            hashes.clear();
            fingerprint.clear();
        }
        auto& bytecodeCache = GetShaderBytecodeCache();
        auto compile = [&](const wchar_t* file, const char* entry, const char* target,
                           const std::vector<std::pair<const char*, const char*>>& macros,
                           std::vector<std::uint8_t>& outBytes) -> bool {
            outBytes.clear();
            const bool canCache = !fingerprint.empty() && file && hashes.contains(file);
            ShaderBytecodeKey key;
            if (canCache) {
                key = MakeShaderCacheKey(fingerprint, file, {}, entry, target, macros, flags);
                if (auto cached = bytecodeCache.Find(key)) {
                    outBytes = *cached;
                    return true;
                }
            }
            std::vector<D3D_SHADER_MACRO> d3dMacros;
            d3dMacros.reserve(macros.size() + 1);
            for (const auto& [k, v] : macros) d3dMacros.push_back({ k, v });
            d3dMacros.push_back({ nullptr, nullptr });
            ComPtr<ID3DBlob> blob;
            ComPtr<ID3DBlob> errors;
            const HRESULT hr = D3DCompileFromFile((shaderDir / file).c_str(), d3dMacros.data(),
                D3D_COMPILE_STANDARD_FILE_INCLUDE, entry, target, flags, 0,
                blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
            if (FAILED(hr)) {
                std::string msg = "SW raster shader '" + WideToUtf8(file) + "' (" + entry + ") failed (" + HrToString(hr) + ")";
                if (errors) {
                    msg += ": ";
                    msg.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                    OutputDebugStringA(static_cast<const char*>(errors->GetBufferPointer()));
                }
                SetError(outError, msg);
                return false;
            }
            const auto* ptr = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
            auto shared = std::make_shared<std::vector<std::uint8_t>>(ptr, ptr + blob->GetBufferSize());
            if (canCache) bytecodeCache.Store(std::move(key), shared);
            outBytes = *shared;
            return true;
        };

        auto finalizeCs = [&](std::vector<std::uint8_t>& bc, ComPtr<ID3D11ComputeShader>& dstCs,
                              std::vector<std::uint8_t>& dstBc, const char* label) -> bool {
            if (mtDevice) {
                if (const HRESULT hr = device->CreateComputeShader(bc.data(), bc.size(), nullptr, dstCs.ReleaseAndGetAddressOf()); FAILED(hr)) {
                    SetError(outError, std::string("CreateComputeShader failed for ") + label + " (" + HrToString(hr) + ")");
                    return false;
                }
            } else {
                dstBc = std::move(bc);
            }
            return true;
        };
        auto finalizePs = [&](std::vector<std::uint8_t>& bc, ComPtr<ID3D11PixelShader>& dstPs,
                              std::vector<std::uint8_t>& dstBc, const char* label) -> bool {
            if (mtDevice) {
                if (const HRESULT hr = device->CreatePixelShader(bc.data(), bc.size(), nullptr, dstPs.ReleaseAndGetAddressOf()); FAILED(hr)) {
                    SetError(outError, std::string("CreatePixelShader failed for ") + label + " (" + HrToString(hr) + ")");
                    return false;
                }
            } else {
                dstBc = std::move(bc);
            }
            return true;
        };

        // 1. Optional NVAPI 64-bit atomic opaque SW raster shader (never fails the bundle if unsupported).
        if (nvapiOk && (wantOpaqueNvapi || wantMasked)) {
            std::vector<std::uint8_t> bc;
            if (compile(L"NaniteSwRasterCS.hlsl", "SwRasterCS", "cs_5_0", { { "SW_ATOMIC64", "1" } }, bc)) {
                if (mtDevice) {
                    out->csSwPacked = CreateNvapiComputeShader(device, bc);
                } else {
                    out->bcSwPacked = std::move(bc);
                }
            }
        }

        // 2. Full SW_MASKED dual-queue bundle (+ optional NVAPI 64-bit atomic masked shader).
        // Keep opaque NVAPI results intact even if masked compilation fails (L4).
        if (wantMasked) {
            std::string maskedErr;
            auto compileMasked = [&](const wchar_t* file, const char* entry, const char* target,
                                     const std::vector<std::pair<const char*, const char*>>& macros,
                                     std::vector<std::uint8_t>& outBytes) -> bool {
                const bool ok = compile(file, entry, target, macros, outBytes);
                if (!ok && outError && !outError->empty()) {
                    maskedErr = *outError;
                }
                return ok;
            };
            const char* indexedVal = cfg.indexedObjects ? "1" : "0";
            const char* grassStatsVal = cfg.collectGrassStats ? "1" : "0";
            const auto indexWindows = std::to_string(cfg.compactIndexWindows);
            auto addCsCommon = [&](std::vector<std::pair<const char*, const char*>>& macros) {
                macros.emplace_back("NANITE_INDEXED", indexedVal);
                macros.emplace_back("GRASS_STATS", grassStatsVal);
                if (cfg.compactWorkBuffers) macros.emplace_back("NANITE_COMPACT_INDEX", indexWindows.c_str());
                if (cfg.reuseGrass) macros.emplace_back("NANITE_REUSE", "1");
                macros.emplace_back("SW_MASKED", "1");
            };

            bool maskedOk = true;
            std::vector<std::uint8_t> bc;
            std::vector<std::pair<const char*, const char*>> macros;

            addCsCommon(macros);
            macros.emplace_back("NANITE_HYBRID", "1");
            maskedOk = maskedOk && compileMasked(L"NaniteCullCS.hlsl", "ClusterCullCS", "cs_5_0", macros, bc) &&
                       finalizeCs(bc, out->csHybridCullMasked, out->bcHybridCullMasked, "ClusterCullCS[SW_MASKED]");

            maskedOk = maskedOk && compileMasked(L"NaniteCullCS.hlsl", "BucketPrefixCS", "cs_5_0", macros, bc) &&
                       finalizeCs(bc, out->csHybridPrefixMasked, out->bcHybridPrefixMasked, "BucketPrefixCS[SW_MASKED]");

            macros.clear();
            addCsCommon(macros);
            maskedOk = maskedOk && compileMasked(L"NaniteSwRasterCS.hlsl", "SwRasterCS", "cs_5_0", macros, bc) &&
                       finalizeCs(bc, out->csSwDepthMasked, out->bcSwDepthMasked, "SwRasterCS[SW_MASKED]");

            macros.emplace_back("SW_PAYLOAD", "1");
            maskedOk = maskedOk && compileMasked(L"NaniteSwRasterCS.hlsl", "SwRasterCS", "cs_5_0", macros, bc) &&
                       finalizeCs(bc, out->csSwPayloadMasked, out->bcSwPayloadMasked, "SwRasterCS[SW_MASKED,SW_PAYLOAD]");

            if (maskedOk && nvapiOk) {
                std::vector<std::uint8_t> nvBc;
                if (compile(L"NaniteSwRasterCS.hlsl", "SwRasterCS", "cs_5_0",
                            { { "SW_ATOMIC64", "1" }, { "SW_MASKED", "1" } }, nvBc)) {
                    if (mtDevice) {
                        out->csSwPackedMasked = CreateNvapiComputeShader(device, nvBc);
                    } else {
                        out->bcSwPackedMasked = std::move(nvBc);
                    }
                }
            }

            for (int i = 0; i < 3 && maskedOk; ++i) {
                macros = {
                    { "NANITE_GBUFFER", i != 0 ? "1" : "0" },
                    { "NANITE_MATERIAL", i == 2 ? "1" : "0" },
                    { "SW_MASKED", "1" }
                };
                maskedOk = maskedOk && compileMasked(L"NaniteVisResolve.hlsl", "VisResolvePS", "ps_5_0", macros, bc) &&
                           finalizePs(bc, out->psVisResolveMasked[i], out->bcVisResolveMasked[i], "VisResolvePS[SW_MASKED]");
                if (maskedOk && cfg.streamedMaterials) {
                    macros.emplace_back("NANITE_STREAMED_MATERIALS", "1");
                    maskedOk = maskedOk && compileMasked(L"NaniteVisResolve.hlsl", "VisResolvePS", "ps_5_0", macros, bc) &&
                               finalizePs(bc, out->psStreamVisResolveMasked[i], out->bcStreamVisResolveMasked[i], "VisResolvePS[SW_MASKED,STREAM]");
                }
            }
            for (int material = 0; material < 2 && maskedOk; ++material) {
                macros = {
                    { "NANITE_GBUFFER", "1" },
                    { "NANITE_MATERIAL", material != 0 ? "1" : "0" },
                    { "NANITE_INSPECT", "1" },
                    { "SW_MASKED", "1" }
                };
                maskedOk = maskedOk && compileMasked(L"NaniteVisResolve.hlsl", "VisResolvePS", "ps_5_0", macros, bc) &&
                           finalizePs(bc, out->psInspectResolveMasked[material], out->bcInspectResolveMasked[material], "VisResolvePS[SW_MASKED,INSPECT]");
            }
            out->maskedReady = maskedOk;
            if (!maskedOk) {
                out->maskedError = maskedErr.empty() && outError ? *outError : maskedErr;
                if (!wantOpaqueNvapi) {
                    return nullptr;
                }
            }
        }

        out->compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    bool D3D11NaniteRenderer::InstallPreparedSwRasterShaders(PreparedSwRasterShaders& prepared, std::string* outError)
    {
        if (!m_device) {
            SetError(outError, "InstallPreparedSwRasterShaders called before device init.");
            return false;
        }
        if (prepared.generation != m_shaderReloadGeneration) {
            SetError(outError, "InstallPreparedSwRasterShaders: discarded stale shader generation.");
            return false;
        }
        ID3D11Device* dev = m_device.Get();
        auto takeCs = [&](ComPtr<ID3D11ComputeShader>& src, const std::vector<std::uint8_t>& bc,
                          ComPtr<ID3D11ComputeShader>& dst) -> bool {
            if (src) { dst = std::move(src); return true; }
            return !bc.empty() && SUCCEEDED(dev->CreateComputeShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };
        auto takePs = [&](ComPtr<ID3D11PixelShader>& src, const std::vector<std::uint8_t>& bc,
                          ComPtr<ID3D11PixelShader>& dst) -> bool {
            if (src) { dst = std::move(src); return true; }
            return !bc.empty() && SUCCEEDED(dev->CreatePixelShader(bc.data(), bc.size(), nullptr, dst.ReleaseAndGetAddressOf()));
        };

        if (prepared.wantOpaqueNvapi || prepared.wantMasked) {
            if (prepared.csSwPacked) {
                m_csSwPacked = std::move(prepared.csSwPacked);
            } else if (!prepared.bcSwPacked.empty()) {
                m_csSwPacked = CreateNvapiComputeShader(dev, prepared.bcSwPacked);
            }
            m_nvapiProbed = true;
        }

        if (prepared.wantMasked) {
            if (!prepared.maskedReady) {
                m_swMaskedProbed = true;
                m_swMaskedPending = false;
                SetError(outError, prepared.maskedError.empty() ? "Masked SW raster bundle failed." : prepared.maskedError);
                return false;
            }
            ComPtr<ID3D11ComputeShader> hybridCull, hybridPrefix, swDepth, swPayload, swPackedMasked;
            ComPtr<ID3D11PixelShader> visResolve[3], streamVisResolve[3], inspectResolve[2];
            if (!takeCs(prepared.csHybridCullMasked, prepared.bcHybridCullMasked, hybridCull) ||
                !takeCs(prepared.csHybridPrefixMasked, prepared.bcHybridPrefixMasked, hybridPrefix) ||
                !takeCs(prepared.csSwDepthMasked, prepared.bcSwDepthMasked, swDepth) ||
                !takeCs(prepared.csSwPayloadMasked, prepared.bcSwPayloadMasked, swPayload)) {
                SetError(outError, "InstallPreparedSwRasterShaders: failed to create masked compute shaders.");
                return false;
            }
            if (prepared.csSwPackedMasked) {
                swPackedMasked = std::move(prepared.csSwPackedMasked);
            } else if (!prepared.bcSwPackedMasked.empty()) {
                swPackedMasked = CreateNvapiComputeShader(dev, prepared.bcSwPackedMasked);
            }
            for (int i = 0; i < 3; ++i) {
                if (!takePs(prepared.psVisResolveMasked[i], prepared.bcVisResolveMasked[i], visResolve[i])) {
                    SetError(outError, "InstallPreparedSwRasterShaders: failed to create masked VisResolvePS.");
                    return false;
                }
                if (m_config.streamedMaterials && prepared.streamedMaterials) {
                    if (!takePs(prepared.psStreamVisResolveMasked[i], prepared.bcStreamVisResolveMasked[i], streamVisResolve[i])) {
                        SetError(outError, "InstallPreparedSwRasterShaders: failed to create masked streamed VisResolvePS.");
                        return false;
                    }
                }
            }
            for (int material = 0; material < 2; ++material) {
                if (!takePs(prepared.psInspectResolveMasked[material], prepared.bcInspectResolveMasked[material], inspectResolve[material])) {
                    SetError(outError, "InstallPreparedSwRasterShaders: failed to create masked inspect VisResolvePS.");
                    return false;
                }
            }

            m_csHybridCullMasked = std::move(hybridCull);
            m_csHybridPrefixMasked = std::move(hybridPrefix);
            m_csSwDepthMasked = std::move(swDepth);
            m_csSwPayloadMasked = std::move(swPayload);
            m_csSwPackedMasked = std::move(swPackedMasked);
            for (int i = 0; i < 3; ++i) {
                m_psVisResolveMasked[i] = std::move(visResolve[i]);
                m_psStreamVisResolveMasked[i] = std::move(streamVisResolve[i]);
            }
            for (int material = 0; material < 2; ++material) {
                m_psInspectResolveMasked[material] = std::move(inspectResolve[material]);
            }
            m_swMaskedProbed = true;
            m_nvapiMaskedProbed = true;
            m_swMaskedCompiled = true;
            m_swMaskedPending = false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::EnsureSoftwareMaskedRaster()
    {
        if (m_swMaskedCompiled) {
            return true;
        }
        if (!m_allowSyncSwRasterCompile) {
            return false;
        }
        if (!m_swMaskedProbed) {
            m_swMaskedProbed = true;
            std::string err;
            auto prepared = PrepareSwRasterShadersOffThread(
                m_device.Get(), m_shaderDir, m_config, !m_nvapiProbed, true, m_shaderReloadGeneration, &err);
            if (!prepared || !InstallPreparedSwRasterShaders(*prepared, &err)) {
                std::fprintf(stderr, "[SkyrimNanite] Masked SW raster shader preparation failed (%s); falling back to HW.\n",
                    err.c_str());
                return false;
            }
        }
        return m_swMaskedCompiled;
    }

    bool D3D11NaniteRenderer::EnsureWpoCutoffShaders(bool needSw, bool needSwMasked, bool needPacked, bool needPackedMasked, bool needUnifiedVis)
    {
        if (m_wpo.failed || !m_device) return false;
        const bool wantBase = !m_wpo.baseReady;
        const bool wantSw = needSw && !m_wpo.swReady;
        const bool wantSwMasked = needSwMasked && !m_wpo.swMaskedReady;
        const bool wantPacked = needPacked && !m_wpo.swPackedProbed;
        const bool wantPackedMasked = needPackedMasked && !m_wpo.swPackedMaskedProbed;
        const bool wantUnified = needUnifiedVis && !m_wpo.unifiedVisReady;
        if (!wantBase && !wantSw && !wantSwMasked && !wantPacked && !wantPackedMasked && !wantUnified) {
            return true;
        }

        constexpr UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        const char* indexedVal = m_config.indexedObjects ? "1" : "0";
        const char* grassStatsVal = m_config.collectGrassStats ? "1" : "0";
        const auto indexWindows = std::to_string(m_config.compactIndexWindows);

        std::unordered_map<std::wstring, std::uint64_t> hashes;
        std::string fingerprint;
        if (!ScanShaderDirectory(m_shaderDir, false, hashes, fingerprint, nullptr)) {
            hashes.clear();
            fingerprint.clear();
        }

        enum class WpoKind : std::uint8_t { CS, VS, PS };
        struct WpoJob {
            WpoKind kind;
            const wchar_t* file;
            const char* entry;
            const char* target;
            std::vector<std::pair<const char*, const char*>> macros;
            ComPtr<ID3D11ComputeShader>* dstCs{};
            ComPtr<ID3D11VertexShader>* dstVs{};
            ComPtr<ID3D11PixelShader>* dstPs{};
            ShaderBytecodePtr bytecode;
            ShaderBytecodeKey cacheKey;
            bool canCache{};
            std::string error;
        };
        std::vector<WpoJob> jobs;
        auto addCsCommon = [&](std::vector<std::pair<const char*, const char*>>& macros) {
            macros.emplace_back("NANITE_INDEXED", indexedVal);
            macros.emplace_back("GRASS_STATS", grassStatsVal);
            if (m_config.compactWorkBuffers) macros.emplace_back("NANITE_COMPACT_INDEX", indexWindows.c_str());
            if (m_config.reuseGrass) macros.emplace_back("NANITE_REUSE", "1");
            macros.emplace_back("NANITE_WPO_CUTOFF", "1");
        };
        auto queueCs = [&](const wchar_t* file, const char* entry, std::vector<std::pair<const char*, const char*>> macros,
                           ComPtr<ID3D11ComputeShader>& dst) {
            jobs.push_back({ WpoKind::CS, file, entry, "cs_5_0", std::move(macros), std::addressof(dst), nullptr, nullptr });
        };
        auto queueVs = [&](const wchar_t* file, const char* entry, std::vector<std::pair<const char*, const char*>> macros,
                           ComPtr<ID3D11VertexShader>& dst) {
            jobs.push_back({ WpoKind::VS, file, entry, "vs_5_0", std::move(macros), nullptr, std::addressof(dst), nullptr });
        };
        auto queuePs = [&](const wchar_t* file, const char* entry, std::vector<std::pair<const char*, const char*>> macros,
                           ComPtr<ID3D11PixelShader>& dst) {
            jobs.push_back({ WpoKind::PS, file, entry, "ps_5_0", std::move(macros), nullptr, nullptr, std::addressof(dst) });
        };

        if (wantBase) {
            for (int a = 0; a < 2; ++a) {
                const char* av = a ? "1" : "0";
                queueVs(L"NaniteDraw.hlsl", "VSMain",
                    { { "NANITE_INDEXED", indexedVal }, { "NANITE_LIT_MAIN", "0" }, { "NANITE_ALPHA_TEST", av }, { "NANITE_WPO_CUTOFF", "1" } },
                    m_wpo.vsDraw[a]);
                queueVs(L"NaniteDraw.hlsl", "VSMain",
                    { { "NANITE_INDEXED", indexedVal }, { "NANITE_LIT_MAIN", "1" }, { "NANITE_ALPHA_TEST", av }, { "NANITE_WPO_CUTOFF", "1" } },
                    m_wpo.vsLit[a]);
            }
            std::vector<std::pair<const char*, const char*>> csMacros;
            addCsCommon(csMacros);
            queueCs(L"NaniteCullCS.hlsl", "InstanceCullCS", csMacros, m_wpo.csInstanceCull);
            queueCs(L"NaniteCullCS.hlsl", "ClusterCullCS", csMacros, m_wpo.csClusterCull);
            auto hybridMacros = csMacros;
            hybridMacros.emplace_back("NANITE_HYBRID", "1");
            queueCs(L"NaniteCullCS.hlsl", "ClusterCullCS", std::move(hybridMacros), m_wpo.csHybridCull);
            if (m_config.indexedObjects) {
                auto covMacros = csMacros;
                covMacros.emplace_back("NANITE_INDEX_COVERAGE", "1");
                queueCs(L"NaniteCullCS.hlsl", "ClusterCullCS", std::move(covMacros), m_wpo.csCoverageCull);
            }
            if (m_config.gpuBvhCull) {
                const std::vector<std::pair<const char*, const char*>> bvhMacros{
                    { "NANITE_INDEXED", indexedVal }, { "NANITE_WPO_CUTOFF", "1" }
                };
                queueCs(L"NaniteBvhCullCS.hlsl", "BvhInstanceCullCS", bvhMacros, m_wpo.csBvhInstanceCull);
                queueCs(L"NaniteBvhCullCS.hlsl", "BvhTraverseCS", bvhMacros, m_wpo.csBvhTraverse);
            }
        }
        if (wantSw) {
            std::vector<std::pair<const char*, const char*>> csMacros;
            addCsCommon(csMacros);
            auto payMacros = csMacros;
            payMacros.emplace_back("SW_PAYLOAD", "1");
            queueCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", csMacros, m_wpo.csSwDepth);
            queueCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", std::move(payMacros), m_wpo.csSwPayload);
            if (m_config.indexedObjects) {
                auto covMacros = csMacros;
                covMacros.emplace_back("SW_COVERAGE", "1");
                queueCs(L"NaniteSwRasterCS.hlsl", "EmitCoveredCS", std::move(covMacros), m_wpo.csEmitCovered);
            }
            for (int i = 0; i < 3; ++i) {
                std::vector<std::pair<const char*, const char*>> psMacros{
                    { "NANITE_GBUFFER", i != 0 ? "1" : "0" },
                    { "NANITE_MATERIAL", i == 2 ? "1" : "0" },
                    { "NANITE_WPO_CUTOFF", "1" }
                };
                queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS", psMacros, m_wpo.psVisResolve[i]);
                if (m_config.streamedMaterials) {
                    psMacros.emplace_back("NANITE_STREAMED_MATERIALS", "1");
                    queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS", std::move(psMacros), m_wpo.psStreamVisResolve[i]);
                }
            }
            for (int mat = 0; mat < 2; ++mat) {
                queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS",
                    { { "NANITE_GBUFFER", "1" }, { "NANITE_MATERIAL", mat ? "1" : "0" },
                      { "NANITE_INSPECT", "1" }, { "NANITE_WPO_CUTOFF", "1" } },
                    m_wpo.psInspectResolve[mat]);
            }
        }
        if (wantSwMasked) {
            std::vector<std::pair<const char*, const char*>> csMacros;
            addCsCommon(csMacros);
            csMacros.emplace_back("SW_MASKED", "1");
            auto hybMacros = csMacros;
            hybMacros.emplace_back("NANITE_HYBRID", "1");
            auto payMacros = csMacros;
            payMacros.emplace_back("SW_PAYLOAD", "1");
            queueCs(L"NaniteCullCS.hlsl", "ClusterCullCS", std::move(hybMacros), m_wpo.csHybridCullMasked);
            queueCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", csMacros, m_wpo.csSwDepthMasked);
            queueCs(L"NaniteSwRasterCS.hlsl", "SwRasterCS", std::move(payMacros), m_wpo.csSwPayloadMasked);
            for (int i = 0; i < 3; ++i) {
                std::vector<std::pair<const char*, const char*>> psMacros{
                    { "NANITE_GBUFFER", i != 0 ? "1" : "0" },
                    { "NANITE_MATERIAL", i == 2 ? "1" : "0" },
                    { "SW_MASKED", "1" },
                    { "NANITE_WPO_CUTOFF", "1" }
                };
                queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS", psMacros, m_wpo.psVisResolveMasked[i]);
                if (m_config.streamedMaterials) {
                    psMacros.emplace_back("NANITE_STREAMED_MATERIALS", "1");
                    queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS", std::move(psMacros), m_wpo.psStreamVisResolveMasked[i]);
                }
            }
            for (int mat = 0; mat < 2; ++mat) {
                queuePs(L"NaniteVisResolve.hlsl", "VisResolvePS",
                    { { "NANITE_GBUFFER", "1" }, { "NANITE_MATERIAL", mat ? "1" : "0" },
                      { "NANITE_INSPECT", "1" }, { "SW_MASKED", "1" }, { "NANITE_WPO_CUTOFF", "1" } },
                    m_wpo.psInspectResolveMasked[mat]);
            }
        }
        if (wantUnified) {
            queueVs(L"NaniteVisWrite.hlsl", "VisWriteVS",
                { { "NANITE_INDEXED", "1" }, { "NANITE_WPO_CUTOFF", "1" } }, m_wpo.vsVisWrite);
            const char* binNames[4] = { "0", "1", "2", "3" };
            for (int b = 0; b < 4; ++b) {
                for (int mode = 0; mode < 3; ++mode) {
                    std::vector<std::pair<const char*, const char*>> psMacros{
                        { "NANITE_INDEXED", "1" },
                        { "VIS_MATERIAL_BIN", binNames[b] },
                        { "NANITE_GBUFFER", mode != 0 ? "1" : "0" },
                        { "NANITE_MATERIAL", mode == 2 ? "1" : "0" },
                        { "NANITE_WPO_CUTOFF", "1" }
                    };
                    queuePs(L"NaniteVisBinResolve.hlsl", "VisBinResolvePS", psMacros, m_wpo.psVisBinResolve[b][mode]);
                    if (m_config.streamedMaterials) {
                        psMacros.emplace_back("NANITE_STREAMED_MATERIALS", "1");
                        queuePs(L"NaniteVisBinResolve.hlsl", "VisBinResolvePS", std::move(psMacros), m_wpo.psStreamVisBinResolve[b][mode]);
                    }
                }
                for (int mat = 0; mat < 2; ++mat) {
                    queuePs(L"NaniteVisBinResolve.hlsl", "VisBinResolvePS",
                        { { "NANITE_INDEXED", "1" }, { "VIS_MATERIAL_BIN", binNames[b] },
                          { "NANITE_GBUFFER", "1" }, { "NANITE_MATERIAL", mat ? "1" : "0" },
                          { "NANITE_INSPECT", "1" }, { "NANITE_WPO_CUTOFF", "1" } },
                        m_wpo.psVisBinInspect[b][mat]);
                }
            }
        }

        // Parallel compilation across up to 8 worker threads with process-local DXBC caching (same as CompileShaders).
        auto& bytecodeCache = GetShaderBytecodeCache();
        std::vector<std::size_t> missed;
        missed.reserve(jobs.size());
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            auto& j = jobs[i];
            j.canCache = !fingerprint.empty() && j.file && hashes.contains(j.file);
            if (j.canCache) {
                j.cacheKey = MakeShaderCacheKey(fingerprint, j.file, {}, j.entry, j.target, j.macros, flags);
                j.bytecode = bytecodeCache.Find(j.cacheKey);
            }
            if (!j.bytecode) missed.push_back(i);
        }
        std::atomic<std::size_t> nextMiss{ 0u };
        const std::size_t workers = std::min<std::size_t>(
            missed.size(), std::max<std::size_t>(1u, std::min<std::size_t>(8u, std::thread::hardware_concurrency())));
        auto workerFn = [&]() {
            for (;;) {
                const std::size_t mi = nextMiss.fetch_add(1u, std::memory_order_relaxed);
                if (mi >= missed.size()) break;
                auto& j = jobs[missed[mi]];
                std::vector<D3D_SHADER_MACRO> d3dMacros;
                d3dMacros.reserve(j.macros.size() + 1);
                for (const auto& [k, v] : j.macros) d3dMacros.push_back({ k, v });
                d3dMacros.push_back({ nullptr, nullptr });
                ComPtr<ID3DBlob> blob, errors;
                const HRESULT hr = D3DCompileFromFile((m_shaderDir / j.file).c_str(), d3dMacros.data(),
                    D3D_COMPILE_STANDARD_FILE_INCLUDE, j.entry, j.target, flags, 0,
                    blob.ReleaseAndGetAddressOf(), errors.GetAddressOf());
                if (FAILED(hr)) {
                    j.error = WideToUtf8(j.file) + " [" + j.entry + "/" + j.target + "] " + HrToString(hr);
                    if (errors) {
                        j.error += ": ";
                        j.error.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
                    }
                } else {
                    const auto* ptr = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
                    auto bytes = std::make_shared<std::vector<std::uint8_t>>(ptr, ptr + blob->GetBufferSize());
                    if (j.canCache) bytecodeCache.Store(j.cacheKey, bytes);
                    j.bytecode = std::move(bytes);
                }
            }
        };
        if (workers == 1u) {
            workerFn();
        } else if (workers > 1u) {
            std::vector<std::thread> pool;
            pool.reserve(workers);
            for (std::size_t w = 0; w < workers; ++w) pool.emplace_back(workerFn);
            for (auto& t : pool) t.join();
        }

        for (auto& j : jobs) {
            if (!j.error.empty() || !j.bytecode) {
                spdlog::warn("[SkyrimNanite] WPO cutoff shader compile failed ({}); keeping base sway shaders.", j.error);
                m_wpo.failed = true;
                return false;
            }
            HRESULT hr = E_FAIL;
            if (j.kind == WpoKind::CS)
                hr = m_device->CreateComputeShader(j.bytecode->data(), j.bytecode->size(), nullptr, j.dstCs->ReleaseAndGetAddressOf());
            else if (j.kind == WpoKind::VS)
                hr = m_device->CreateVertexShader(j.bytecode->data(), j.bytecode->size(), nullptr, j.dstVs->ReleaseAndGetAddressOf());
            else
                hr = m_device->CreatePixelShader(j.bytecode->data(), j.bytecode->size(), nullptr, j.dstPs->ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                spdlog::warn("[SkyrimNanite] WPO cutoff shader create failed ({} hr=0x{:08X}); keeping base sway shaders.",
                    j.entry, static_cast<unsigned>(hr));
                m_wpo.failed = true;
                return false;
            }
        }
        if (wantBase) m_wpo.baseReady = true;
        if (wantSw) m_wpo.swReady = true;
        if (wantSwMasked) m_wpo.swMaskedReady = true;
        if (wantUnified) m_wpo.unifiedVisReady = true;

        if (wantPacked) {
            m_wpo.swPackedProbed = true;
            m_wpo.csSwPacked = TryCreatePackedRaster(m_device.Get(), m_shaderDir, false, true);
            if (!m_wpo.csSwPacked) {
                spdlog::warn("[SkyrimNanite] Packed NVAPI WPO cutoff shader unavailable; falling back to portable SM5 2-pass SW raster.");
            }
        }
        if (wantPackedMasked) {
            m_wpo.swPackedMaskedProbed = true;
            m_wpo.csSwPackedMasked = TryCreatePackedRaster(m_device.Get(), m_shaderDir, true, true);
            if (!m_wpo.csSwPackedMasked) {
                spdlog::warn("[SkyrimNanite] Packed NVAPI masked WPO cutoff shader unavailable; falling back to portable SM5 2-pass SW raster.");
            }
        }
        return true;
    }

    bool D3D11NaniteRenderer::EnsureSoftwareRaster(bool forceSm5, bool masked)
    {
        // The SW queue has two slots per unit of survivor capacity. Its indices
        // must fit above the low byte of the visibility ID, including
        // the empty-pixel sentinel. Allocation failure keeps all work on HW.
        if (m_config.survivorCapacity > (1u << 23)) return false;
        if (!m_swSurvivors.uav && !CreateStructuredBuffer(m_swSurvivors, 8u, 2u * m_config.survivorCapacity, nullptr, true, nullptr))
            return false;
        if (!forceSm5 && m_allowSyncSwRasterCompile) {
            if (!m_nvapiProbed) {
                m_nvapiProbed = true;
                m_csSwPacked = TryCreatePackedRaster(m_device.Get(), m_shaderDir, false);
            }
            if (masked && m_csSwPacked && !m_csSwPackedMasked && !m_nvapiMaskedProbed) {
                m_nvapiMaskedProbed = true;
                m_csSwPackedMasked = TryCreatePackedRaster(m_device.Get(), m_shaderDir, true);
            }
        }
        const UINT pixels = m_width * m_height;
        const bool havePacked = masked ? (m_csSwPacked != nullptr && m_csSwPackedMasked != nullptr)
                                       : (m_csSwPacked != nullptr);
        m_packedRaster = !forceSm5 && havePacked;
        if (m_packedRaster) {
            if (m_visPacked.uav || CreateRawBuffer(m_visPacked, pixels * 8u, true, true, false, nullptr)) {
                if (m_visPayload.uav) {
                    m_visDepth = {};
                    m_visPayload = {};
                }
                return true;
            }
            m_visPacked = {};
            m_csSwPacked.Reset();
            m_csSwPackedMasked.Reset();
            m_packedRaster = false;
        }
        if (m_visPayload.uav) return true;
        m_visPacked = {};
        if (CreateStructuredBuffer(m_visDepth, 4u, pixels, nullptr, true, nullptr) &&
            CreateStructuredBuffer(m_visPayload, 4u, pixels, nullptr, true, nullptr)) return true;
        m_swSurvivors = {};
        m_visDepth = {};
        m_visPayload = {};
        return false;
    }

    void D3D11NaniteRenderer::EmitCoveredIndices(bool frontCCW)
    {
        // Draw counts are UAV outputs here. Issue the dispatch from the
        // separate, read-only work-state buffer to avoid an indirect/UAV alias.
        SetDispatchConstants(1u, { UINT(frontCCW) });
        ID3D11Buffer* constants[] = { m_frameCb.Get(), m_dispatchCb.Get() };
        ID3D11ShaderResourceView* inputs[] = {
            m_clusterScratch.srv.Get(), m_clusters.srv.Get(), m_vertices.srv.Get(), m_triangles.srv.Get(),
            m_instances.srv.Get(), nullptr, m_workState.srv.Get()
        };
        ID3D11UnorderedAccessView* outputs[] = { m_visibleTris.uav.Get(), m_indirectArgs.uav.Get() };
        m_context->CSSetConstantBuffers(0, 2, constants);
        m_context->CSSetShaderResources(0, 7, inputs);
        m_context->CSSetUnorderedAccessViews(0, 2, outputs, nullptr);
        m_context->CSSetShader(m_wpoCutoffActive ? m_wpo.csEmitCovered.Get() : m_csEmitCovered.Get(), nullptr, 0);
        m_context->DispatchIndirect(m_workState.buffer.Get(), ws::kCoverageArgs);
        ++m_dispatchesLastFrame;
        UnbindCompute();
    }

    void D3D11NaniteRenderer::RasterSoftware(const PassTargets& t, bool payload)
    {
        const UINT matOpts = (t.composite && t.composite->finerNeedles) ? 8u : 0u;
        SetDispatchConstants(1u, { UINT(t.frontCCW), UINT(t.sceneDepth != nullptr),
            std::bit_cast<UINT>(t.sceneDepthScale), std::bit_cast<UINT>(t.sceneDepthOffset), UINT(m_packedRaster), matOpts });
        ID3D11Buffer* constants[] = { m_frameCb.Get(), m_dispatchCb.Get() };
        ID3D11ShaderResourceView* inputs[12] = {
            m_swSurvivors.srv.Get(), m_clusters.srv.Get(), m_vertices.srv.Get(), m_triangles.srv.Get(),
            m_instances.srv.Get(), m_materials.srv.Get(), m_workState.srv.Get(),
            payload ? m_visDepth.srv.Get() : nullptr, (payload || m_packedRaster) ? t.sceneDepth : nullptr,
            nullptr,
            m_softwareRasterMasked ? (m_diffuseAtlasSrv ? m_diffuseAtlasSrv.Get() : m_fallbackAtlasSrv.Get()) : nullptr,
            m_softwareRasterMasked ? (m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_fallbackAtlasSrv.Get()) : nullptr
        };
        auto* output = m_packedRaster ? m_visPacked.uav.Get() : payload ? m_visPayload.uav.Get() : m_visDepth.uav.Get();
        m_context->CSSetConstantBuffers(0, 2, constants);
        m_context->CSSetShaderResources(0, m_softwareRasterMasked ? 12u : 9u, inputs);
        m_context->CSSetUnorderedAccessViews(0, 1, &output, nullptr);

        // Pass A: opaque SW survivors ALWAYS stay on the lean opaque shader (1-pass NVAPI or 2-pass SM5).
        auto* opaqueCs = m_packedRaster
            ? (m_wpoCutoffActive ? m_wpo.csSwPacked.Get() : m_csSwPacked.Get())
            : payload
                ? (m_wpoCutoffActive ? m_wpo.csSwPayload.Get() : m_csSwPayload.Get())
                : (m_wpoCutoffActive ? m_wpo.csSwDepth.Get() : m_csSwDepth.Get());
        m_context->CSSetShader(opaqueCs, nullptr, 0);
        m_context->DispatchIndirect(m_indirectArgs.buffer.Get(), args::kSwDepth);
        ++m_dispatchesLastFrame;

        // Pass B: masked/foliage SW survivors write into the same visibility buffer (m_visPacked or m_visDepth/Payload)
        // using the upper half of SwSurvivors[SurvivorCapacity .. 2*SurvivorCapacity - 1].
        if (m_softwareRasterMasked) {
            // Read back m_opaqueSamplers[0] through PS slot 0 so any upscaler mip-bias hook
            // applied on PSSetSamplers also reaches compute alpha testing.
            ComPtr<ID3D11SamplerState> effectiveAniso0;
            if (m_opaqueSamplers[0]) {
                ID3D11SamplerState* nullPsSampler = nullptr;
                m_context->PSSetSamplers(0, 1, m_opaqueSamplers[0].GetAddressOf());
                m_context->PSGetSamplers(0, 1, &effectiveAniso0);
                m_context->PSSetSamplers(0, 1, &nullPsSampler);
            }
            ID3D11SamplerState* baseAniso = effectiveAniso0 ? effectiveAniso0.Get()
                : (m_opaqueSamplers[0] ? m_opaqueSamplers[0].Get() : m_samplerLinearWrap.Get());
            ID3D11SamplerState* alphaSingle = (m_opaqueDetail > 0u) ? baseAniso : m_samplerLinearWrap.Get();
            ID3D11SamplerState* samplers[3] = { m_samplerLinearWrap.Get(), alphaSingle, baseAniso };
            m_context->CSSetSamplers(0, 3, samplers);

            auto* maskedCs = m_packedRaster
                ? (m_wpoCutoffActive ? m_wpo.csSwPackedMasked.Get() : m_csSwPackedMasked.Get())
                : payload
                    ? (m_wpoCutoffActive ? m_wpo.csSwPayloadMasked.Get() : m_csSwPayloadMasked.Get())
                    : (m_wpoCutoffActive ? m_wpo.csSwDepthMasked.Get() : m_csSwDepthMasked.Get());
            m_context->CSSetShader(maskedCs, nullptr, 0);
            m_context->DispatchIndirect(m_workState.buffer.Get(), ws::kSwMaskedArgs);
            ++m_dispatchesLastFrame;
        }
        UnbindCompute();
        if (m_softwareRasterMasked) {
            ID3D11SamplerState* nullSamplers[3] = {};
            m_context->CSSetSamplers(0, 3, nullSamplers);
        }
    }

    void D3D11NaniteRenderer::ResolveSoftware(const PassTargets& t)
    {
        // The resolve can be the first draw of the frame. Bind the same
        // viewport, material options and textures as an opaque HW bucket.
        const bool inspect = t.inspect != DebugMode::Lit;
        m_context->RSSetViewports(1, &t.viewport);
        m_context->OMSetBlendState(m_bsOpaque.Get(), nullptr, 0xFFFFFFFFu);
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->OMSetRenderTargets(t.rtvCount + UINT(inspect), t.rtvs, t.dsv);
        m_context->OMSetDepthStencilState(t.depthState, 0);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        const int resolveMode = t.material ? 2 : t.gbuffer ? 1 : 0;
        const bool useStreamMat = m_streamedMaterialsActive && !inspect &&
            (!m_softwareRasterMasked || m_psStreamVisResolveMasked[resolveMode] != nullptr);
        m_context->PSSetShader(m_softwareRasterMasked
                               ? (inspect ? (m_wpoCutoffActive ? m_wpo.psInspectResolveMasked[t.material].Get() : m_psInspectResolveMasked[t.material].Get())
                                          : useStreamMat ? (m_wpoCutoffActive ? m_wpo.psStreamVisResolveMasked[resolveMode].Get() : m_psStreamVisResolveMasked[resolveMode].Get())
                                                         : (m_wpoCutoffActive ? m_wpo.psVisResolveMasked[resolveMode].Get() : m_psVisResolveMasked[resolveMode].Get()))
                               : (inspect ? (m_wpoCutoffActive ? m_wpo.psInspectResolve[t.material].Get() : m_psInspectResolve[t.material].Get())
                                          : useStreamMat ? (m_wpoCutoffActive ? m_wpo.psStreamVisResolve[resolveMode].Get() : m_psStreamVisResolve[resolveMode].Get())
                                                         : (m_wpoCutoffActive ? m_wpo.psVisResolve[resolveMode].Get() : m_psVisResolve[resolveMode].Get())), nullptr, 0);
        ID3D11ShaderResourceView* geometry[] = { m_swSurvivors.srv.Get(), m_clusters.srv.Get(),
            m_vertices.srv.Get(), m_triangles.srv.Get(), m_instances.srv.Get() };
        ID3D11ShaderResourceView* visibility[] = { m_materials.srv.Get(), m_cellMask.srv.Get(),
            m_instanceBounds.srv.Get(), m_visDepth.srv.Get(), m_visPayload.srv.Get(), m_visPacked.srv.Get() };
        m_context->PSSetShaderResources(0, 5, geometry);
        m_context->PSSetShaderResources(16, 6, visibility);
        if (useStreamMat)
            m_materialStream->BindPixelResources(m_context.Get());
        auto* detailed = BindObjectTextures();
        auto* sampler = detailed ? detailed : m_samplerLinearWrap.Get();
        m_context->PSSetSamplers(0, 1, &sampler);
        if (m_softwareRasterMasked) {
            // Reuse the effective sampler read back from PS slot 2 (bound by BindObjectTextures from m_opaqueSamplers[0])
            // so upscaler mip bias matches compute alpha testing and HW alpha draws.
            ComPtr<ID3D11SamplerState> effectiveLeaf;
            if (m_opaqueDetail > 0u) m_context->PSGetSamplers(2, 1, &effectiveLeaf);
            ID3D11SamplerState* alphaSingle = (m_opaqueDetail > 0u)
                ? (effectiveLeaf ? effectiveLeaf.Get() : (m_opaqueSamplers[0] ? m_opaqueSamplers[0].Get() : m_samplerLinearWrap.Get()))
                : m_samplerLinearWrap.Get();
            m_context->PSSetSamplers(1, 1, m_samplerLinearWrap.GetAddressOf());
            m_context->PSSetSamplers(3, 1, &alphaSingle);
        }
        UpdateDrawConstants(t, 0u, 1u, detailed != nullptr);
        ID3D11Buffer* cb[] = { m_frameCb.Get(), m_dispatchCb.Get(), m_drawCb.Get(), m_emittanceCb.Get() };
        m_context->PSSetConstantBuffers(0, 4, cb);
        m_context->Draw(3, 0);
        if (useStreamMat)
            m_materialStream->UnbindPixelResources(m_context.Get());
        if (m_softwareRasterMasked) {
            ID3D11SamplerState* nullSampler = nullptr;
            m_context->PSSetSamplers(1, 1, &nullSampler);
            m_context->PSSetSamplers(3, 1, &nullSampler);
        }
        ID3D11ShaderResourceView* none[13]{};
        m_context->PSSetShaderResources(0, 5, none);
        m_context->PSSetShaderResources(9, 13, none);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
    }

    void D3D11NaniteRenderer::ReleaseUnifiedVisResources()
    {
        m_unifiedVisIdSrv.Reset();
        m_unifiedVisIdRtv.Reset();
        m_unifiedVisIdTex.Reset();
        m_visTileLists = {};
        m_visTileCounts = {};
        m_visTileDrawArgs = {};
        m_visTileCountsStaging.Reset();
        m_visMaxTiles = 0;
        m_vsVisWrite.Reset();
        m_psVisWrite.Reset();
        m_psVisMerge.Reset();
        m_csVisTileClassify.Reset();
        m_csVisTileBuildArgs.Reset();
        m_vsVisTile.Reset();
        for (auto& row : m_psVisBinResolve)
            for (auto& ps : row) ps.Reset();
        for (auto& row : m_psVisBinInspect)
            for (auto& ps : row) ps.Reset();
        m_unifiedVisShadersCompiled = false;
        m_unifiedVisBuffer = false;
        m_unifiedVisStats = {};
    }

    bool D3D11NaniteRenderer::EnsureMaterialStreamCache()
    {
        if (!m_device || !m_streamedMaterialsShadersCompiled || m_materialStreamInitFailed) {
            return false;
        }
        if (!m_materialStream) {
            m_materialStream = std::make_unique<MaterialStreamCache>();
        }
        if (!m_materialStream->IsReady()) {
            const std::uint64_t poolBytes = std::max<std::uint64_t>(m_config.materialStreamPoolMB, 1u) << 20u;
            const std::uint64_t budgetBytes = std::max<std::uint64_t>(m_config.materialStreamBudgetMBPerFrame, 1u) << 20u;
            std::string err;
            if (!m_materialStream->Initialize(m_device.Get(), poolBytes, budgetBytes, &err)) {
                m_materialStreamInitFailed = true;
                spdlog::error("MaterialStreamCache initialization failed: {}", err);
                return false;
            }
            m_materialStream->SetFallbackDims(m_diffuseAtlasDim, m_normalAtlasDim);
        }
        return true;
    }

    void D3D11NaniteRenderer::SetMaterialStreamCatalog(std::shared_ptr<const PhotoCatalog> catalog, MaterialSourceLoader loader)
    {
        if (!m_config.streamedMaterials) return;
        if (!EnsureMaterialStreamCache()) return;
        m_materialStream->SetCatalog(std::move(catalog), std::move(loader));
    }

    void D3D11NaniteRenderer::ClearMaterialStreamCatalog() noexcept
    {
        if (m_materialStream) m_materialStream->ClearCatalog();
        m_streamedMaterialsActive = false;
    }

    void D3D11NaniteRenderer::SetMaterialStreamingMB(std::uint32_t poolMB, std::uint32_t budgetMBPerFrame) noexcept
    {
        m_config.materialStreamPoolMB = std::max(poolMB, 1u);
        m_config.materialStreamBudgetMBPerFrame = std::max(budgetMBPerFrame, 1u);
        if (m_materialStream) {
            m_materialStream->SetBudgets(static_cast<std::uint64_t>(m_config.materialStreamPoolMB) << 20u,
                                         static_cast<std::uint64_t>(m_config.materialStreamBudgetMBPerFrame) << 20u);
        }
    }

    void D3D11NaniteRenderer::FlushMaterialStreamingSync(std::uint32_t maxIterations)
    {
        if (m_materialStream && m_context) {
            m_materialStream->FlushSync(m_context.Get(), maxIterations);
        }
    }

    MaterialStreamStats D3D11NaniteRenderer::MaterialStreamingStats() const noexcept
    {
        return m_materialStream ? m_materialStream->Stats() : MaterialStreamStats{};
    }

    bool D3D11NaniteRenderer::ValidateMaterialStreamingInvariants(std::string* outReason) const
    {
        if (!m_materialStream) return true;
        return m_materialStream->ValidateInvariants(outReason);
    }

    D3D11NaniteRenderer::BvhCullStats D3D11NaniteRenderer::ReadbackBvhCullStats() const
    {
        BvhCullStats out{};
        if (!UsingGpuBvhCull() || !m_bvhRanLastFrame || !m_context || !m_bvhStats.buffer || !m_bvhStatsStaging) {
            return out;
        }
        m_context->CopyResource(m_bvhStatsStaging.Get(), m_bvhStats.buffer.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_bvhStatsStaging.Get(), 0u, D3D11_MAP_READ, 0u, &mapped)) || !mapped.pData) {
            return out;
        }
        const auto* w = static_cast<const std::uint32_t*>(mapped.pData);
        out.active = true;
        out.rootsEmitted = w[0];
        out.nodesVisited = w[1];
        out.nodesPrunedError = w[2];
        out.nodesPrunedFrustum = w[3];
        out.leavesVisited = w[4];
        out.candidatesEmitted = w[5];
        m_context->Unmap(m_bvhStatsStaging.Get(), 0u);
        return out;
    }

    bool D3D11NaniteRenderer::EnsureUnifiedVisBuffer()
    {
        if (!m_device || !m_width || !m_height || m_config.survivorCapacity > (1u << 23)) {
            return false;
        }
        if (!m_unifiedVisShadersCompiled) {
            return false;
        }
        const std::uint32_t tilesX = (m_width + 7u) / 8u;
        const std::uint32_t tilesY = (m_height + 7u) / 8u;
        const std::uint32_t maxTiles = std::max(tilesX * tilesY, 1u);
        if (!m_unifiedVisIdTex || !m_unifiedVisIdRtv || !m_unifiedVisIdSrv) {
            D3D11_TEXTURE2D_DESC td{};
            td.Width = m_width;
            td.Height = m_height;
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = DXGI_FORMAT_R32_UINT;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(m_device->CreateTexture2D(&td, nullptr, m_unifiedVisIdTex.ReleaseAndGetAddressOf())) ||
                FAILED(m_device->CreateRenderTargetView(m_unifiedVisIdTex.Get(), nullptr, m_unifiedVisIdRtv.ReleaseAndGetAddressOf())) ||
                FAILED(m_device->CreateShaderResourceView(m_unifiedVisIdTex.Get(), nullptr, m_unifiedVisIdSrv.ReleaseAndGetAddressOf()))) {
                m_unifiedVisIdSrv.Reset();
                m_unifiedVisIdRtv.Reset();
                m_unifiedVisIdTex.Reset();
                return false;
            }
        }
        if (!m_visTileLists.uav || m_visMaxTiles != maxTiles) {
            if (!CreateStructuredBuffer(m_visTileLists, 4u, 4u * maxTiles, nullptr, true, nullptr)) {
                m_visTileLists = {};
                m_visMaxTiles = 0;
                return false;
            }
            m_visMaxTiles = maxTiles;
        }
        if (!m_visTileCounts.uav && !CreateRawBuffer(m_visTileCounts, 32u, true, true, false, nullptr)) {
            m_visTileCounts = {};
            return false;
        }
        if (!m_visTileDrawArgs.uav && !CreateRawBuffer(m_visTileDrawArgs, 64u, true, false, true, nullptr)) {
            m_visTileDrawArgs = {};
            return false;
        }
        if (!m_visTileCountsStaging) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = 64u;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(m_device->CreateBuffer(&sd, nullptr, m_visTileCountsStaging.ReleaseAndGetAddressOf()))) {
                return false;
            }
        }
        return true;
    }

    D3D11NaniteRenderer::UnifiedVisStats D3D11NaniteRenderer::ReadbackUnifiedVisStats() const
    {
        UnifiedVisStats out = m_unifiedVisStats;
        if (!out.active || !m_context || !m_visTileCountsStaging || out.phaseCount == 0u) {
            return out;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_visTileCountsStaging.Get(), 0u, D3D11_MAP_READ, 0u, &mapped))) {
            return out;
        }
        const auto* words = static_cast<const std::uint32_t*>(mapped.pData);
        const std::uint32_t phases = std::min(out.phaseCount, 2u);
        for (std::uint32_t p = 0; p < phases; ++p) {
            const auto* slot = words + p * 8u;
            for (int b = 0; b < 4; ++b) out.binTiles[b] += slot[b];
            out.nonEmptyTiles += slot[4];
            out.opaquePixels += slot[5];
            out.swPixels += slot[6];
            out.hwPixels += slot[7];
        }
        m_context->Unmap(m_visTileCountsStaging.Get(), 0u);
        return out;
    }

    void D3D11NaniteRenderer::DrawPhaseOpaqueVisWrite(std::uint32_t phase, const PassTargets& t)
    {
        const std::uint32_t windows = m_config.compactWorkBuffers ? m_config.compactIndexWindows : 1u;
        const std::uint32_t split = m_config.PhysicalTriangleCapacity();
        const bool compact = m_config.compactWorkBuffers;
        ID3D11RasterizerState* bothSides = t.frontCCW ? m_rsCullNoneCCW.Get() : m_rsCullNone.Get();
        ID3D11RasterizerState* cullBack = t.frontCCW ? m_rsCullBackCCW.Get() : m_rsCullBackCW.Get();

        for (std::uint32_t w = 0; w < windows; ++w) {
            if (w > 0u) {
                SetDispatchConstants(phase, { w * split });
                BindCullResources(false);
                m_context->CSSetShader(m_csEmitTriangles.Get(), nullptr, 0);
                m_context->DispatchIndirect(m_indirectArgs.buffer.Get(), args::kSecondIndexWindowEmit + (w - 1u) * 12u);
                ++m_dispatchesLastFrame;
                UnbindCompute();
            }

            m_context->OMSetRenderTargets(1u, m_unifiedVisIdRtv.GetAddressOf(), t.dsv);
            m_context->RSSetViewports(1, &t.viewport);
            m_context->OMSetDepthStencilState(t.depthState, 0);
            const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
            m_context->IASetInputLayout(nullptr);
            m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            m_context->IASetIndexBuffer(m_visibleTris.buffer.Get(), DXGI_FORMAT_R32_UINT, 0);

            ID3D11ShaderResourceView* vsSrvs[6] = {
                m_clusterScratch.srv.Get(), m_clusters.srv.Get(), m_vertices.srv.Get(),
                m_triangles.srv.Get(), m_instances.srv.Get(), m_materials.srv.Get()
            };
            m_context->VSSetShaderResources(0, 6, vsSrvs);
            ID3D11ShaderResourceView* workSrv = m_workState.srv.Get();
            m_context->PSSetShaderResources(0, 1, &workSrv);
            ID3D11Buffer* vsCbs[1] = { m_frameCb.Get() };
            m_context->VSSetConstantBuffers(0, 1, vsCbs);
            SetDispatchConstants(phase, { w * split, (w + 1u) * split, compact ? 1u : 0u });
            ID3D11Buffer* psCbs[2] = { m_dispatchCb.Get(), m_drawCb.Get() };
            m_context->PSSetConstantBuffers(1, 2, psCbs);
            m_context->VSSetShader(m_wpoCutoffActive ? m_wpo.vsVisWrite.Get() : m_vsVisWrite.Get(), nullptr, 0);
            m_context->PSSetShader(m_psVisWrite.Get(), nullptr, 0);

            const std::uint32_t drawTable = compact ? w : (phase - 1u);
            for (std::uint32_t b = 0; b < m_bucketCount; ++b) {
                const std::uint8_t cls = m_bucketClass[b];
                if ((cls & kBucketAlphaTest) != 0u) continue;
                m_context->RSSetState((cls & kBucketDoubleSided) != 0u ? bothSides : cullBack);
                UpdateDrawConstants(t, b, phase, false);
                const UINT record = drawTable * kMaxMaterialBuckets + b;
                m_context->DrawIndexedInstancedIndirect(m_indirectArgs.buffer.Get(), args::kDrawBase + record * 20u);
                ++m_drawCallsLastFrame;
            }

            ID3D11ShaderResourceView* nullVs[6] = {};
            ID3D11ShaderResourceView* nullPs = nullptr;
            m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
            m_context->VSSetShaderResources(0, 6, nullVs);
            m_context->PSSetShaderResources(0, 1, &nullPs);
            m_context->OMSetRenderTargets(0, nullptr, nullptr);
        }
    }

    void D3D11NaniteRenderer::MergeSoftwareToUnifiedVis(const PassTargets& t)
    {
        m_context->OMSetRenderTargets(1u, m_unifiedVisIdRtv.GetAddressOf(), t.dsv);
        m_context->RSSetViewports(1, &t.viewport);
        m_context->OMSetDepthStencilState(t.depthState, 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        m_context->PSSetShader(m_psVisMerge.Get(), nullptr, 0);
        SetDispatchConstants(1u, { UINT(t.frontCCW), 0u, 0u, 0u, UINT(m_packedRaster) });
        ID3D11Buffer* cbs[2] = { m_frameCb.Get(), m_dispatchCb.Get() };
        m_context->PSSetConstantBuffers(0, 2, cbs);
        ID3D11ShaderResourceView* srvs[3] = { m_visDepth.srv.Get(), m_visPayload.srv.Get(), m_visPacked.srv.Get() };
        m_context->PSSetShaderResources(19, 3, srvs);
        m_context->Draw(3, 0);
        ID3D11ShaderResourceView* nullSrvs[3] = {};
        m_context->PSSetShaderResources(19, 3, nullSrvs);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
    }

    void D3D11NaniteRenderer::ResolveUnifiedVisBuffer(std::uint32_t phase, const PassTargets& t, bool hasSw, bool recordStats)
    {
        const UINT zeros[4] = { 0u, 0u, 0u, 0u };
        m_context->ClearUnorderedAccessViewUint(m_visTileCounts.uav.Get(), zeros);
        const std::uint32_t tilesX = (m_viewW + 7u) / 8u;
        const std::uint32_t tilesY = (m_viewH + 7u) / 8u;
        const std::uint32_t maxTiles = m_visMaxTiles;

        auto* detailed = BindObjectTextures();
        auto* sampler = detailed ? detailed : m_samplerLinearWrap.Get();
        m_context->PSSetSamplers(0, 1, &sampler);
        UpdateDrawConstants(t, 0u, phase, detailed != nullptr);

        // 1. Classify 8x8 tiles into 4 exhaustive opaque material bins.
        SetDispatchConstants(phase, { tilesX, tilesY, maxTiles, hasSw ? 1u : 0u });
        ID3D11Buffer* csCbs[3] = { m_frameCb.Get(), m_dispatchCb.Get(), m_drawCb.Get() };
        m_context->CSSetConstantBuffers(0, 3, csCbs);
        ID3D11ShaderResourceView* classifySrvs[6] = {
            m_unifiedVisIdSrv.Get(), m_clusterScratch.srv.Get(), hasSw ? m_swSurvivors.srv.Get() : nullptr,
            m_clusters.srv.Get(), m_instances.srv.Get(), m_materials.srv.Get()
        };
        ID3D11UnorderedAccessView* classifyUavs[2] = { m_visTileLists.uav.Get(), m_visTileCounts.uav.Get() };
        m_context->CSSetShaderResources(0, 6, classifySrvs);
        m_context->CSSetUnorderedAccessViews(0, 2, classifyUavs, nullptr);
        m_context->CSSetShader(m_csVisTileClassify.Get(), nullptr, 0);
        m_context->Dispatch(tilesX, tilesY, 1u);
        ++m_dispatchesLastFrame;
        UnbindCompute();

        if (recordStats && m_visTileCountsStaging && phase >= 1u && phase <= 2u) {
            const D3D11_BOX countsBox{ 0u, 0u, 0u, 32u, 1u, 1u };
            m_context->CopySubresourceRegion(m_visTileCountsStaging.Get(), 0u, (phase - 1u) * 32u, 0u, 0u,
                                             m_visTileCounts.buffer.Get(), 0u, &countsBox);
        }

        // 2. Build 4 DrawInstancedIndirect argument records from bin tile counts.
        ID3D11Buffer* argsCb = m_dispatchCb.Get();
        m_context->CSSetConstantBuffers(1, 1, &argsCb);
        ID3D11ShaderResourceView* countsSrv = m_visTileCounts.srv.Get();
        ID3D11UnorderedAccessView* argsUav = m_visTileDrawArgs.uav.Get();
        m_context->CSSetShaderResources(0, 1, &countsSrv);
        m_context->CSSetUnorderedAccessViews(0, 1, &argsUav, nullptr);
        m_context->CSSetShader(m_csVisTileBuildArgs.Get(), nullptr, 0);
        m_context->Dispatch(1u, 1u, 1u);
        ++m_dispatchesLastFrame;
        UnbindCompute();

        // 3. Per-bin tiled resolve (DSV detached; depth is finalized in m_depthDsv).
        const bool inspect = t.inspect != DebugMode::Lit;
        m_context->OMSetRenderTargets(t.rtvCount + UINT(inspect), t.rtvs, nullptr);
        m_context->RSSetViewports(1, &t.viewport);
        m_context->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsVisTile.Get(), nullptr, 0);
        ID3D11ShaderResourceView* tileListSrv = m_visTileLists.srv.Get();
        m_context->VSSetShaderResources(0, 1, &tileListSrv);
        ID3D11Buffer* cbs[4] = { m_frameCb.Get(), m_dispatchCb.Get(), m_drawCb.Get(), m_emittanceCb.Get() };
        m_context->VSSetConstantBuffers(0, 2, cbs);
        m_context->PSSetConstantBuffers(0, 4, cbs);

        ID3D11ShaderResourceView* geometry[5] = {
            hasSw ? m_swSurvivors.srv.Get() : nullptr, m_clusters.srv.Get(),
            m_vertices.srv.Get(), m_triangles.srv.Get(), m_instances.srv.Get()
        };
        ID3D11ShaderResourceView* visibility[6] = {
            m_materials.srv.Get(), m_cellMask.srv.Get(), m_instanceBounds.srv.Get(),
            m_unifiedVisIdSrv.Get(), m_clusterScratch.srv.Get(), inspect ? t.depthSrv : nullptr
        };
        m_context->PSSetShaderResources(0, 5, geometry);
        m_context->PSSetShaderResources(16, 6, visibility);

        const bool useStreamMat = m_streamedMaterialsActive && !inspect;
        if (useStreamMat)
            m_materialStream->BindPixelResources(m_context.Get());
        const int resolveMode = t.material ? 2 : (t.gbuffer ? 1 : 0);
        for (std::uint32_t b = 0; b < 4u; ++b) {
            SetDispatchConstants(phase, { UINT(t.frontCCW), b, maxTiles });
            m_context->PSSetShader(inspect ? (m_wpoCutoffActive ? m_wpo.psVisBinInspect[b][t.material ? 1 : 0].Get() : m_psVisBinInspect[b][t.material ? 1 : 0].Get())
                                           : (useStreamMat ? (m_wpoCutoffActive ? m_wpo.psStreamVisBinResolve[b][resolveMode].Get() : m_psStreamVisBinResolve[b][resolveMode].Get())
                                                           : (m_wpoCutoffActive ? m_wpo.psVisBinResolve[b][resolveMode].Get() : m_psVisBinResolve[b][resolveMode].Get())), nullptr, 0);
            m_context->DrawInstancedIndirect(m_visTileDrawArgs.buffer.Get(), b * 16u);
            ++m_drawCallsLastFrame;
        }

        // Preserve frame-level PS t5..t8 (SurfaceMask0/1, DistantSun, LampGrid).
        if (useStreamMat) m_materialStream->UnbindPixelResources(m_context.Get());
        ID3D11ShaderResourceView* nullVs = nullptr;
        ID3D11ShaderResourceView* none[13]{};
        m_context->VSSetShaderResources(0, 1, &nullVs);
        m_context->PSSetShaderResources(0, 5, none);
        m_context->PSSetShaderResources(9, 13, none);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);

        if (recordStats) {
            m_unifiedVisStats.active = true;
            m_unifiedVisStats.totalTiles = tilesX * tilesY;
            m_unifiedVisStats.phaseCount = phase;
        }
    }

    void D3D11NaniteRenderer::BuildHiZ(const PassTargets& targets)
    {
        const bool reverseZ = targets.reverseZ;
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        ID3D11Buffer* cb = m_dispatchCb.Get();
        m_context->CSSetConstantBuffers(1, 1, &cb);
        std::uint32_t srcW = m_viewW, srcH = m_viewH;
        for (std::uint32_t level = 0; level < m_frame.hizMipCount;) {
            const UINT dstW = std::max(1u, srcW / 2u), dstH = std::max(1u, srcH / 2u);
            // A 2x2 fold fits in one group unless an odd trailing texel
            // straddles a group boundary. Use a single level for odd axes.
            const bool pair = level + 1u < m_frame.hizMipCount && ((dstW | dstH) & 1u) == 0u;
            const bool scene = level == 0u && targets.sceneDepth;
            const UINT flags = (scene ? 1u : 0u) | (reverseZ ? 8u : 0u);
            const UINT corner = level ? 0u : UINT(targets.viewport.TopLeftX) | UINT(targets.viewport.TopLeftY) << 16u;
            SetDispatchConstants(flags, { srcW, srcH, dstW, dstH, corner,
                std::bit_cast<UINT>(targets.sceneDepthScale), std::bit_cast<UINT>(targets.sceneDepthOffset) });
            m_context->CSSetShader(pair ? m_csHiZPair.Get() : m_csHiZReduce.Get(), nullptr, 0);
            // Replace both UAV slots before reading the preceding level.
            ID3D11UnorderedAccessView* outputs[] = { Hiz().mipUavs[level].Get(),
                                                    pair ? Hiz().mipUavs[level + 1u].Get() : nullptr };
            m_context->CSSetUnorderedAccessViews(0, 2, outputs, nullptr);
            ID3D11ShaderResourceView* inputs[] = { level ? Hiz().mipSrvs[level - 1u].Get() : targets.depthSrv,
                                                  scene ? targets.sceneDepth : nullptr };
            m_context->CSSetShaderResources(0, 2, inputs);
            m_context->Dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1);
            ++m_dispatchesLastFrame;
            srcW = pair ? dstW / 2u : dstW;
            srcH = pair ? dstH / 2u : dstH;
            level += pair ? 2u : 1u;
        }
        ID3D11ShaderResourceView* nullSrvs[2]{};
        ID3D11UnorderedAccessView* nullUavs[2]{};
        m_context->CSSetShaderResources(0, 2, nullSrvs);
        m_context->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
        m_context->CSSetShader(nullptr, nullptr, 0);
    }

    bool D3D11NaniteRenderer::ExecutePasses(const RenderSettings& settings, const PassTargets& targets, bool useHiZ, bool updateHistory,
        bool drawGrass)
    {
        CollectQueryResults(false);
        const std::uint32_t slotIndex = static_cast<std::uint32_t>(m_frameIndex % kQueryRingSize);
        QuerySlot& slot = m_querySlots[slotIndex];
        // Several passes can share a single Present. If a query is still in
        // flight when the ring wraps, skip telemetry only. Waiting here
        // could depend on a later submission by Skyrim.
        const bool record = m_config.CanRecord(slot.pending);
        const bool externalMain = m_external && updateHistory;
        const bool safetyOnly = !record && externalMain;
        if (record && slot.pending) {
            ResolveSlot(slot, true);
        }

        m_drawCallsLastFrame = 0;
        m_dispatchesLastFrame = 0;
        // Culling and the depth pyramid must agree about sample locations. A fractional
        // viewport cannot use the integer projection of the private target.
        const auto& vp = targets.viewport;
        const auto whole = [](float corner, float size, std::uint32_t limit) {
            return corner >= 0.f && corner == std::floor(corner) && corner + size <= float(limit);
        };
        const bool pixelView = targets.depthSrv && targets.depthSrv == m_depthSrv.Get() &&
            whole(vp.TopLeftX, vp.Width, m_width) && whole(vp.TopLeftY, vp.Height, m_height) && vp.Width == float(m_viewW) &&
            vp.Height == float(m_viewH) && vp.MinDepth == 0 && vp.MaxDepth == 1;
        const bool privateView = pixelView && vp.TopLeftX == 0 && vp.TopLeftY == 0;
        useHiZ = useHiZ && pixelView;
        // Only these three inspection palettes have a visibility-buffer counterpart.
        const auto mode = targets.inspect == DebugMode::Lit ? settings.debugMode : targets.inspect;
        const bool requested = settings.softwareRaster && targets.reverseZ && privateView && !m_frame.enableClipPlane &&
            (mode == DebugMode::Lit || mode == DebugMode::Raster || mode == DebugMode::Triangles || mode == DebugMode::ClusterId) &&
            !(targets.composite && targets.composite->fullGeometry) && m_sceneCommitted && m_instanceCount;
        // A sparse queue has too little work to amortize a full-resolution
        // visibility clear and resolve. A completed earlier frame predicts
        // the cost, never coverage or residency. No readback or wait here.
        // Debug overlays keep per-pixel triangle identities.
        const auto& prior = m_external ? m_latestMainStats : m_latestStats;
        const auto micros = prior.raw[kStatSoftwareClusters];
        // Live views can start with the existing index buffer while the
        // first GPU counters are in flight. Tools exercise visibility first.
        const bool haveDensity = prior.valid && prior.classifiedForRaster && prior.DrawnClusters();
        const bool sparse = haveDensity ?
            micros * 4u < prior.DrawnClusters() * 3u && prior.VisibleTriangles() <= m_config.PhysicalTriangleCapacity() :
            m_config.nonblockingReadback;
        const bool unifiedRequested = settings.unifiedVisBuffer && m_config.unifiedVisBuffer &&
            m_config.indexedObjects && targets.reverseZ && privateView && !m_frame.enableClipPlane &&
            (mode == DebugMode::Lit || mode == DebugMode::Raster || mode == DebugMode::ClusterId) &&
            !(targets.composite && targets.composite->fullGeometry) && !targets.photoDepthOnly &&
            m_sceneCommitted && m_instanceCount;
        m_unifiedVisBuffer = unifiedRequested && EnsureUnifiedVisBuffer();
        if (updateHistory) {
            m_unifiedVisStats = {};
        }
        const bool streamMatRequested = settings.streamedMaterials && m_config.streamedMaterials &&
            updateHistory && !targets.photoDepthOnly && !(targets.composite && targets.composite->fullGeometry) &&
            !m_frame.enableClipPlane && mode == DebugMode::Lit && m_sceneCommitted && m_instanceCount;
        m_streamedMaterialsActive = streamMatRequested && EnsureMaterialStreamCache() && m_materialStream->HasCatalog();
        m_gpuBvhActiveThisFrame = UsingGpuBvhCull() && settings.gpuBvhCull;
        m_gpuBvhMinClustersActive = m_gpuBvhActiveThisFrame
            ? std::max(m_config.gpuBvhMinClusters, settings.gpuBvhMinClusters) : 0u;
        const bool wantMasked = requested && settings.softwareRasterMasked && !m_unifiedVisBuffer;
        const bool maskedReady = wantMasked && EnsureSoftwareMaskedRaster();
        m_indexedCoverage = !m_unifiedVisBuffer && requested && !maskedReady && !m_config.visibilityOnly && m_config.indexedObjects &&
            mode == DebugMode::Lit && sparse;
        const bool wantWpoCutoff = (m_frame.treeWind.z > 0.0f && m_frame.treeSwayDisableDist > 1e-3f &&
                                    m_sceneCommitted && m_instanceCount > 0u);
        const bool wpoPackedUnavailable = wantWpoCutoff && !m_wpo.failed &&
            ((m_wpo.swPackedProbed && !m_wpo.csSwPacked) ||
             (maskedReady && m_wpo.swPackedMaskedProbed && !m_wpo.csSwPackedMasked));
        const bool forceSm5Now = settings.forceSm5Raster || wpoPackedUnavailable;
        m_softwareRaster = m_indexedCoverage || (requested && EnsureSoftwareRaster(forceSm5Now, maskedReady));
        m_softwareRasterMasked = m_softwareRaster && !m_indexedCoverage && maskedReady;
        const bool needPackedWpo = m_softwareRaster && !m_indexedCoverage && m_packedRaster;
        const bool needPackedMaskedWpo = needPackedWpo && m_softwareRasterMasked;
        m_wpoCutoffActive = wantWpoCutoff &&
            EnsureWpoCutoffShaders(m_softwareRaster, m_softwareRasterMasked, needPackedWpo, needPackedMaskedWpo, m_unifiedVisBuffer);
        if (m_wpoCutoffActive && ((needPackedWpo && !m_wpo.csSwPacked) || (needPackedMaskedWpo && !m_wpo.csSwPackedMasked))) {
            // First-frame packed NVAPI WPO probe failed: fall back cleanly to portable SM5 2-pass (later frames take forceSm5Now directly).
            if (!EnsureSoftwareRaster(true, m_softwareRasterMasked)) {
                m_softwareRaster = false;
                m_softwareRasterMasked = false;
                m_wpoCutoffActive = false;
            }
        }
        // With no history, initialize the first cull from this frame's
        // validated native depth and the cleared private DSV. prevViewProj
        // is the current matrix in this case. Private startup draws never
        // borrow scene depth because it still includes native distant LOD.
        const bool originals = targets.composite && targets.composite->fullGeometry && FullGeometryBatches();
        if (originals) useHiZ = false; // each batch contributes to the same untouched private depth
        const bool sceneSeed = useHiZ && !Hiz().valid && targets.sceneDepth;
        auto cullSettings = settings;
        // The live palette has its own constant. Only unique corners require a
        // different index stream, and both use the lit foliage cut of Triangles.
        if (targets.inspect == DebugMode::Wireframe || targets.inspect == DebugMode::Triangles)
            cullSettings.debugMode = DebugMode::Triangles;
        if (originals) cullSettings.enableBackfaceCone = false;
        const bool refreshSun = PrepareDistantSun(targets.composite);
        FinalizeFrameConstants(cullSettings, targets.reverseZ, useHiZ, sceneSeed);
        m_lastFrontCCW = targets.frontCCW;
        const bool timestamps = record && m_config.enableTimestamps;
        const bool profile = timestamps && m_config.profileRaster && !m_external && m_softwareRaster;
        auto rasterStamp = [&](RasterStamp i) {
            if (profile) m_context->End(slot.rasterStamps[i].Get());
        };
        auto stamp = [&](std::size_t i) {
            if (timestamps) {
                m_context->End(slot.stamps[i].Get());
            }
        };

        if (timestamps) {
            m_context->Begin(slot.disjoint.Get());
        }
        const bool measureTerrain = m_virtualTerrain && timestamps && updateHistory && !m_prewarm.active &&
            m_virtualTerrain->BeginSample(m_frameIndex);
        stamp(0);

        if (refreshSun) DrawDistantSun();
        // Allocate main/reflection/prewarm/world-map pass epoch strictly AFTER DrawDistantSun finishes so
        // passEpoch > sunEpoch (preventing unsigned age underflow in LRU eviction; docs/SNAN_V2_FORMAT.md §4.3).
        if (m_stream.compressedVramPool) {
            m_decodedCache.activePassEpoch = AllocateDecodedCacheEpoch();
        }
        // Stays bound through land and grass.
        ID3D11ShaderResourceView* lightMap = m_frame.hasDistantSun ? m_distantSun.srv.Get() : nullptr;
        m_context->PSSetShaderResources(7, 1, &lightMap);
        if (SurfaceMasksActive()) {
            ID3D11ShaderResourceView* masks[]{m_specular.Get(), m_specularOverflow.Get()};
            m_context->PSSetShaderResources(5, 2, masks);
        }
        if (StaticLightsActive()) m_context->PSSetShaderResources(8, 1, m_lampGrid.GetAddressOf());

        const UINT zeros[4] = { 0, 0, 0, 0 };
        m_context->ClearUnorderedAccessViewUint(m_workState.uav.Get(), zeros);
        auto clearStats = [&] {
            m_context->ClearUnorderedAccessViewUint(m_stats.uav.Get(), zeros);
            if (safetyOnly && m_skippedMain[1].pending) {
                // Cull writes this word exclusively with InterlockedOr. Seed
                // it with the unresolved tail before folding in another view.
                constexpr UINT offset = kStatOverflowFlags * 4u;
                const D3D11_BOX flags{offset, 0, 0, offset + 4u, 1, 1};
                m_context->CopySubresourceRegion(m_stats.buffer.Get(), 0, offset, 0, 0,
                                                 m_skippedMain[1].statsStaging.Get(), 0, &flags);
            }
        };
        clearStats();
        m_context->ClearUnorderedAccessViewUint(m_indirectArgs.uav.Get(), zeros);

        auto clearVisibility = [&] {
            if (m_packedRaster) {
                m_context->ClearUnorderedAccessViewUint(m_visPacked.uav.Get(), zeros);
            } else {
                m_context->ClearUnorderedAccessViewUint(m_visDepth.uav.Get(), zeros);
                m_context->ClearUnorderedAccessViewUint(m_visPayload.uav.Get(), zeros);
            }
        };
        if (m_softwareRaster && !m_indexedCoverage) {
            rasterStamp(ClearBegin);
            clearVisibility();
            rasterStamp(ClearEnd);
        }
        const bool haveScene = m_sceneCommitted && m_instanceCount > 0;
        const bool runPhase2 = haveScene && useHiZ && m_frame.prevHiZValid != 0u;

        if (originals) {
            // A survey needs all opaque batches before it can test visibility.
            // This private depth pass never clips a leaf or touches game MRTs.
            const auto* photo = targets.composite->photoTextures;
            if (photo && photo->survey && photo->opaqueDSV) {
                auto depth = targets;
                depth.photoDepthOnly = true;
                depth.rtvCount = 0;
                depth.dsv = photo->opaqueDSV.Get();
                for (const auto& batch : m_originalBatches) {
                    if (m_stream.compressedVramPool) {
                        m_decodedCache.activePassEpoch = AllocateDecodedCacheEpoch();
                    }
                    RunCullPhase(1u, &batch);
                    DrawPhase(1u, settings, depth);
                    m_context->ClearUnorderedAccessViewUint(m_workState.uav.Get(), zeros);
                    m_context->ClearUnorderedAccessViewUint(m_indirectArgs.uav.Get(), zeros);
                }
                if (m_stream.compressedVramPool && m_decodedCache.surveyOverflowScratch) {
                    constexpr UINT ovOff = kStatOverflowFlags * 4u;
                    const D3D11_BOX ovBox{ ovOff, 0, 0, ovOff + 4u, 1, 1 };
                    m_context->CopySubresourceRegion(m_decodedCache.surveyOverflowScratch.Get(), 0, 0, 0, 0,
                                                     m_stats.buffer.Get(), 0, &ovBox);
                }
                clearStats();
                if (m_stream.compressedVramPool && m_decodedCache.surveyOverflowScratch) {
                    constexpr UINT ovOff = kStatOverflowFlags * 4u;
                    const D3D11_BOX srcBox{ 0, 0, 0, 4u, 1, 1 };
                    m_context->CopySubresourceRegion(m_stats.buffer.Get(), 0, ovOff, 0, 0,
                                                     m_decodedCache.surveyOverflowScratch.Get(), 0, &srcBox);
                }
            }
            // Only the indirect work queues are batch-local. Keep statistics,
            // color, normals and depth for the whole frame. Composite and do
            // the deferred water/fog work exactly once, as in the normal pass.
            for (const auto& batch : m_originalBatches) {
                if (m_stream.compressedVramPool) {
                    m_decodedCache.activePassEpoch = AllocateDecodedCacheEpoch();
                }
                if (batch.first) {
                    m_context->ClearUnorderedAccessViewUint(m_workState.uav.Get(), zeros);
                    m_context->ClearUnorderedAccessViewUint(m_indirectArgs.uav.Get(), zeros);
                }
                RunCullPhase(1u, &batch);
                DrawPhase(1u, settings, targets);
            }
        } else if (haveScene) {
            if (sceneSeed)
                BuildHiZ(targets);
            RunCullPhase(1u);
        }
        stamp(1);
        if (haveScene && !originals) {
            if (m_streamedMaterialsActive && updateHistory) {
                m_materialStream->BeginFrame(m_context.Get(), m_frameIndex, m_config.nonblockingReadback);
            }
            if (m_unifiedVisBuffer) {
                const FLOAT zerosF[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                m_context->ClearRenderTargetView(m_unifiedVisIdRtv.Get(), zerosF);
                if (m_softwareRaster) {
                    RasterSoftware(targets, false);
                    rasterStamp(RasterEnd);
                    if (!m_packedRaster) {
                        RasterSoftware(targets, true);
                        rasterStamp(ReplayEnd);
                    }
                    MergeSoftwareToUnifiedVis(targets);
                }
                DrawPhaseOpaqueVisWrite(1u, targets);
                ResolveUnifiedVisBuffer(1u, targets, m_softwareRaster, updateHistory);
                rasterStamp(ResolveEnd);
                DrawPhase(1u, settings, targets, true);
            } else {
                if (m_indexedCoverage) {
                    EmitCoveredIndices(targets.frontCCW);
                    rasterStamp(RasterEnd);
                } else if (m_softwareRaster) {
                    // Commit SW winners to the private D32 before HW opaque
                    // and cutout draws. Both paths now seed one depth pyramid.
                    RasterSoftware(targets, false);
                    rasterStamp(RasterEnd);
                    if (!m_packedRaster) {
                        RasterSoftware(targets, true);
                        rasterStamp(ReplayEnd);
                    }
                    ResolveSoftware(targets);
                    rasterStamp(ResolveEnd);
                }
                DrawPhase(1u, settings, targets);
            }
        }
        const auto terrainPhase = [&](bool rescue) {
            if (measureTerrain) m_virtualTerrain->BeginPhase(m_context.Get(), rescue);
            const bool drawn = m_virtualTerrain->Draw(m_context.Get(), rescue, Hiz().srvAll.Get(), targets.rtvs,
                    targets.rtvCount, targets.dsv, targets.depthState, targets.viewport, m_frameCb.Get(),
                    m_frame, m_terrainBinding);
            if (measureTerrain) m_virtualTerrain->EndPhase(drawn);
            if (!drawn) return false;
            ++m_drawCallsLastFrame;
            if (!rescue && m_virtualTerrain->DrewStitches()) ++m_drawCallsLastFrame;
            ++m_dispatchesLastFrame;
            return true;
        };
        const auto* terrainView = targets.composite;
        const bool terrainDrawn = m_virtualTerrain && targets.reverseZ &&
            (!m_external || (terrainView && terrainView->virtualTerrainGrid && !terrainView->isWaterReflection &&
                            !terrainView->parentLod && !terrainView->fullGeometry && settings.debugMode == DebugMode::Lit)) &&
            terrainPhase(false);
        stamp(2);
        if (useHiZ) {
            BuildHiZ(targets);
        }
        stamp(3);
        if (runPhase2) {
            RunCullPhase(2u);
        }
        stamp(4);
        if (runPhase2) {
            if (m_unifiedVisBuffer) {
                const FLOAT zerosF[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                m_context->ClearRenderTargetView(m_unifiedVisIdRtv.Get(), zerosF);
                DrawPhaseOpaqueVisWrite(2u, targets);
                ResolveUnifiedVisBuffer(2u, targets, false, updateHistory);
                DrawPhase(2u, settings, targets, true);
            } else {
                // The small set of disocclusion rescues uses the normal HW
                // buckets, with no second software dispatch or replay.
                DrawPhase(2u, settings, targets);
            }
        }
        const bool terrainComplete = terrainDrawn && (!m_frame.prevHiZValid || terrainPhase(true));
        if (haveScene && !originals && m_streamedMaterialsActive && updateHistory) {
            m_materialStream->EndFrame(m_context.Get(), m_frameIndex);
        }
        stamp(5);
        if (runPhase2 && (!targets.composite || m_config.rebuildFinalHiZ)) {
            BuildHiZ(targets);
        }
        stamp(6);
        if (SurfaceMasksActive() || StaticLightsActive()) {
            ID3D11ShaderResourceView* none[2]{};
            m_context->PSSetShaderResources(5, 2, none);
            m_context->PSSetShaderResources(8, 1, none);
        }
        const bool standaloneLand = !m_external && (settings.debugMode == DebugMode::Lit || settings.debugMode == DebugMode::Raster ||
             settings.debugMode == DebugMode::Triangles || settings.debugMode == DebugMode::ClusterId);
        if (m_land && (standaloneLand || (!targets.material && targets.composite && targets.composite->landSurface &&
                                          settings.debugMode == DebugMode::Lit))) {
            std::span<const std::uint32_t> cells;
            if (targets.composite) {
                const auto& view = *targets.composite;
                cells = view.grassCellVisibleBitmask.empty() ? view.cellVisibleBitmask : view.grassCellVisibleBitmask;
            }
            m_land->Draw(m_context.Get(), targets.rtvs, targets.rtvCount, targets.dsv, targets.depthState,
                         targets.viewport, m_frameCb.Get(), m_frame.cameraPos, m_terrainBinding, cells, m_frame.frustumPlanes);
        }
        stamp(7);
        if (updateHistory) {
            m_grassSummary.cardOrder = GrassCardOrder::Off;
            m_grass.statsPending = false;
        }
        if (drawGrass) {
            // The phase-1 pyramid remains conservative: rescues only add nearer surfaces.
            // Grass still tests against the full DSV and next frame re-tests deferred geometry.
            if (m_reusing) {
                auto section = m_frame;
                m_reuse->Begin(m_frameIndex, targets.compositeViewProj, targets.composite->posAdjust, section);
                UploadFrameConstants(section);
            }
            DrawGrassPass(targets, useHiZ);
            if (m_reusing) {
                // Before the shading, depth tests and motion vectors, which see all of the grass as one picture.
                m_reuse->Resolve(m_context.Get(), m_vsFullscreen.Get(), m_rsCullNone.Get(), m_distantColorSrv.Get(),
                                 m_distantNormalSrv.Get(), m_depthSrv.Get(), targets.sceneDepth, targets.sceneDepthScale,
                                 targets.sceneDepthOffset, m_distantColorRtv.Get(), m_distantNormalRtv.Get(), m_depthDsv.Get());
                UploadFrameConstants(m_frame);
            }
        }
        stamp(8);
        if (lightMap) {
            lightMap = nullptr;
            m_context->PSSetShaderResources(7, 1, &lightMap);
        }
        m_fx.drawnInstancesLastFrame = 0;
        const bool drawFx = settings.enableDistantFx && m_fx.ready && settings.debugMode == DebugMode::Lit && !m_prewarm.active &&
                            !targets.material;
        if (targets.material) {
            ResolveNativeLighting(*targets.composite, targets.compositeViewProj, drawGrass);
        } else if (targets.composite) {
            CompositeIntoSkyrim(*targets.composite, targets.compositeViewProj);
            if (drawFx) {
                const auto& cp = *targets.composite;
                const bool greater = !cp.hostRemapsDepthTest && cp.ReversedSceneDepth();
                DrawFxPass(cp.mainRTV, cp.skyrimDSV, cp.viewport, cp.viewProj, cp.posAdjust, true, greater, targets.frontCCW, &cp);
            }
        } else if (!m_external && drawFx && targets.rtvCount > 0) {
            DrawFxPass(targets.rtvs[0], targets.dsv, targets.viewport, m_frame.viewProj,
                       XMFLOAT3{ 0.0f, 0.0f, 0.0f }, false, targets.reverseZ, targets.frontCCW);
        }
        stamp(9);
        if (profile && !m_indexedCoverage && !m_unifiedVisBuffer) {
            // Repeat the same PS with zeroed visibility after all consumers.
            // No pixel can pass the ID test, so captures and history are intact.
            clearVisibility();
            SetDispatchConstants(1u, { UINT(targets.frontCCW), 0, 0, 0, UINT(m_packedRaster) });
            rasterStamp(EmptyBegin);
            ResolveSoftware(targets);
            rasterStamp(EmptyEnd);
        }
        if (measureTerrain) m_virtualTerrain->EndSample(m_context.Get());
        if (timestamps) {
            m_context->End(slot.disjoint.Get());
        }
        const D3D11_BOX statsBox{ 0u, 0u, 0u, kStatCount * 4u, 1u, 1u };
        if (record || safetyOnly) {
            auto& dest = record ? slot : m_skippedMain[m_skippedMain[0].pending ? 1 : 0];
            const bool priorExteriorOverflowRisk = !record && dest.pending && !dest.isWorldMap;
            m_context->CopySubresourceRegion(dest.statsStaging.Get(), 0, 0, 0, 0, m_stats.buffer.Get(), 0, &statsBox);
            dest.pending = true;
            dest.retired = false;
            dest.externalMain = externalMain;
            dest.isWorldMap = settings.isWorldMap && !priorExteriorOverflowRisk;
            dest.hasTimestamps = timestamps;
            dest.statsResolved = false;
            dest.timingsResolved = false;
            dest.frameIndex = m_frameIndex;
            dest.rasterBackend = ActiveRasterBackend();
            if (record) {
                dest.profileRaster = profile;
                dest.unifiedVisBuffer = m_unifiedVisBuffer;
                m_lastSlot = slotIndex;
            }
        }
        // The very first private draw has no conservative depth yet. Use it
        // to build the pyramid. Starting reads from its unfiltered requests
        // would queue hidden objects ahead of the next draw's actual needs.
        // Only one draw per private epoch may skip feedback. Normal frames,
        // Hi-Z disabled, and dynamic-resolution resets all keep requesting.
        const bool privateSeed = m_prewarm.active && m_frameIndex == m_prewarm.firstFrame && useHiZ;
        if (m_stream.enabled && haveScene && updateHistory && !privateSeed) {
            // Only copy the additional prediction and priority masks for participating views.
            auto& rb = m_stream.readback[m_stream.readbackCursor++ % kQueryRingSize];
            if (rb.pending) {
                ++m_streamStats.feedbackDropped;
            }
            if (m_config.CanRecord(rb.pending)) {
                rb.predictionEpoch = (m_frame.geometryOptions & 2u) ? m_stream.predictionEpoch : 0;
                const UINT bytes = m_stream.groupWords * (rb.predictionEpoch ? 16u : 8u);
                const D3D11_BOX feedbackBox{ kStreamFeedbackBaseBytes, 0u, 0u, kStreamFeedbackBaseBytes + bytes, 1u, 1u };
                m_context->CopySubresourceRegion(rb.staging.Get(), 0, 0, 0, 0, m_stats.buffer.Get(), 0, &feedbackBox);
                rb.pending = true;
                rb.eye = m_eye;
                rb.frameIndex = m_frameIndex;
            }
        }

        if (updateHistory) {
            Hiz().viewProj = m_frame.viewProj;
            Hiz().valid = useHiZ;
        }
        ++m_frameIndex;
        // A failed terrain submission must revoke ownership on the next traversal.
        return !terrainView || !terrainView->virtualTerrainGrid || terrainComplete;
    }

    void D3D11NaniteRenderer::RenderFrame(const Camera& camera, const RenderSettings& settings)
    {
        if (!m_device || m_external) {
            return;
        }
        if (settings.reverseZ != m_depthIsReverse) {
            std::string err;
            if (!CreateDepthResources(settings.reverseZ, &err)) {
                return;
            }
        }
        if (settings.reverseZ != m_prevReverseZ) {
            ForgetHiZ();
        }
        m_eye = 0;
        UploadCellMaskIfDirty();
        UpdateAnimatedInstances(settings.animationTimeSeconds);
        m_bvhRanLastFrame = false;
        BeginStreamingFrame();
        UpdatePrediction(nullptr);
        UpdateStreaming(false, false);
        m_viewW = m_width;
        m_viewH = m_height;
        UpdateFrameConstants(camera, settings);

        const bool overdraw = settings.debugMode == DebugMode::Overdraw;
        m_context->ClearRenderTargetView(m_colorRtv.Get(), overdraw ? kOverdrawClear : kSkyColor);
        m_context->ClearDepthStencilView(m_depthDsv.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, settings.reverseZ ? 0.0f : 1.0f, 0);

        PassTargets t;
        t.rtvs[0] = m_colorRtv.Get();
        t.rtvCount = 1;
        t.dsv = m_depthDsv.Get();
        t.depthSrv = m_depthSrv.Get();
        t.viewport = { 0.0f, 0.0f, static_cast<float>(m_width), static_cast<float>(m_height), 0.0f, 1.0f };
        t.depthState = settings.reverseZ ? m_dsReverse.Get() : m_dsStandard.Get();
        t.gbuffer = false;
        t.reverseZ = settings.reverseZ;
        t.frontCCW = ProjectionKeepsCounterClockwise(m_frame.viewProj, camera.position);
        const bool grass = GrassActive(settings);
        if (grass) {
            UpdateGrassWindow(camera.position);
        }
        ExecutePasses(settings, t, settings.enableHiZ, true, grass);
        m_prevReverseZ = settings.reverseZ;

        if (m_backBuffer) {
            m_context->CopyResource(m_backBuffer.Get(), m_colorTex.Get());
        }
    }

    // =========================================================================================
    // External (Skyrim) rendering
    // =========================================================================================
    bool D3D11NaniteRenderer::RenderIntoExternalTargets(const ExternalRenderParams& p)
    {
        if (m_prewarm.active && !p.isWaterReflection)
            ResetPrewarm();
        if (p.inspectAtPresent && !p.isWaterReflection && p.debugMode != DebugMode::Lit && !p.fullGeometry) {
            // Keep all decisions about lighting, shadows, streaming and handoff on
            // the lit path. Only index emission and geometry outputs need the mode.
            auto lit = p;
            lit.debugMode = DebugMode::Lit;
            return RenderExternalView(lit, false, p.debugSplit < 1.f ? p.debugMode : DebugMode::Lit);
        }
        return RenderExternalView(p, false);
    }

    void D3D11NaniteRenderer::ResetPrewarm() noexcept
    {
        m_prewarm = {};
        InvalidateHiZHistory();
    }

    bool D3D11NaniteRenderer::PrewarmExternalView(const ExternalRenderParams& p)
    {
        // The reflection pass writes to borrowed surfaces directly. It can
        // never be used to prewarm or to authorize the first main frame.
        if (p.isWaterReflection)
            return false;
        if (!m_sceneCommitted || !m_instanceCount || !m_device || !m_external || !p.skyrimDSV) {
            ResetPrewarm();
            return false;
        }
        if (!m_prewarm.active) {
            m_prewarm.Begin(m_frameIndex);
            InvalidateHiZHistory();
        }
        CollectQueryResults(false);
        if (m_querySlots[m_frameIndex % kQueryRingSize].pending) {
            // Keep native rendering rather than block on a full query ring.
            m_context->Flush();
            return true;
        }
        const auto submitted = m_frameIndex;
        if (!RenderExternalView(p, true)) {
            ResetPrewarm();
            return false;
        }
        // A full feedback ring can postpone the draw after CPU streaming
        // made progress. Those uploads still invalidate prior observations.
        m_prewarm.Observe(submitted, m_streamStats, m_latestStats);
        return true;
    }

    D3D11_VIEWPORT WholePixelViewport(D3D11_VIEWPORT viewport) noexcept
    {
        for (float* v : {&viewport.TopLeftX, &viewport.TopLeftY, &viewport.Width, &viewport.Height})
            if (const float whole = std::round(*v); std::abs(*v - whole) < 1.0f / 512.0f) *v = whole;
        return viewport;
    }

    bool D3D11NaniteRenderer::RenderExternalView(const ExternalRenderParams& p, bool prewarm, DebugMode inspect)
    {
        if (const auto whole = WholePixelViewport(p.viewport); std::memcmp(&whole, &p.viewport, sizeof(whole)) != 0) {
            auto exact = p;
            exact.viewport = whole;
            return RenderExternalView(exact, prewarm, inspect);
        }
        m_nativeTiesActive = false;
        if (!p.isWaterReflection) {
            m_bvhRanLastFrame = false;
            m_native.eye = p.eyeIndex;
            m_native.views[m_native.eye].resolved = false;
            if (!m_native.eye) m_native.views[1].resolved = false;
            if (m_inspection.rtv && inspect == DebugMode::Lit) m_inspection = {};
        }
        if (!m_device || !m_external) {
            return false;
        }
        const bool reflection = p.isWaterReflection;
        const bool worldMap = !reflection && p.isWorldMap;
        if (!reflection) {
            if (worldMap != m_lastWasWorldMap) {
                m_lastWasWorldMap = worldMap;
                InvalidateHiZHistory();
            }
            m_lateColor.Reset();
            m_capturedColor.Reset();
            m_maskedFog = m_fogMaskFits = m_fogBackdropReady = false;
            m_lateSceneDepth.Reset();
            m_latePostZ.Reset();
            if (!worldMap && !p.repairWaterHorizon && !p.preserveNativeDepthTies) {
                m_packedMaskSrv.Reset();
                m_packedMaskUav.Reset();
                m_maskWidth = m_maskHeight = 0;
                m_maskUnavailable = false;
            }
            if (!worldMap && !p.repairWaterHorizon && m_ownedRtv) {
                m_fogBackdropSrv.Reset();
                m_fogBackdropUav.Reset();
                m_beforeFogSrv.Reset();
                m_beforeFog.Reset();
                m_beforeFogFormat = DXGI_FORMAT_UNKNOWN;
                m_ownedRtv.Reset();
                m_ownedSrv.Reset();
                m_ownedWidth = m_ownedHeight = 0;
            }
        }
        if ((reflection ? p.passRTV == nullptr : (p.mainRTV == nullptr || p.rtWidth == 0 || p.rtHeight == 0)) ||
            p.viewport.Width < 1.0f || p.viewport.Height < 1.0f || !(p.zNear > 0.0f)) {
            return false;
        }
        // Reflection passes never touch the private targets (they would thrash on cube-face sizes).
        std::string err;
        // Scale the private allocations, never the borrowed depth/colour or a reflection.
        // Keep offset viewports on the exact pixel mapping used by Skyrim.
        const bool originAtZero = p.viewport.TopLeftX == 0.0f && p.viewport.TopLeftY == 0.0f;
        const float scale = !reflection && originAtZero && p.distantRenderScale >= 0.5f && p.distantRenderScale < 1.0f
            ? p.distantRenderScale : 1.0f;
        const auto scaled = [scale](std::uint32_t size) {
            return static_cast<std::uint32_t>(std::ceil(size * scale));
        };
        if (!reflection && !EnsureExternalTargets(scaled(p.rtWidth), scaled(p.rtHeight), &err)) {
            return false;
        }
        if (!p.cellVisibleBitmask.empty()) {
            SetCellVisibilityMask(p.cellVisibleBitmask);
        }
        const bool handoff = !reflection && !worldMap && !prewarm && !p.fullGeometry && p.debugMode == DebugMode::Lit &&
                             p.cellVisibleBitmask.size() == kCellMaskWords;
        // Reflection shaders ignore the XOR handoff plane; skip updating it during reflection passes so
        // water reflections do not thrash and re-upload the cell mask twice per frame.
        if (!reflection) {
            UpdateObjectHandoff(handoff ? p.objectHandoff : std::span<const ObjectPlacement>{},
                                handoff && m_bsDissolve ? p.objectDissolve : std::span<const ObjectPlacement>{},
                                handoff ? p.activeCellWhitelistForms : std::span<const std::uint32_t>{});
        }
        UploadCellMaskIfDirty();
        UpdateAnimatedInstances(p.animationTimeSeconds);
        // Both eyes must pick their detail from the same resident geometry.
        if (!reflection && p.eyeIndex == 0) {
            // Geometry streaming: never stalls (feedback ring polled with DO_NOT_WAIT, per-frame upload budget).
            BeginStreamingFrame();
            UpdatePrediction((prewarm || worldMap) ? nullptr : &p);
            UpdateStreaming(false, false);
            if (prewarm && m_stream.enabled && m_stream.readback[m_stream.readbackCursor % kQueryRingSize].pending)
                return true; // the GPU still owns every slot, retry next frame
        }

        // Logical pass size = viewport (dynamic resolution renders into the top-left of the allocated targets).
        if (reflection) {
            m_viewW = std::max(static_cast<std::uint32_t>(p.viewport.Width), 1u);
            m_viewH = std::max(static_cast<std::uint32_t>(p.viewport.Height), 1u);
        } else {
            const std::uint32_t vw = std::clamp(scaled(static_cast<std::uint32_t>(p.viewport.Width)), 1u, m_width);
            const std::uint32_t vh = std::clamp(scaled(static_cast<std::uint32_t>(p.viewport.Height)), 1u, m_height);
            m_eye = p.eyeIndex;
            // The second pyramid only exists in VR.
            if (m_eye && p.enableHiZ && (Hiz().width < vw || Hiz().height < vh) && FAILED(CreateHiZ(Hiz(), vw, vh))) Hiz() = {};
            if (vw != Hiz().viewW || vh != Hiz().viewH) {
                Hiz().valid = false;   // the pyramid's logical footprint changed (dynamic resolution)
                Hiz().viewW = vw;
                Hiz().viewH = vh;
            }
            m_viewW = vw;
            m_viewH = vh;
        }
        RenderSettings settings;
        settings.reverseZ = !reflection;
        settings.softwareRaster = p.softwareRaster;
        settings.softwareRasterMasked = p.softwareRasterMasked;
        settings.forceSm5Raster = p.forceSm5Raster;
        settings.unifiedVisBuffer = p.unifiedVisBuffer;
        settings.streamedMaterials = p.streamedMaterials;
        settings.gpuBvhCull = p.gpuBvhCull;
        settings.gpuBvhMinClusters = p.gpuBvhMinClusters;
        settings.enableHiZ = p.enableHiZ && !reflection && Hiz().tex;
        settings.enableBackfaceCone = p.enableBackfaceCone;
        settings.errorThresholdPx = reflection ? std::max(6.0f, p.errorThresholdPx * 3.0f) : p.errorThresholdPx;
        settings.debugMode = p.debugMode;
        settings.isWorldMap = worldMap;
        settings.enableGrass = p.enableGrass && !reflection && !worldMap;
        settings.treeWind = worldMap ? XMFLOAT4{ 0.0f, 0.0f, 0.0f, 0.0f } : p.treeWind;
        settings.treeSwayDisableDistance = worldMap ? 0.0f : p.treeSwayDisableDistance;
        settings.enableDistantFx = p.enableDistantFx && !worldMap;

        const float zNear = p.zNear;
        const float zFar = std::max(p.zFar, zNear * 2.0f);
        const XMFLOAT4X4 vpRel = reflection ? p.viewProj : ToReverseZ(p.viewProj, zNear, zFar);
        const XMFLOAT3 negAdjust{ -p.posAdjust.x, -p.posAdjust.y, -p.posAdjust.z };

        NaniteFrameConstants& f = m_frame;
        f = NaniteFrameConstants{};
        f.viewProj = PreTranslate(vpRel, negAdjust);
        ExtractFrustumPlanes(f.viewProj, f.frustumPlanes);
        f.cameraPos = p.cameraWorldPos;
        if (p.parentLod) f.geometryOptions |= 256u;
        f.projY = p.projY;
        f.zNear = zNear;
        f.zFar = zFar;
        f.nativeDetail = p.nativeDetail && !reflection && !worldMap && p.debugMode == DebugMode::Lit ? 1.f : 0.f;
        if (!reflection && !worldMap && p.debugMode == DebugMode::Lit) {
            if (p.staticLights && m_lampGrid) f.geometryOptions |= 8u;
            if (p.nativeShadowRange > 0.0f && !p.fullGeometry) f.geometryOptions |= 64u;
            if (p.surfaceMasks && p.nativeDetail && m_specular && (!m_normalOverflowSrv || m_specularOverflow))
                f.geometryOptions |= 16u;
        }
        if (!reflection && !worldMap && p.debugMode == DebugMode::Lit && !p.fullGeometry) {
            f.geometryOptions |= (p.wideDetail ? 1u : 0u) | (m_stream.predicting ? 2u : 0u) |
                                (m_activeXorInstances.empty() ? 0u : 4u) | (m_objectDissolve.empty() ? 0u : 128u);
            f.dissolveWeight = p.dissolveWeight;
        }

        XMVECTOR sun = XMLoadFloat3(&p.sunDir);
        sun = XMVectorGetX(XMVector3LengthSq(sun)) > 1e-12f ? XMVector3Normalize(sun) : XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f);
        XMStoreFloat3(&f.sunDir, sun);
        m_terrainBinding = !worldMap && p.terrainShadows && m_terrain
            ? m_terrain->Prepare(m_device.Get(), f.sunDir) : TerrainLighting::Binding{};
        f.terrainScaleBias = m_terrainBinding.scaleBias;
        f.terrainBlend = m_terrainBinding.blend;
        f.sunColor = p.nativeLighting ? p.sunColor : HorizonSunlight(p.sunColor, f.sunDir.z);
        f.ambientStrength = 1.0f;
        f.skyColor = p.skyAmbient;
        f.groundColor = p.groundAmbient;
        if (p.ambientMatrix) {
            f.useAmbientMatrix = 1;
            f.ambientMatrix = *p.ambientMatrix;
        }
        SetFrameFog(p);
        f.enableClipPlane = (reflection && p.hasClipPlane) ? 1u : 0u;
        f.clipPlane = p.clipPlane;
        f.windowGlow = { p.windowGlowColor.x, p.windowGlowColor.y, p.windowGlowColor.z, p.nativeShadowRange };
        f.treeWind = settings.treeWind;
        f.treeSwayDisableDist = (worldMap || !std::isfinite(p.treeSwayDisableDistance) || p.treeSwayDisableDistance <= 0.0f)
            ? 0.0f : p.treeSwayDisableDistance;
        f.foliageColorAdjust = { m_treeBrightness, m_treeSaturation, m_grassBrightness, m_grassSaturation };
        f.objectColorAdjust = { m_objectBrightness, m_objectSaturation, 0.f, 0.f };
        f.instanceMaskWordOffset = m_hiddenInstances.empty() && m_activeXorInstances.empty() && m_objectDissolve.empty() ? 0u :
                                   static_cast<std::uint32_t>(m_instanceMaskOffset);
        UpdateEmittanceConstants(p.windowGlowColor, p.emittancePalette);

        const XMFLOAT3 eyeRel{ p.cameraWorldPos.x - p.posAdjust.x, p.cameraWorldPos.y - p.posAdjust.y, p.cameraWorldPos.z - p.posAdjust.z };
        PassTargets t;
        t.viewport = p.viewport;
        if (scale < 1.0f) {
            t.viewport.Width = static_cast<float>(m_viewW);
            t.viewport.Height = static_cast<float>(m_viewH);
        }
        t.frontCCW = ProjectionKeepsCounterClockwise(vpRel, eyeRel);

        if (reflection) {
            // Coarse LOD straight into the reflection target and Skyrim's (standard-Z) reflection depth.
            t.rtvs[0] = p.passRTV;
            t.rtvCount = 1;
            t.dsv = p.passDSV;
            t.depthState = p.passDSV ? m_dsStandardLessEqual.Get() : m_dsDisabled.Get();
            t.gbuffer = false;
            t.reverseZ = false;
            ExecutePasses(settings, t, false, false);
            if (settings.enableDistantFx && m_fx.ready && settings.debugMode == DebugMode::Lit && !prewarm && p.passRTV) {
                DrawFxPass(p.passRTV, p.passDSV, t.viewport, p.viewProj, p.posAdjust, true, false, t.frontCCW);
            }
            return true;
        }

        const float zero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        t.material = p.nativeLighting && !prewarm && !p.fullGeometry && EnsureNativeTargets();
        if (t.material) {
            for (auto& target : m_native.targets) {
                m_context->ClearRenderTargetView(target.rtv.Get(), zero);
                t.rtvs[t.rtvCount++] = target.rtv.Get();
            }
        } else {
            m_context->ClearRenderTargetView(m_distantColorRtv.Get(), zero);
            m_context->ClearRenderTargetView(m_distantNormalRtv.Get(), zero);
            t.rtvs[0] = m_distantColorRtv.Get();
            t.rtvs[1] = m_distantNormalRtv.Get();
            t.rtvCount = 2;
        }
        m_context->ClearDepthStencilView(m_depthDsv.Get(), D3D11_CLEAR_DEPTH, 0.0f, 0);

        t.dsv = m_depthDsv.Get();
        t.depthSrv = m_depthSrv.Get();
        t.depthState = m_dsReverse.Get();
        // Use the exact DSV's read-only view only while all outputs are detached.
        // Reject offset/scaled views and non-perspective or oblique depth columns.
        double a{}, b{};
        // Native LOD is still drawn until handoff. Its depth may hide
        // geometry the replacement needs immediately after suppression.
        const bool survey = !worldMap && p.fullGeometry && p.photoTextures && p.photoTextures->survey;
        if (!prewarm && !worldMap && ((p.sceneDepthHiZ && settings.enableHiZ) || survey) &&
            scale == 1.0f && SceneDepthProjection(p, a, b, false)) {
            // zPrivate = fr * (1 - far / w).
            const double fr = double(zNear) / (zNear - zFar);
            t.sceneDepth = p.skyrimDepthSRV;
            t.sceneDepthScale = float(-fr * zFar / b);
            t.sceneDepthOffset = float(fr * (1.0 + zFar * a / b));
        }
        t.gbuffer = true;
        t.reverseZ = true;
        if (inspect != DebugMode::Lit && PrepareInspection(p, vpRel)) {
            t.inspect = inspect;
            m_frame.inspectionMode = std::uint32_t(inspect);
            m_inspection.constants.screenShade.w = inspect == DebugMode::Overdraw ? 1.f : 0.f;
            // Land and grass bind just the original MRTs.
            t.rtvs[t.rtvCount] = m_inspection.rtv.Get();
        }
        const bool grass = GrassActive(settings);
        // Astride a cell border, two eyes with a window each would reload it every frame.
        if (grass && (!p.eyeIndex || !m_grass.windowValid)) {
            UpdateGrassWindow(p.cameraWorldPos);
        }
        t.composite = prewarm ? nullptr : &p;
        if (m_virtualTerrain && t.composite && !worldMap && p.virtualTerrainGrid)
            m_virtualTerrain->SetView({.grid = p.virtualTerrainGrid, .enbMaterial = p.virtualTerrainEnb});
        t.compositeViewProj = vpRel;
        // Prepare the grass window for handoff, but omit its private draw.
        // Grass runs after the last geometry feedback and history pyramid.
        // The combined resolve accepts the same card transition as the forward pass.
        const bool nativeGrass = t.material && (m_native.combined || m_native.grassResolve) && m_native.grassMaterial && m_native.grassVs[0] &&
                                 m_native.grassVs[1] && (!(m_grass.lodWindow && m_useGrassLod) ||
                                 (m_native.combined && m_native.grassLodMaterial));
        if (!reflection) BeginReuse(p, !worldMap && grass && originAtZero && scale == 1.f && !prewarm && !t.material);
        if (!ExecutePasses(settings, t, settings.enableHiZ, true, grass && !prewarm && (!t.material || nativeGrass)))
            return false;
        if (t.material) {
            auto& drawn = m_native.views[m_native.eye];
            drawn.frame = m_frame;
            drawn.viewport = p.viewport;
            drawn.width = m_viewW;
            drawn.height = m_viewH;
            drawn.grass = grass && !nativeGrass;
            drawn.frontCCW = m_lastFrontCCW;
        }
        return true;
    }

    bool D3D11NaniteRenderer::PrepareInspection(const ExternalRenderParams& p, const XMFLOAT4X4& projection)
    {
        auto& image = m_inspection;
        image.ready = image.owned = false;
        if (!m_bsNearFog || !p.skyrimDepthSRV) return false;
        if (!image.rtv) {
            // Keep the exact reverse-Z value alongside the palette, so later grass
            // and terrain draws can occlude it without extra shader permutations.
            CD3D11_TEXTURE2D_DESC desc(DXGI_FORMAT_R32G32B32A32_FLOAT, m_width, m_height, 1, 1,
                                      D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE);
            ComPtr<ID3D11Texture2D> texture;
            if (FAILED(m_device->CreateTexture2D(&desc, nullptr, &texture)) ||
                FAILED(m_device->CreateShaderResourceView(texture.Get(), nullptr, &image.srv)) ||
                FAILED(m_device->CreateRenderTargetView(texture.Get(), nullptr, &image.rtv))) {
                image = {};
                return false;
            }
        }
        const float clear[4]{};
        m_context->ClearRenderTargetView(image.rtv.Get(), clear);
        auto& c = image.constants;
        XMStoreFloat4x4(&c.invViewProjRel, XMMatrixInverse(nullptr, XMLoadFloat4x4(&projection)));
        c.skyViewProjRel = p.viewProj;
        c.viewportOrigin[0] = p.viewport.TopLeftX;
        c.viewportOrigin[1] = p.viewport.TopLeftY;
        c.viewportSize[0] = p.viewport.Width;
        c.viewportSize[1] = p.viewport.Height;
        c.sourceScale[0] = float(m_viewW) / p.viewport.Width;
        c.sourceScale[1] = float(m_viewH) / p.viewport.Height;
        c.minDepth = p.ReversedSceneDepth() ? kSkyDepthMargin : 0.f;
        c.maxDepth = p.ReversedSceneDepth() ? 1.f : 1.f - kSkyDepthMargin;
        c.screenShade = {p.debugSplit, p.debugSplitFeatherPx, 0.f, 0.f};
        image.frame = p.mainFrameNumber;
        image.scene = p.skyrimDepthSRV;
        image.ready = true;
        return true;
    }

    bool D3D11NaniteRenderer::DrawInspection(ID3D11RenderTargetView* target, std::uint64_t frame)
    {
        auto& image = m_inspection;
        if (!target || !image.ready || image.frame != frame) return false;
        image.ready = false;
        auto scene = std::move(image.scene);
        ComPtr<ID3D11Resource> resource;
        ComPtr<ID3D11Texture2D> output;
        target->GetResource(&resource);
        if (FAILED(resource.As(&output))) return false;
        D3D11_TEXTURE2D_DESC d{};
        output->GetDesc(&d);
        const D3D11_VIEWPORT viewport{0, 0, float(d.Width), float(d.Height), 0, 1};
        auto& c = image.constants;
        c.screenShade.x *= viewport.Width;
        c.screenShade.z = image.owned ? 1.f : 0.f;
        c.screenSun = {1.f / viewport.Width, 1.f / viewport.Height, 0.f, 0.f};
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_compositeCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return false;
        std::memcpy(mapped.pData, &c, sizeof(c));
        m_context->Unmap(m_compositeCb.Get(), 0);
        m_context->OMSetRenderTargets(1, &target, nullptr);
        m_context->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        m_context->OMSetBlendState(m_bsNearFog.Get(), nullptr, 0xFFFFFFFFu);
        m_context->RSSetViewports(1, &viewport);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        m_context->PSSetShader(m_psWipe.Get(), nullptr, 0);
        m_context->PSSetConstantBuffers(0, 1, m_compositeCb.GetAddressOf());
        ID3D11ShaderResourceView* views[]{image.srv.Get(), nullptr, m_depthSrv.Get(),
                                          image.owned ? m_ownedSrv.Get() : nullptr, scene.Get()};
        m_context->PSSetShaderResources(0, 5, views);
        m_context->Draw(3, 0);
        ID3D11ShaderResourceView* none[5]{};
        m_context->PSSetShaderResources(0, 5, none);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        return true;
    }

    // Decides whether this view may use older grass.
    void D3D11NaniteRenderer::BeginReuse(const ExternalRenderParams& p, bool fullView)
    {
        m_reusing = false;
        if (!p.reuseGrass || !m_config.reuseGrass || m_reuseFailed || !fullView || m_native.overlays || p.fullGeometry ||
            p.photoTextures || p.smoothCellHandoff || p.debugMode != DebugMode::Lit ||
            float(m_viewW) != p.viewport.Width || float(m_viewH) != p.viewport.Height) {
            m_reuseStale = true;
            return;
        }
        try {
            if (!m_reuse || !m_reuse->Fits(m_viewW, m_viewH, p.projY))
                m_reuse = std::make_unique<DistantReuse>(m_device.Get(), m_viewW, m_viewH, p.projY);
        } catch (const std::exception&) {
            m_reuse.reset();
            m_reuseFailed = true; // Too little memory or an odd view. Every frame is drawn in full, as without it.
            return;
        }
        // After a pause the light and the scene can be different.
        if (m_reuseStale || p.mainFrameNumber > m_reuseFrame + 4u) m_reuse->Invalidate();
        m_reuseStale = false;
        m_reuseFrame = p.mainFrameNumber;
        m_reuse->Observe(m_latestTimings);
        m_reusing = true;
    }

    std::pair<std::uint64_t, std::uint64_t> D3D11NaniteRenderer::ReuseCounts() const noexcept
    {
        return m_reuse ? std::pair{m_reuse->views, m_reuse->refreshes} : std::pair<std::uint64_t, std::uint64_t>{};
    }

    std::string D3D11NaniteRenderer::ReuseEdges() const
    {
        std::string text;
        if (m_reuse) for (const auto x : m_reuse->Edges()) text += (text.empty() ? "" : " ") + std::to_string(x);
        return text;
    }

    bool D3D11NaniteRenderer::PrepareOwnership(const ExternalRenderParams& p)
    {
        if (!p.repairWaterHorizon || !p.postZCopyDSV || !p.mainRTV)
            return false;
        D3D11_RENDER_TARGET_VIEW_DESC color{};
        D3D11_DEPTH_STENCIL_VIEW_DESC post{};
        p.mainRTV->GetDesc(&color);
        p.postZCopyDSV->GetDesc(&post);
        if (!IsSupportedHdrTarget(color.Format) || color.ViewDimension != D3D11_RTV_DIMENSION_TEXTURE2D ||
            color.Texture2D.MipSlice || post.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D || post.Texture2D.MipSlice)
            return false;
        ComPtr<ID3D11Resource> src;
        ComPtr<ID3D11Texture2D> scene;
        if (!SceneDepthViews(p, src, false) || FAILED(src.As(&scene)))
            return false;
        D3D11_TEXTURE2D_DESC d{};
        scene->GetDesc(&d);
        if (d.Width != p.rtWidth || d.Height != p.rtHeight || d.SampleDesc.Count != 1 || d.ArraySize != 1)
            return false;
        if (d.Width != m_ownedWidth || d.Height != m_ownedHeight) {
            d.Format = DXGI_FORMAT_R32_FLOAT;
            d.MipLevels = 1;
            d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.CPUAccessFlags = d.MiscFlags = 0;
            ComPtr<ID3D11Texture2D> owned;
            ComPtr<ID3D11RenderTargetView> rtv;
            ComPtr<ID3D11ShaderResourceView> srv;
            if (FAILED(m_device->CreateTexture2D(&d, nullptr, &owned)) ||
                FAILED(m_device->CreateRenderTargetView(owned.Get(), nullptr, &rtv)) ||
                FAILED(m_device->CreateShaderResourceView(owned.Get(), nullptr, &srv)))
                return false;
            m_beforeFogSrv.Reset();
            m_beforeFog.Reset();
            m_beforeFogFormat = DXGI_FORMAT_UNKNOWN;
            m_ownedRtv = std::move(rtv);
            m_ownedSrv = std::move(srv);
            m_fogBackdropSrv.Reset();
            m_fogBackdropUav.Reset();
            m_fogBackdropUnavailable = false;
            m_ownedWidth = d.Width;
            m_ownedHeight = d.Height;
        }
        const float clear[4]{};
        m_context->ClearRenderTargetView(m_ownedRtv.Get(), clear);
        p.postZCopyDSV->GetResource(m_latePostZ.ReleaseAndGetAddressOf());
        m_fogMaskFits = p.viewport.TopLeftX == 0 && p.viewport.TopLeftY == 0 &&
                        p.viewport.Width == float(d.Width) && p.viewport.Height == float(d.Height) &&
                        p.distantRenderScale == 1.f && m_viewW == d.Width && m_viewH == d.Height;
        m_lateColor = p.mainRTV;
        m_lateSceneDepth = p.skyrimDepthSRV;
        return true;
    }

    bool D3D11NaniteRenderer::CaptureFogBackdrop(const ExternalRenderParams& p)
    {
        // The native image pass still responds to the scene behind the replacement.
        // Record one conservative depth per tile before any of the three depth writes.
        double a{}, b{};
        if (!m_fogMaskFits || m_fogBackdropUnavailable || !m_bsNearFog || !m_csFogBackdrop ||
            !m_samplerLinearWrap || p.hasClipPlane || p.isWaterReflection || p.debugMode != DebugMode::Lit ||
            !SceneDepthProjection(p, a, b, true))
            return false;

        const UINT width = (m_ownedWidth + 7u) / 8u, height = (m_ownedHeight + 7u) / 8u;
        if (!m_fogBackdropSrv) {
            D3D11_TEXTURE2D_DESC d{};
            d.Width = width;
            d.Height = height;
            d.Format = DXGI_FORMAT_R32_FLOAT;
            d.ArraySize = d.MipLevels = d.SampleDesc.Count = 1;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            ComPtr<ID3D11Texture2D> tex;
            ComPtr<ID3D11ShaderResourceView> srv;
            ComPtr<ID3D11UnorderedAccessView> uav;
            if (FAILED(m_device->CreateTexture2D(&d, nullptr, &tex)) ||
                FAILED(m_device->CreateShaderResourceView(tex.Get(), nullptr, &srv)) ||
                FAILED(m_device->CreateUnorderedAccessView(tex.Get(), nullptr, &uav))) {
                m_fogBackdropUnavailable = true;
                return false;
            }
            m_fogBackdropSrv = std::move(srv);
            m_fogBackdropUav = std::move(uav);
        }
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->CSSetShader(m_csFogBackdrop.Get(), nullptr, 0);
        m_context->CSSetShaderResources(4, 1, &p.skyrimDepthSRV);
        m_context->CSSetUnorderedAccessViews(0, 1, m_fogBackdropUav.GetAddressOf(), nullptr);
        m_context->Dispatch(width, height, 1);
        ID3D11UnorderedAccessView* uav = nullptr;
        ID3D11ShaderResourceView* srv = nullptr;
        m_context->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
        m_context->CSSetShaderResources(4, 1, &srv);
        m_context->CSSetShader(nullptr, nullptr, 0);
        return true;
    }

    bool D3D11NaniteRenderer::CompatibleSurfaceViews(const ExternalRenderParams& p, double& a, double& b) const
    {
        if (p.isWaterReflection || p.hasClipPlane || p.debugMode != DebugMode::Lit ||
            p.distantRenderScale != 1.f || !p.mainColorSRV ||
            p.viewport.TopLeftX != 0.f || p.viewport.TopLeftY != 0.f ||
            p.viewport.Width != float(p.rtWidth) || p.viewport.Height != float(p.rtHeight) ||
            m_viewW != p.rtWidth || m_viewH != p.rtHeight || !SceneDepthProjection(p, a, b, true))
            return false;
        // A scaled W column or a shorter near plane would enlarge the world
        // distance represented by two D24 codes beyond the tested range.
        const auto& m = p.viewProj;
        const float lengthSq = m._14 * m._14 + m._24 * m._24 + m._34 * m._34;
        if (!(std::abs(lengthSq - 1.f) < 0.001f && -b / a >= 14.99))
            return false;

        auto singleSurface = [&](ID3D11View* v) {
            ComPtr<ID3D11Resource> resource;
            ComPtr<ID3D11Texture2D> tex;
            v->GetResource(&resource);
            if (!resource || FAILED(resource.As(&tex)))
                return false;
            D3D11_TEXTURE2D_DESC d{};
            tex->GetDesc(&d);
            return d.SampleDesc.Count == 1 && d.ArraySize == 1 && d.Width == p.rtWidth && d.Height == p.rtHeight;
        };
        for (auto* depth : {p.skyrimDSV, p.mainCopyDSV, p.postZCopyDSV}) {
            D3D11_DEPTH_STENCIL_VIEW_DESC d{};
            depth->GetDesc(&d);
            if (d.Format != DXGI_FORMAT_D24_UNORM_S8_UINT || d.ViewDimension != D3D11_DSV_DIMENSION_TEXTURE2D ||
                d.Texture2D.MipSlice || (d.Flags & D3D11_DSV_READ_ONLY_DEPTH) || !singleSurface(depth))
                return false;
        }
        DXGI_FORMAT mainFormat = DXGI_FORMAT_UNKNOWN;
        for (auto* color : {p.mainRTV, p.mainCopyRTV}) {
            D3D11_RENDER_TARGET_VIEW_DESC d{};
            color->GetDesc(&d);
            if (!IsSupportedHdrTarget(d.Format) || d.ViewDimension != D3D11_RTV_DIMENSION_TEXTURE2D ||
                d.Texture2D.MipSlice || !singleSurface(color))
                return false;
            if (color == p.mainRTV)
                mainFormat = d.Format;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        p.mainColorSRV->GetDesc(&view);
        ComPtr<ID3D11Resource> input, output;
        p.mainColorSRV->GetResource(&input);
        p.mainRTV->GetResource(&output);
        if (input != output || view.Format != mainFormat ||
            view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D || view.Texture2D.MostDetailedMip)
            return false;
        return true;
    }

    bool D3D11NaniteRenderer::PrepareNativeTies(const ExternalRenderParams& p)
    {
        double a{}, b{};
        if (!CompatibleSurfaceViews(p, a, b) || !EnsurePackedMask(p.rtWidth, p.rtHeight))
            return false;

        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->CSSetConstantBuffers(0, 1, m_compositeCb.GetAddressOf());
        ID3D11ShaderResourceView* inputs[] = {m_distantColorSrv.Get(), nullptr, m_depthSrv.Get(), nullptr,
                                              p.skyrimDepthSRV, p.mainColorSRV};
        DispatchPackedMask(m_csNativeTies.Get(), inputs);
        return true;
    }

    void D3D11NaniteRenderer::ShadeDistantColor(const ExternalRenderParams& p)
    {
        const bool nearShadows = p.nativeNearShadows && p.nativeNearShadows->active &&
                                 p.nativeNearShadows->primarySrv && p.nativeNearShadows->cascadeCount > 0u &&
                                 m_psScreenShadeNear && m_nearShadowCb && m_samplerShadowCmp;
        bool nearBound = false;
        if (nearShadows) {
            const float strength = ComputeNearShadowStrength(
                p.screenShadow, p.enbShadingActive, p.sunDir, p.sunColor, p.skyAmbient, p.groundAmbient);
            NativeNearShadowCB ncb{};
            FillNativeNearShadowCB(*p.nativeNearShadows, strength, ncb);
            D3D11_MAPPED_SUBRESOURCE nm{};
            if (ncb.cascadeCount > 0u &&
                SUCCEEDED(m_context->Map(m_nearShadowCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &nm))) {
                std::memcpy(nm.pData, &ncb, sizeof(ncb));
                m_context->Unmap(m_nearShadowCb.Get(), 0);
                nearBound = true;
            }
        }
        ID3D11RenderTargetView* target = m_distantColorRtv.Get();
        const D3D11_VIEWPORT vp{0.f, 0.f, float(m_viewW), float(m_viewH), 0.f, 1.f};
        m_context->OMSetRenderTargets(1, &target, nullptr);
        m_context->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        m_context->OMSetBlendState(m_bsMultiply.Get(), nullptr, 0xFFFFFFFFu);
        m_context->RSSetViewports(1, &vp);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        m_context->PSSetShader(nearBound ? m_psScreenShadeNear.Get() : m_psScreenShade.Get(), nullptr, 0);
        m_context->PSSetConstantBuffers(0, 1, m_compositeCb.GetAddressOf());
        if (nearBound) {
            m_context->PSSetConstantBuffers(1, 1, m_nearShadowCb.GetAddressOf());
            ID3D11ShaderResourceView* normalSrv = m_distantNormalSrv.Get();
            m_context->PSSetShaderResources(1, 1, &normalSrv);
            const auto& ns = *p.nativeNearShadows;
            ID3D11ShaderResourceView* shadowSrvs[2]{};
            shadowSrvs[ns.isTextureArray ? 1u : 0u] = ns.primarySrv;
            m_context->PSSetShaderResources(8, 2, shadowSrvs);
            ID3D11SamplerState* cmp = m_samplerShadowCmp.Get();
            m_context->PSSetSamplers(1, 1, &cmp);
        }
        ID3D11ShaderResourceView* inputs[3] = {m_depthSrv.Get(), nullptr, p.skyrimDepthSRV};
        m_context->PSSetShaderResources(2, 3, inputs);
        m_context->PSSetShaderResources(7, 1, m_distantSun.srv.GetAddressOf());
        m_context->Draw(3, 0);
        ID3D11ShaderResourceView* empty[3]{};
        m_context->PSSetShaderResources(2, 3, empty);
        m_context->PSSetShaderResources(7, 1, empty);
        if (nearBound) {
            ID3D11Buffer* noCb = nullptr;
            ID3D11ShaderResourceView* noNormal = nullptr;
            ID3D11ShaderResourceView* noShadows[2]{};
            ID3D11SamplerState* noCmp = nullptr;
            m_context->PSSetConstantBuffers(1, 1, &noCb);
            m_context->PSSetShaderResources(1, 1, &noNormal);
            m_context->PSSetShaderResources(8, 2, noShadows);
            m_context->PSSetSamplers(1, 1, &noCmp);
        }
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
    }

    void D3D11NaniteRenderer::CompositeIntoSkyrim(const ExternalRenderParams& p, const XMFLOAT4X4& viewProjRelRevZ)
    {
        NaniteCompositeConstants c{};
        c.grassOnly = m_native.overlays ? 1u : 0u;
        XMVECTOR det;
        XMStoreFloat4x4(&c.invViewProjRel, XMMatrixInverse(&det, XMLoadFloat4x4(&viewProjRelRevZ)));
        c.skyViewProjRel = p.viewProj;
        const bool reversed = p.ReversedSceneDepth();
        auto* sceneTest = reversed && !p.hostRemapsDepthTest ? m_dsReverseEqual.Get() : m_dsStandardLessEqual.Get();
        // Transform the horizontal WRLD water plane into Skyrim's jittered
        // clip space. Solve for standard depth once per frame. The private
        // reverse-Z projection does not describe the native D24 samples.
        if (!reversed && p.lodWaterHeight && p.repairWaterHorizon && p.cameraWorldPos.z > *p.lodWaterHeight) {
            const auto inv = XMMatrixInverse(&det, XMLoadFloat4x4(&p.viewProj));
            const auto plane = XMVectorSet(0.f, 0.f, 1.f, p.posAdjust.z - *p.lodWaterHeight);
            XMFLOAT4 eq;
            XMStoreFloat4(&eq, XMVector4Transform(plane, XMMatrixTranspose(inv)));
            if (std::isfinite(eq.x) && std::isfinite(eq.y) && std::isfinite(eq.z) && std::isfinite(eq.w) &&
                std::abs(eq.z) > 1.e-6f) {
                // D24 rounding and LOD tile offsets account for up to three
                // codes in the Solitude captures. Allow one more for projection.
                c.lodWaterDepth = {-eq.x / eq.z, -eq.y / eq.z, -eq.w / eq.z, 4.f / 16777215.f};
            }
        }
        // Elevated rivers and lakes. The shader takes the view ray from the private surface at the same pixel,
        // which assumes that camera-relative coordinates start at the eye. They do in Skyrim's world pass.
        // Transforming the game's distant water in float32 moves it by up to 5 D24 steps for some camera directions.
        // Rounding on both sides can add 2. Eight steps are 3 units of distance at 10,000 units.
        double waterA{}, waterB{};
        if (!reversed && m_cellWater && p.repairWaterHorizon && PerspectiveDepth(p.viewProj, waterA, waterB) && waterB < 0 &&
            std::abs(p.cameraWorldPos.x - p.posAdjust.x) < 0.05f && std::abs(p.cameraWorldPos.y - p.posAdjust.y) < 0.05f &&
            std::abs(p.cameraWorldPos.z - p.posAdjust.z) < 0.05f) {
            c.cellWaterEye = {p.posAdjust.x, p.posAdjust.y, p.posAdjust.z, 8.f / 16777215.f};
            c.cellWaterDepth = {float(waterA - 1.0), float(waterB), 0.f, 0.f};
        }
        c.skyCurUnjitteredRel = IsZeroMatrix(p.viewProjUnjittered) ? p.viewProj : p.viewProjUnjittered;
        const XMFLOAT4X4& prev = IsZeroMatrix(p.prevViewProjUnjittered) ? c.skyCurUnjitteredRel : p.prevViewProjUnjittered;
        // prevClip = (rel + posAdjust - prevPosAdjust) * prevViewProj
        c.skyPrevUnjitteredRel = PreTranslate(prev, { p.posAdjust.x - p.prevPosAdjust.x, p.posAdjust.y - p.prevPosAdjust.y,
                                                      p.posAdjust.z - p.prevPosAdjust.z });
        if (IsZeroMatrix(p.view)) {
            XMStoreFloat4x4(&c.worldToView, XMMatrixIdentity());
        } else {
            c.worldToView = p.view;
            // Skyrim encodes normals with positive view Z toward the eye.
            // Clip W increases away from the eye. Compare the two axes so
            // both forward-positive game views and RH replay views work.
            const auto& clip = p.viewProj;
            const float direction = p.view._13 * clip._14 + p.view._23 * clip._24 + p.view._33 * clip._34;
            if (direction > 0.0f) {
                c.worldToView._13 *= -1.0f;
                c.worldToView._23 *= -1.0f;
                c.worldToView._33 *= -1.0f;
            }
        }
        c.viewportOrigin[0] = p.viewport.TopLeftX;
        c.viewportOrigin[1] = p.viewport.TopLeftY;
        c.viewportSize[0] = p.viewport.Width;
        c.viewportSize[1] = p.viewport.Height;
        const bool scaledView = p.viewport.TopLeftX == 0 && p.viewport.TopLeftY == 0 &&
                                p.distantRenderScale >= 0.5f && p.distantRenderScale < 1.0f;
        c.sourceScale[0] = scaledView ? static_cast<float>(m_viewW) / p.viewport.Width : 1.0f;
        c.sourceScale[1] = scaledView ? static_cast<float>(m_viewH) / p.viewport.Height : 1.0f;
        c.maxDepth = reversed ? 1.f : 1.f - kSkyDepthMargin;
        c.minDepth = reversed ? kSkyDepthMargin : 0.f;
        double sceneA{}, sceneB{}, privateA{}, privateB{};
        const bool wantNearShade = p.nativeNearShadows && p.nativeNearShadows->active &&
                                   p.nativeNearShadows->primarySrv && p.nativeNearShadows->cascadeCount > 0u &&
                                   ComputeNearShadowStrength(p.screenShadow, p.enbShadingActive, p.sunDir, p.sunColor,
                                                             p.skyAmbient, p.groundAmbient) > 0.f &&
                                   m_psScreenShadeNear && m_nearShadowCb && m_samplerShadowCmp;
        const bool shade = (p.screenShadow > 0.f || p.screenOcclusion > 0.f || wantNearShade) && !p.isWaterReflection && !p.isWorldMap && !m_native.overlays &&
                           m_psScreenShade && m_bsMultiply && c.sourceScale[0] == 1.f && c.sourceScale[1] == 1.f &&
                           p.viewport.TopLeftX == 0.f && p.viewport.TopLeftY == 0.f &&
                           p.viewport.Width == float(m_viewW) && p.viewport.Height == float(m_viewH) &&
                           PerspectiveDepth(viewProjRelRevZ, privateA, privateB) &&
                           SceneDepthProjection(p, sceneA, sceneB, false);
        if (shade) {
            XMFLOAT3 sun;
            XMStoreFloat3(&sun, XMVector3Normalize(XMLoadFloat3(&p.sunDir)));
            c.screenShade = {p.screenShadow, p.screenOcclusion, float(sceneA), float(sceneB)};
            c.screenSun = {sun.x, sun.y, sun.z, p.projY * p.viewport.Height * 0.5f};
            const bool sunMap = m_frame.hasDistantSun && m_distantSun.valid;
            // The map only tells what covers a place from above while the sun is high.
            const float high = std::clamp((sun.z - 0.35f) / 0.4f, 0.f, 1.f);
            c.privateDepth = {float(privateA), float(privateB), sunMap ? 1.f : 0.f, sunMap ? p.skyCover * high * high * (3.f - 2.f * high) : 0.f};
            if (sunMap) {
                c.shadeSun = m_frame.distantSun;
                for (auto* row : {&c.shadeSun.x, &c.shadeSun.y, &c.shadeSun.z})
                    row->w += row->x * p.posAdjust.x + row->y * p.posAdjust.y + row->z * p.posAdjust.z;
            }
        }
        if (p.mainRTV) {
            D3D11_RENDER_TARGET_VIEW_DESC colorDesc{};
            p.mainRTV->GetDesc(&colorDesc);
            c.padding[0] = (colorDesc.Format == DXGI_FORMAT_R11G11B10_FLOAT) ? 1u : 0u;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const bool constantsReady = SUCCEEDED(m_context->Map(m_compositeCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped));
        if (constantsReady) {
            std::memcpy(mapped.pData, &c, sizeof(c));
            m_context->Unmap(m_compositeCb.Get(), 0);
        }
        if (shade && constantsReady) ShadeDistantColor(p);

        ID3D11RenderTargetView* rtvs[4] = { p.mainRTV };
        UINT count = 1;
        if (p.normalRTV) {
            rtvs[count++] = p.normalRTV;
        }
        if (p.motionRTV) {
            rtvs[count++] = p.motionRTV;
        }
        const bool owned = constantsReady && PrepareOwnership(p);
        if (m_inspection.ready && !m_native.overlays && owned) {
            m_inspection.owned = true;
            m_inspection.scene.Reset(); // ownership already includes the native tie decision
        }
        m_fogBackdropReady = owned && p.blendNearFog && CaptureFogBackdrop(p);
        if (owned)
            rtvs[count++] = m_ownedRtv.Get();
        // Only independent copies can safely follow the main depth decision.
        // Keep the usual sequence for partial or shared targets.
        const bool separateCopies = [&] {
            if (!p.postZCopyDSV || !p.mainCopyDSV || !p.skyrimDSV || !p.mainCopyRTV || !p.mainRTV)
                return false;
            // Separate views can alias a texture. Preserve the old order for
            // any overlap, even when views address different subresources.
            auto resource = [](ID3D11View* v) {
                ComPtr<ID3D11Resource> r;
                v->GetResource(&r);
                return r;
            };
            const auto post = resource(p.postZCopyDSV);
            const auto copy = resource(p.mainCopyDSV);
            const auto main = resource(p.skyrimDSV);
            if (!post || !copy || !main || post == copy || post == main || copy == main)
                return false;
            const auto colorCopy = resource(p.mainCopyRTV);
            if (!colorCopy)
                return false;
            for (UINT i = 0; i < count; ++i)
                if (colorCopy == resource(rtvs[i]))
                    return false;
            return true;
        }();
        // Where the main MRT records ownership, use the exact depth winners
        // to update both copies. Otherwise keep the existing depth-first path.
        const bool copyWinners = separateCopies && owned;
        if (owned && reversed) {
            // CS handles fog itself. Avoid the D24-only backdrop repair
            // and release its borrowed views before the image pass.
            m_lateColor.Reset();
            m_latePostZ.Reset();
            m_lateSceneDepth.Reset();
        }
        const bool depthFirst = separateCopies && !copyWinners;
        m_nativeTiesActive = p.preserveNativeDepthTies && constantsReady && separateCopies && PrepareNativeTies(p);
        if (depthFirst)
            m_context->OMSetRenderTargets(0, nullptr, p.postZCopyDSV);
        else
            m_context->OMSetRenderTargets(count, rtvs, p.skyrimDSV);
        m_context->OMSetDepthStencilState(p.skyrimDSV ? sceneTest : m_dsDisabled.Get(), 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        // Objects on their way out carry their weight in the private alpha. The copies blend the same way.
        const bool dissolve = m_bsDissolve && (m_frame.geometryOptions & 64u) != 0u;
        m_context->OMSetBlendState(dissolve ? m_bsDissolve.Get() : m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        m_context->RSSetViewports(1, &p.viewport);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        auto& unownedShaders = m_nativeTiesActive ? m_psNativeTies : m_psComposite;
        auto& ownedShaders = m_nativeTiesActive ? m_psNativeTiesWithOwnership : m_psWithOwnership;
        auto& shaders = owned ? ownedShaders : unownedShaders;
        auto* depthPS = m_nativeTiesActive ? m_psNativeTieDepth.Get() : m_psDepthCopy.Get();
        auto* mainPS = shaders[p.normalRTV ? 1 : 0][p.motionRTV ? 1 : 0].Get();
        m_context->PSSetShader(depthFirst ? depthPS : mainPS, nullptr, 0);
        ID3D11ShaderResourceView* srvs[3] = { m_distantColorSrv.Get(), m_distantNormalSrv.Get(), m_depthSrv.Get() };
        m_context->PSSetShaderResources(0, 3, srvs);
        if (m_nativeTiesActive)
            m_context->PSSetShaderResources(5, 1, m_packedMaskSrv.GetAddressOf());
        ID3D11Buffer* cb = m_compositeCb.Get();
        m_context->PSSetConstantBuffers(0, 1, &cb);
        m_context->Draw(3, 0);

        // Each copy still tests the candidate against its own depth. Detach
        // the main MRTs before sampling the private ownership surface.
        if (p.mainCopyRTV || p.mainCopyDSV) {
            ID3D11RenderTargetView* copyRtv[1] = { p.mainCopyRTV };
            m_context->OMSetRenderTargets(p.mainCopyRTV ? 1u : 0u, p.mainCopyRTV ? copyRtv : nullptr, p.mainCopyDSV);
            m_context->OMSetDepthStencilState(p.mainCopyDSV ? sceneTest : m_dsDisabled.Get(), 0);
            if (copyWinners)
                m_context->PSSetShaderResources(3, 1, m_ownedSrv.GetAddressOf());
            auto* copyPS = copyWinners ? m_psVisibleCopy.Get() : unownedShaders[0][0].Get();
            m_context->PSSetShader(p.mainCopyRTV ? copyPS : depthPS, nullptr, 0);
            m_context->Draw(3, 0);
        }
        if (depthFirst) {
            m_context->OMSetRenderTargets(count, rtvs, p.skyrimDSV);
            m_context->PSSetShader(mainPS, nullptr, 0);
            m_context->Draw(3, 0);
        } else if (p.postZCopyDSV && p.postZCopyDSV != p.mainCopyDSV) {
            m_context->OMSetRenderTargets(0, nullptr, p.postZCopyDSV);
            m_context->OMSetDepthStencilState(sceneTest, 0);
            if (copyWinners) {
                ID3D11ShaderResourceView* depthSrvs[2] = { m_ownedSrv.Get(), p.skyrimDepthSRV };
                m_context->PSSetShaderResources(3, 2, depthSrvs);
                m_context->PSSetShaderResources(11, 1, m_cellWater.GetAddressOf());
            }
            m_context->PSSetShader(copyWinners ? m_psVisibleDepth.Get() : m_psDepthCopy.Get(), nullptr, 0);
            m_context->Draw(3, 0);
            if (copyWinners) {
                ID3D11ShaderResourceView* none = nullptr;
                m_context->PSSetShaderResources(11, 1, &none);
            }
        }

        ID3D11ShaderResourceView* nullSrvs[5] = {};
        m_context->PSSetShaderResources(0, copyWinners ? 5 : 3, nullSrvs);
        if (m_nativeTiesActive)
            m_context->PSSetShaderResources(5, 1, nullSrvs);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        double depthA{}, depthB{};
        if (p.smoothCellHandoff && copyWinners && p.mainFrameNumber && !p.fullGeometry &&
            p.cellVisibleBitmask.size() == kCellMaskWords && CompatibleSurfaceViews(p, depthA, depthB)) {
            TransitionCells(p, float(depthA), float(depthB));
        } else if (m_cellHistory.srv) {
            m_cellHistory = {};
        }
        m_context->VSSetShader(nullptr, nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
    }

    bool D3D11NaniteRenderer::EnsurePackedMask(UINT width, UINT height)
    {
        if (width != m_maskWidth || height != m_maskHeight) {
            m_packedMaskSrv.Reset();
            m_packedMaskUav.Reset();
            m_maskWidth = width;
            m_maskHeight = height;
            m_maskUnavailable = false;
        }
        if (m_maskUnavailable)
            return false;
        if (!m_packedMaskSrv) {
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = (width + 1u) / 2u;
            desc.Height = (height + 1u) / 2u;
            desc.Format = DXGI_FORMAT_R8_UINT;
            desc.ArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            ComPtr<ID3D11Texture2D> texture;
            ComPtr<ID3D11ShaderResourceView> srv;
            ComPtr<ID3D11UnorderedAccessView> uav;
            UINT support = 0;
            constexpr UINT required = D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW |
                                      D3D11_FORMAT_SUPPORT_SHADER_LOAD | D3D11_FORMAT_SUPPORT_TEXTURE2D;
            if (FAILED(m_device->CheckFormatSupport(desc.Format, &support)) || (support & required) != required ||
                FAILED(m_device->CreateTexture2D(&desc, nullptr, &texture)) ||
                FAILED(m_device->CreateShaderResourceView(texture.Get(), nullptr, &srv)) ||
                FAILED(m_device->CreateUnorderedAccessView(texture.Get(), nullptr, &uav))) {
                m_maskUnavailable = true; // Fall back to the original composite and full fog snapshot.
                return false;
            }
            m_packedMaskSrv = std::move(srv);
            m_packedMaskUav = std::move(uav);
        }
        return true;
    }

    void D3D11NaniteRenderer::DispatchPackedMask(ID3D11ComputeShader* shader, ID3D11ShaderResourceView* const (&inputs)[6])
    {
        // A missing dispatch must never authorize a decision from the other pass.
        constexpr UINT zero[4]{};
        m_context->ClearUnorderedAccessViewUint(m_packedMaskUav.Get(), zero);
        m_context->CSSetShader(shader, nullptr, 0);
        m_context->CSSetShaderResources(0, 6, inputs);
        m_context->CSSetUnorderedAccessViews(0, 1, m_packedMaskUav.GetAddressOf(), nullptr);
        m_context->Dispatch((m_maskWidth + 15u) / 16u, (m_maskHeight + 15u) / 16u, 1);
        ID3D11UnorderedAccessView* unbound = nullptr;
        ID3D11ShaderResourceView* empty[6]{};
        m_context->CSSetUnorderedAccessViews(0, 1, &unbound, nullptr);
        m_context->CSSetShaderResources(0, 6, empty);
        m_context->CSSetShader(nullptr, nullptr, 0);
    }

    bool D3D11NaniteRenderer::CaptureFogMask(ID3D11ShaderResourceView* color, ID3D11Resource* expected)
    {
        if (!m_fogMaskFits || !m_ownedSrv || !m_distantColorSrv || !m_psMaskedFog || !m_csCompareRGB)
            return false;
        ComPtr<ID3D11Resource> resource;
        color->GetResource(&resource);
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        color->GetDesc(&view);
        if (resource.Get() != expected || !IsSupportedHdrTarget(view.Format) ||
            view.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D || view.Texture2D.MostDetailedMip ||
            !EnsurePackedMask(m_ownedWidth, m_ownedHeight))
            return false;
        m_context->CSSetConstantBuffers(0, 1, m_compositeCb.GetAddressOf());
        ID3D11ShaderResourceView* inputs[] = {m_distantColorSrv.Get(), nullptr, nullptr, m_ownedSrv.Get(), nullptr, color};
        DispatchPackedMask(m_csCompareRGB.Get(), inputs);
        ID3D11Buffer* noCb = nullptr;
        m_context->CSSetConstantBuffers(0, 1, &noCb);
        return true;
    }

    bool D3D11NaniteRenderer::CaptureBeforeFog(ID3D11RenderTargetView* color, ID3D11ShaderResourceView* deferredColor)
    {
        // The view moves from armed to captured to consumed. A failed copy
        // attempt, a duplicate or another main pass invalidates the old pixels.
        m_capturedColor.Reset();
        m_maskedFog = false;
        auto expected = std::move(m_lateColor);
        if (!color || expected.Get() != color || !m_latePostZ || !m_context || !m_device)
            return false;
        ComPtr<ID3D11Resource> resource;
        ComPtr<ID3D11Texture2D> src;
        color->GetResource(&resource);
        if (!resource || FAILED(resource.As(&src)))
            return false;
        D3D11_TEXTURE2D_DESC d{};
        src->GetDesc(&d);
        const bool hdr16 = d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT || d.Format == DXGI_FORMAT_R16G16B16A16_TYPELESS;
        const bool hdr11 = d.Format == DXGI_FORMAT_R11G11B10_FLOAT;
        if ((!hdr16 && !hdr11) ||
            d.Width != m_ownedWidth || d.Height != m_ownedHeight || d.SampleDesc.Count != 1 || d.ArraySize != 1)
            return false;
        if (deferredColor && CaptureFogMask(deferredColor, resource.Get())) {
            m_capturedColor = std::move(expected);
            m_maskedFog = true;
            return true;
        }
        const DXGI_FORMAT copyFormat = hdr11 ? DXGI_FORMAT_R11G11B10_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT;
        if (!m_beforeFog || m_beforeFogFormat != copyFormat) {
            m_beforeFog.Reset();
            m_beforeFogSrv.Reset();
            m_beforeFogFormat = DXGI_FORMAT_UNKNOWN;
            d.Format = copyFormat;
            d.MipLevels = 1;
            d.Usage = D3D11_USAGE_DEFAULT;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.CPUAccessFlags = d.MiscFlags = 0;
            ComPtr<ID3D11Texture2D> texture;
            ComPtr<ID3D11ShaderResourceView> view;
            if (FAILED(m_device->CreateTexture2D(&d, nullptr, &texture)) ||
                FAILED(m_device->CreateShaderResourceView(texture.Get(), nullptr, &view)))
                return false;
            m_beforeFog = std::move(texture);
            m_beforeFogSrv = std::move(view);
            m_beforeFogFormat = copyFormat;
        }
        m_context->CopySubresourceRegion(m_beforeFog.Get(), 0, 0, 0, 0, src.Get(), 0, nullptr);
        m_capturedColor = std::move(expected);
        return true;
    }

    bool D3D11NaniteRenderer::RepairWaterHorizon(ID3D11RenderTargetView* color, ID3D11DepthStencilView* depth,
                                                const D3D11_VIEWPORT& viewport, ID3D11ShaderResourceView* postZ,
                                                const NativeFogInput* fog)
    {
        auto captured = std::move(m_capturedColor);
        const bool masked = std::exchange(m_maskedFog, false);
        const bool backdrop = std::exchange(m_fogBackdropReady, false);
        auto sceneDepth = std::move(m_lateSceneDepth);
        auto expectedPost = std::move(m_latePostZ);
        if (!color || captured.Get() != color || !depth || !postZ || !sceneDepth ||
            (masked ? (!fog || !m_packedMaskSrv || !m_psMaskedFog) : !m_beforeFogSrv) ||
            !expectedPost || !m_context || !m_distantColorSrv || !m_psWaterHorizon || !m_ownedSrv)
            return false;
        ComPtr<ID3D11Resource> current, original, sampled;
        depth->GetResource(&current);
        sceneDepth->GetResource(&original);
        postZ->GetResource(&sampled);
        D3D11_SHADER_RESOURCE_VIEW_DESC d{};
        postZ->GetDesc(&d);
        if (current.Get() != original.Get() || sampled.Get() != expectedPost.Get() ||
            d.ViewDimension != D3D11_SRV_DIMENSION_TEXTURE2D || d.Texture2D.MostDetailedMip ||
            (d.Format != DXGI_FORMAT_R24_UNORM_X8_TYPELESS && d.Format != DXGI_FORMAT_R32_FLOAT))
            return false;
        // A requested match means the main pass deferred fog. Never replace
        // finished native color with raw RGB if its inputs are unavailable.
        bool matchFog = false;
        const bool enbFade = fog && fog->constants.sunViewAmount.w > 0.f;
        const bool blendNear = backdrop && enbFade;
        if (fog && m_imageFogCb && m_psImageFog && fog->views[0] && fog->views[1] && fog->views[2] && fog->views[3]) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            if (SUCCEEDED(m_context->Map(m_imageFogCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
                auto constants = fog->constants;
                // Limit trust in the native background to the first two cell widths.
                constants.ambientBase.w = blendNear ? 8192.f : 0.f;
                std::memcpy(mapped.pData, &constants, sizeof(constants));
                m_context->Unmap(m_imageFogCb.Get(), 0);
                matchFog = true;
            }
        }
        if (fog && !matchFog)
            return false;
        // Use the winning pixels recorded by the main depth test. Sample depth
        // only after detaching the DSV so newer foreground surfaces are protected.
        m_context->OMSetRenderTargets(1, &color, nullptr);
        m_context->OMSetDepthStencilState(m_dsDisabled.Get(), 0);
        const bool dissolve = m_bsDissolve && (m_frame.geometryOptions & 64u) != 0u;
        const bool useBlend = blendNear || dissolve || enbFade;
        if (useBlend && !m_bsNearFog)
            return false;
        m_context->OMSetBlendState(useBlend ? m_bsNearFog.Get() : m_bsWaterHorizon.Get(), nullptr, 0xFFFFFFFFu);
        m_context->RSSetViewports(1, &viewport);
        m_context->RSSetState(m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_vsFullscreen.Get(), nullptr, 0);
        auto* pixel = masked ? m_psMaskedFog.Get() : (matchFog ? m_psImageFog.Get() : m_psWaterHorizon.Get());
        m_context->PSSetShader(pixel, nullptr, 0);
        ID3D11ShaderResourceView* srvs[7] = {m_distantColorSrv.Get(), nullptr, blendNear ? m_fogBackdropSrv.Get() : nullptr, m_ownedSrv.Get(),
                                             sceneDepth.Get(), masked ? m_packedMaskSrv.Get() : m_beforeFogSrv.Get(), postZ};
        m_context->PSSetShaderResources(0, 7, srvs);
        // PS b0 was replaced during the live image-space draw on LoreRim.
        m_context->PSSetConstantBuffers(7, 1, m_compositeCb.GetAddressOf());
        if (matchFog) {
            m_context->PSSetSamplers(0, 1, m_samplerLinearWrap.GetAddressOf());
            m_context->PSSetConstantBuffers(8, 1, m_imageFogCb.GetAddressOf());
            m_context->PSSetShaderResources(7, 4, fog->views);
        }
        m_context->Draw(3, 0);
        ID3D11ShaderResourceView* empty[11]{};
        m_context->PSSetShaderResources(0, matchFog ? 11u : 7u, empty);
        if (matchFog) {
            ID3D11SamplerState* sampler = nullptr;
            m_context->PSSetSamplers(0, 1, &sampler);
        }
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        m_context->VSSetShader(nullptr, nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
        return true;
    }

    XMFLOAT3 D3D11NaniteRenderer::EyeFromViewProj(const XMFLOAT4X4& M)
    {
        // The eye is the point whose clip x, y and w all vanish: solve rows {x, y, w} of [e, 1] * M = 0.
        const double a[3][3] = {
            { M.m[0][0], M.m[1][0], M.m[2][0] },
            { M.m[0][1], M.m[1][1], M.m[2][1] },
            { M.m[0][3], M.m[1][3], M.m[2][3] },
        };
        const double b[3] = { -static_cast<double>(M.m[3][0]), -static_cast<double>(M.m[3][1]), -static_cast<double>(M.m[3][3]) };
        auto det3 = [](const double m[3][3]) {
            return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                   m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        };
        const double d = det3(a);
        if (std::abs(d) < 1e-30) {
            return { 0.0f, 0.0f, 0.0f };
        }
        float out[3];
        for (int k = 0; k < 3; ++k) {
            double m[3][3];
            for (int r = 0; r < 3; ++r) {
                for (int col = 0; col < 3; ++col) {
                    m[r][col] = col == k ? b[r] : a[r][col];
                }
            }
            out[k] = static_cast<float>(det3(m) / d);
        }
        return { out[0], out[1], out[2] };
    }

    bool D3D11NaniteRenderer::ProjectionKeepsCounterClockwise(const XMFLOAT4X4& viewProj, const XMFLOAT3& eye)
    {
        XMVECTOR det;
        const XMMATRIX inv = XMMatrixInverse(&det, XMLoadFloat4x4(&viewProj));
        if (std::abs(XMVectorGetX(det)) < 1e-30f) {
            return false;
        }
        auto unproject = [&](float x, float y) {
            const XMVECTOR h = XMVector4Transform(XMVectorSet(x, y, 0.5f, 1.0f), inv);
            return XMVectorDivide(h, XMVectorSplatW(h));
        };
        // (0,0) -> (0.25,0) -> (0,0.25) is counter-clockwise on screen (NDC x right, y up).
        const XMVECTOR p0 = unproject(0.0f, 0.0f);
        const XMVECTOR p1 = unproject(0.25f, 0.0f);
        const XMVECTOR p2 = unproject(0.0f, 0.25f);
        const XMVECTOR n = XMVector3Cross(XMVectorSubtract(p1, p0), XMVectorSubtract(p2, p0));
        return XMVectorGetX(XMVector3Dot(n, XMVectorSubtract(XMLoadFloat3(&eye), p0))) > 0.0f;
    }

    VideoMemoryBudget D3D11NaniteRenderer::QueryVideoMemory() const
    {
        ComPtr<IDXGIDevice> dxgiDevice;
        ComPtr<IDXGIAdapter> adapter;
        ComPtr<IDXGIAdapter3> adapter3;
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (!m_device || FAILED(m_device.As(&dxgiDevice)) || FAILED(dxgiDevice->GetAdapter(&adapter)) || FAILED(adapter.As(&adapter3)) ||
            FAILED(adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            return {};
        }
        return { info.CurrentUsage, info.Budget };
    }

    namespace
    {
        // Bits per texel. DXGI_FORMAT lists the uncompressed formats by size.
        constexpr std::uint32_t TexelBits(DXGI_FORMAT format)
        {
            const auto upTo = [format](DXGI_FORMAT last) { return format <= last; };
            if (format == DXGI_FORMAT_UNKNOWN) return 0;
            if (upTo(DXGI_FORMAT_R32G32B32A32_SINT)) return 128;
            if (upTo(DXGI_FORMAT_R32G32B32_SINT)) return 96;
            if (upTo(DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)) return 64;
            if (upTo(DXGI_FORMAT_X24_TYPELESS_G8_UINT)) return 32;
            if (upTo(DXGI_FORMAT_R16_SINT)) return 16;
            if (upTo(DXGI_FORMAT_A8_UNORM)) return 8;
            if (upTo(DXGI_FORMAT_R1_UNORM)) return 1;
            if (upTo(DXGI_FORMAT_R9G9B9E5_SHAREDEXP)) return 32;
            if (upTo(DXGI_FORMAT_G8R8_G8B8_UNORM)) return 16;
            if (upTo(DXGI_FORMAT_BC1_UNORM_SRGB)) return 4;
            if (upTo(DXGI_FORMAT_BC3_UNORM_SRGB)) return 8;
            if (upTo(DXGI_FORMAT_BC4_SNORM)) return 4;
            if (upTo(DXGI_FORMAT_BC5_SNORM)) return 8;
            if (upTo(DXGI_FORMAT_B5G5R5A1_UNORM)) return 16;
            if (upTo(DXGI_FORMAT_B8G8R8X8_UNORM_SRGB)) return 32;
            if (upTo(DXGI_FORMAT_BC7_UNORM_SRGB)) return 8;
            return format == DXGI_FORMAT_B4G4R4A4_UNORM ? 16 : 0; // Video formats are never ours.
        }
        constexpr bool BlockCompressed(DXGI_FORMAT f)
        {
            return (f >= DXGI_FORMAT_BC1_TYPELESS && f <= DXGI_FORMAT_BC5_SNORM) ||
                   (f >= DXGI_FORMAT_BC6H_TYPELESS && f <= DXGI_FORMAT_BC7_UNORM_SRGB);
        }
    }

    std::uint64_t VideoMemoryBytes(ID3D11Resource* resource)
    {
        ComPtr<ID3D11Buffer> buffer;
        if (resource && SUCCEEDED(resource->QueryInterface(IID_PPV_ARGS(&buffer)))) {
            D3D11_BUFFER_DESC d{};
            buffer->GetDesc(&d);
            return d.Usage == D3D11_USAGE_STAGING ? 0u : d.ByteWidth;
        }
        ComPtr<ID3D11Texture2D> texture;
        if (!resource || FAILED(resource->QueryInterface(IID_PPV_ARGS(&texture)))) return 0;
        D3D11_TEXTURE2D_DESC d{};
        texture->GetDesc(&d);
        if (d.Usage == D3D11_USAGE_STAGING) return 0;
        std::uint64_t texels = 0;
        for (UINT m = 0; m < d.MipLevels; ++m) {
            std::uint64_t w = std::max(1u, d.Width >> m), h = std::max(1u, d.Height >> m);
            if (BlockCompressed(d.Format)) {
                w = (w + 3u) & ~3ull;
                h = (h + 3u) & ~3ull;
            }
            texels += w * h;
        }
        return texels * TexelBits(d.Format) / 8u * d.ArraySize * d.SampleDesc.Count;
    }

    VideoMemoryUse D3D11NaniteRenderer::MeasureVideoMemory() const
    {
        VideoMemoryUse use;
        std::vector<ID3D11Resource*> seen; // all held by this renderer or its caller
        const auto resource = [&](std::uint64_t& bytes, ID3D11Resource* r) {
            if (!r || std::ranges::find(seen, r) != seen.end()) return;
            seen.push_back(r);
            bytes += VideoMemoryBytes(r);
        };
        const auto view = [&](std::uint64_t& bytes, ID3D11View* v) {
            ComPtr<ID3D11Resource> r;
            if (v) v->GetResource(&r);
            resource(bytes, r.Get());
        };
        const auto buffers = [&](std::uint64_t& bytes, std::initializer_list<const GpuBuffer*> list) {
            for (const auto* b : list) resource(bytes, b->buffer.Get());
        };
        buffers(use.geometry, { &m_vertices, &m_triangles,
                                &m_decodedCache.compressedVramWords, &m_decodedCache.compressedClusterMeta,
                                &m_decodedCache.compressedCanopies });
        buffers(use.scene, { &m_clusters, &m_groups, &m_assets, &m_levels, &m_sortedGroups, &m_instances, &m_instanceBounds,
                             &m_materials, &m_cellMask, &m_residency, &m_streamUploadCmds, &m_streamBitstreamCmds, &m_streamUploadData,
                             &m_bvhNodes, &m_bvhRoots, &m_assetBvhMeta, &m_bvhIndirectArgs, &m_bvhStats });
        for (auto* v : { m_diffuseAtlasSrv.Get(), m_overflowAtlasSrv.Get() }) view(use.diffuse, v);
        if (m_materialStream) use.diffuse += m_materialStream->BankAllocatedBytes();
        for (auto* v : { m_normalAtlasSrv.Get(), m_normalOverflowSrv.Get() }) view(use.normals, v);
        view(use.glow, m_glowAtlasSrv.Get());
        buffers(use.grass, { &m_grassVertices, &m_grassIndices, &m_grassMeshes, &m_grassYawBounds, &m_grassInstances,
                             &m_grassDescriptors, &m_grassCellMask, &m_grassVisible, &m_grassArgs, &m_grassStats });
        resource(use.grass, m_grassIndexBuffer.Get());
        view(use.grass, m_grass.lodTexture.Get());
        buffers(use.work, { &m_workState, &m_stats, &m_candidates, &m_clusterScratch, &m_phase2Instances, &m_indirectArgs,
                            &m_visibleTris, &m_swSurvivors,
                            &m_decodedCache.clusterCacheSlot, &m_decodedCache.clusterTouchStamp,
                            &m_decodedCache.slotOwner, &m_decodedCache.slotLastUsedEpoch,
                            &m_decodedCache.missList, &m_decodedCache.victimSlots,
                            &m_decodedCache.decodeCmds, &m_decodedCache.cacheState,
                            &m_decodedCache.indirectArgs });
        resource(use.work, m_decodedCache.surveyOverflowScratch.Get());

        for (ID3D11Resource* r : std::initializer_list<ID3D11Resource*>{ m_colorTex.Get(), m_distantColorTex.Get(), m_distantNormalTex.Get(),
                                                                         m_depthTex.Get(), m_hiz[0].tex.Get(), m_hiz[1].tex.Get(), m_beforeFog.Get(), m_unifiedVisIdTex.Get() })
            resource(use.targets, r);
        buffers(use.targets, { &m_visDepth, &m_visPayload, &m_visPacked, &m_visTileLists, &m_visTileCounts, &m_visTileDrawArgs });
        for (auto* v : { m_inspection.srv.Get(), m_ownedSrv.Get(), m_fogBackdropSrv.Get(), m_packedMaskSrv.Get(), m_cellHistory.srv.Get() })
            view(use.targets, v);
        for (const auto& t : m_native.targets) view(use.targets, t.srv.Get());

        buffers(use.other, { &m_fx.vertices, &m_fx.materials, &m_sunCasterCells });
        for (ID3D11Resource* r : std::initializer_list<ID3D11Resource*>{ m_fx.indexBuffer.Get(), m_fx.atlasTex.Get(), m_fx.instanceBuffer.Get(),
                                                                         m_fallbackAtlasTex.Get(), m_fallbackGlowTex.Get() })
            resource(use.other, r);
        for (auto* v : { m_distantSun.srv.Get(), m_lampGrid.Get(), m_specular.Get(), m_specularOverflow.Get(), m_cellWater.Get(),
                         m_terrainBinding.current, m_terrainBinding.previous,
                         m_terrain ? m_terrain->GrassHeights(nullptr) : nullptr })
            view(use.other, v);
        return use;
    }

    void D3D11NaniteRenderer::Present(bool vsync)
    {
        if (m_swapChain) {
            m_swapChain->Present(vsync ? 1u : 0u, 0u);
        }
    }

    // =========================================================================================
    // Queries / readback
    // =========================================================================================
    std::vector<std::string> D3D11NaniteRenderer::DrainDebugMessages()
    {
        std::vector<std::string> out;
        ComPtr<ID3D11InfoQueue> queue;
        if (!m_device || FAILED(m_device.As(&queue))) {
            return out;
        }
        const UINT64 count = queue->GetNumStoredMessages();
        for (UINT64 i = 0; i < count; ++i) {
            SIZE_T len = 0;
            if (FAILED(queue->GetMessage(i, nullptr, &len)) || len == 0) {
                continue;
            }
            std::vector<std::uint8_t> storage(len);
            auto* msg = reinterpret_cast<D3D11_MESSAGE*>(storage.data());
            if (SUCCEEDED(queue->GetMessage(i, msg, &len)) &&
                (msg->Severity == D3D11_MESSAGE_SEVERITY_CORRUPTION || msg->Severity == D3D11_MESSAGE_SEVERITY_ERROR ||
                 msg->Severity == D3D11_MESSAGE_SEVERITY_WARNING)) {
                out.emplace_back(msg->pDescription, msg->DescriptionByteLength > 0 ? msg->DescriptionByteLength - 1 : 0);
            }
        }
        queue->ClearStoredMessages();
        return out;
    }

    GpuPassTimings GpuPassTimings::FromTimestamps(std::uint64_t frame, bool complete,
        const D3D11_QUERY_DATA_TIMESTAMP_DISJOINT& clock, const std::array<UINT64, 10>& ticks)
    {
        GpuPassTimings tm{};
        tm.frameIndex = frame;
        tm.disjoint = clock.Disjoint != FALSE;
        // Unused passes may have equal timestamps. Reject an empty frame or any
        // backwards step instead of clamping a bad interval into a plausible time.
        if (!complete || tm.disjoint || !clock.Frequency || ticks.front() >= ticks.back() ||
            !std::is_sorted(ticks.begin(), ticks.end())) {
            return tm;
        }
        const double toMs = 1000.0 / static_cast<double>(clock.Frequency);
        auto delta = [&](std::size_t a, std::size_t b) { return static_cast<double>(ticks[b] - ticks[a]) * toMs; };
        tm.phase1CullMs = delta(0, 1);
        tm.phase1DrawMs = delta(1, 2);
        tm.hizBuild1Ms = delta(2, 3);
        tm.phase2CullMs = delta(3, 4);
        tm.phase2DrawMs = delta(4, 5);
        tm.hizBuild2Ms = delta(5, 6);
        tm.landMs = delta(6, 7);
        tm.grassMs = delta(7, 8);
        tm.compositeMs = delta(8, 9);
        tm.totalMs = delta(0, 9);
        tm.valid = true;
        return tm;
    }

    bool D3D11NaniteRenderer::ResolveSlot(QuerySlot& slot, bool blocking)
    {
        if (!slot.pending) {
            return true;
        }

        if (slot.hasTimestamps && !slot.timingsResolved) {
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            HRESULT hr;
            while ((hr = m_context->GetData(slot.disjoint.Get(), &dj, sizeof(dj), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH)) == S_FALSE) {
                if (!blocking) {
                    return false;
                }
                std::this_thread::yield();
            }
            bool complete = hr == S_OK;
            if (!complete) dj = {};
            auto read = [&](ID3D11Query* query, UINT64& tick) {
                while ((hr = m_context->GetData(query, &tick, sizeof(tick), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH)) == S_FALSE) {
                    if (!blocking) return false;
                    std::this_thread::yield();
                }
                complete = complete && hr == S_OK;
                return true;
            };
            std::array<UINT64, 10> t{};
            for (std::size_t i = 0; i < t.size(); ++i) {
                if (!read(slot.stamps[i].Get(), t[i])) return false;
            }
            std::array<UINT64, RasterStampCount> r{};
            if (slot.profileRaster) {
                for (std::size_t i = 0; i < r.size(); ++i) {
                    if (slot.rasterBackend == RasterBackend::Coverage && i != RasterEnd) continue;
                    if (i == ReplayEnd && slot.rasterBackend == RasterBackend::Nvapi) continue;
                    if (slot.unifiedVisBuffer && (i == EmptyBegin || i == EmptyEnd)) continue;
                    if (!read(slot.rasterStamps[i].Get(), r[i])) return false;
                }
                if (slot.rasterBackend == RasterBackend::Coverage) {
                    r[ClearBegin] = r[ClearEnd] = t[1];
                    r[ResolveEnd] = r[ReplayEnd] = r[RasterEnd];
                    r[EmptyBegin] = r[EmptyEnd] = t[9];
                } else {
                    if (slot.rasterBackend == RasterBackend::Nvapi) r[ReplayEnd] = r[RasterEnd];
                    if (slot.unifiedVisBuffer) r[EmptyBegin] = r[EmptyEnd] = t[9];
                }
                complete = complete && std::is_sorted(r.begin(), r.end()) &&
                    t[0] <= r[ClearBegin] && r[ClearEnd] <= t[1] && t[1] <= r[RasterEnd] &&
                    r[ResolveEnd] <= t[2] && t[9] <= r[EmptyBegin];
            }
            slot.timings = GpuPassTimings::FromTimestamps(slot.frameIndex, complete, dj, t);
            auto& tm = slot.timings;
            tm.raster.hardware1Ms = tm.phase1DrawMs;
            tm.raster.hardware2Ms = tm.phase2DrawMs;
            if (tm.valid && slot.profileRaster) {
                auto delta = [&](UINT64 a, UINT64 b) {
                    return static_cast<double>(b - a) * (1000.0 / static_cast<double>(dj.Frequency));
                };
                auto& p = tm.raster;
                p.clearMs = delta(r[ClearBegin], r[ClearEnd]);
                p.software1Ms = delta(t[1], r[RasterEnd]);
                p.replayMs = delta(r[RasterEnd], r[ReplayEnd]);
                p.resolveMs = delta(r[ReplayEnd], r[ResolveEnd]);
                p.hardware1Ms = delta(r[ResolveEnd], t[2]);
                p.emptyMs = delta(r[EmptyBegin], r[EmptyEnd]);
            }
            if (m_virtualTerrain && !slot.retired)
                m_virtualTerrain->ResolveSample(m_context.Get(), slot.frameIndex, slot.timings.valid ? dj.Frequency : 0, t);
            slot.timingsResolved = true;
        }

        if (!slot.statsResolved) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            const HRESULT hr = m_context->Map(slot.statsStaging.Get(), 0, D3D11_MAP_READ, blocking ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
            if (hr == DXGI_ERROR_WAS_STILL_DRAWING) {
                return false;
            }
            GpuFrameStats st{};
            st.frameIndex = slot.frameIndex;
            st.rasterBackend = slot.rasterBackend;
            st.classifiedForRaster = slot.rasterBackend != RasterBackend::Hardware;
            st.nvapi = st.rasterBackend == RasterBackend::Nvapi;
            if (SUCCEEDED(hr)) {
                std::memcpy(st.raw.data(), mapped.pData, sizeof(std::uint32_t) * kStatCount);
                m_context->Unmap(slot.statsStaging.Get(), 0);
                // A window fallback or a queue with no micro clusters
                // emitted only ordinary hardware triangles.
                if (slot.rasterBackend == RasterBackend::Coverage && !st.raw[kStatSoftwareClusters])
                    st.rasterBackend = RasterBackend::Hardware;
                st.valid = true;
            }
            slot.stats = st;
            if (!slot.retired) {
                m_prewarm.CheckGpu(st);
                if (slot.externalMain && (!st.valid || st.OverflowFlags())) {
                    if (slot.isWorldMap) {
                        if (!m_rejectedWorldMap) m_rejectedWorldMap = st;
                    } else if (!m_rejectedMain) {
                        m_rejectedMain = st;
                    }
                }
            }
            slot.statsResolved = true;
        }

        slot.pending = false;
        if (slot.retired || slot.safetyOnly)
            return true;
        if (slot.externalMain && slot.stats.valid && slot.frameIndex >= m_latestMainStats.frameIndex)
            m_latestMainStats = slot.stats;
        if (slot.stats.valid && (!m_latestStats.valid || slot.frameIndex >= m_latestStats.frameIndex)) {
            m_latestStats = slot.stats;
        }
        if (slot.timings.valid && (!m_latestTimings.valid || slot.frameIndex >= m_latestTimings.frameIndex)) {
            m_latestTimings = slot.timings;
        }
        return true;
    }

    void D3D11NaniteRenderer::CollectQueryResults(bool blocking)
    {
        if (m_deferReadbacks && !blocking) return;
        // Poll independently, even on reflections and when a timestamp is
        // still busy. Never write to the head while it awaits CPU readback.
        auto& [head, tail] = m_skippedMain;
        if (head.pending && ResolveSlot(head, blocking) && tail.pending) {
            std::swap(head, tail);
            ResolveSlot(head, blocking);
        }
        // Oldest first so "latest" ends up as the newest resolved frame.
        std::array<QuerySlot*, kQueryRingSize> order{};
        for (std::size_t i = 0; i < kQueryRingSize; ++i) {
            order[i] = &m_querySlots[i];
        }
        std::sort(order.begin(), order.end(), [](const QuerySlot* a, const QuerySlot* b) { return a->frameIndex < b->frameIndex; });
        for (QuerySlot* s : order) {
            if (s->pending && !ResolveSlot(*s, blocking)) {
                break;
            }
        }
    }

    bool D3D11NaniteRenderer::SetRasterBenchmarkMode(bool profile, bool visibilityOnly)
    {
        if (!m_device || m_external || (profile && !m_querySlots.front().rasterStamps.front())) return false;
        m_config.profileRaster = profile;
        m_config.visibilityOnly = visibilityOnly;
        return true;
    }

    bool D3D11NaniteRenderer::ReadbackFrame(std::uint64_t frameIndex, GpuFrameStats& stats, GpuPassTimings& timings)
    {
        stats = {};
        timings = {};
        if (m_external || frameIndex >= m_frameIndex || m_frameIndex - frameIndex > kQueryRingSize) return false;
        QuerySlot& slot = m_querySlots[frameIndex % kQueryRingSize];
        if (slot.retired || slot.frameIndex != frameIndex || (slot.pending && !ResolveSlot(slot, true))) return false;
        stats = slot.stats;
        timings = slot.timings;
        return stats.valid && stats.frameIndex == frameIndex;
    }

    GpuFrameStats D3D11NaniteRenderer::ReadbackLastFrameStats()
    {
        if (m_frameIndex == 0 || m_querySlots[m_lastSlot].retired) {
            return {};
        }
        QuerySlot& slot = m_querySlots[m_lastSlot];
        ResolveSlot(slot, true);
        return slot.stats;
    }

    GpuPassTimings D3D11NaniteRenderer::ReadbackLastFrameTimings()
    {
        if (m_stream.bitstream) {
            ResolveBitstreamTimings(true);
        }
        if (m_stream.compressedVramPool) {
            ResolveDecodedCacheReadbacks(true);
        }
        if (m_frameIndex == 0 || m_querySlots[m_lastSlot].retired) {
            return {};
        }
        QuerySlot& slot = m_querySlots[m_lastSlot];
        ResolveSlot(slot, true);
        return slot.timings;
    }

    bool D3D11NaniteRenderer::ReadbackColorRgba8(std::vector<std::uint32_t>& outPixels)
    {
        if (!m_colorTex) {
            return false;
        }
        D3D11_TEXTURE2D_DESC td{};
        m_colorTex->GetDesc(&td);
        td.BindFlags = 0;
        td.Usage = D3D11_USAGE_STAGING;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        td.MiscFlags = 0;
        ComPtr<ID3D11Texture2D> staging;
        if (FAILED(m_device->CreateTexture2D(&td, nullptr, &staging))) {
            return false;
        }
        m_context->CopyResource(staging.Get(), m_colorTex.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
            return false;
        }
        outPixels.resize(static_cast<std::size_t>(m_width) * m_height);
        for (std::uint32_t y = 0; y < m_height; ++y) {
            std::memcpy(outPixels.data() + static_cast<std::size_t>(y) * m_width,
                static_cast<const std::uint8_t*>(mapped.pData) + static_cast<std::size_t>(y) * mapped.RowPitch, m_width * 4u);
        }
        m_context->Unmap(staging.Get(), 0);
        return true;
    }

    bool D3D11NaniteRenderer::ReadbackDepth(std::vector<float>& outDepth)
    {
        if (!m_depthTex) {
            return false;
        }
        D3D11_TEXTURE2D_DESC td{};
        m_depthTex->GetDesc(&td);
        td.BindFlags = 0;
        td.Usage = D3D11_USAGE_STAGING;
        td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        td.MiscFlags = 0;
        ComPtr<ID3D11Texture2D> staging;
        if (FAILED(m_device->CreateTexture2D(&td, nullptr, &staging))) {
            return false;
        }
        m_context->CopyResource(staging.Get(), m_depthTex.Get());
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
            return false;
        }
        outDepth.resize(static_cast<std::size_t>(m_width) * m_height);
        for (std::uint32_t y = 0; y < m_height; ++y) {
            const auto* row = reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(mapped.pData) + static_cast<std::size_t>(y) * mapped.RowPitch);
            for (std::uint32_t x = 0; x < m_width; ++x) {
                const std::uint32_t v = row[x];
                float d;
                if (m_depthIsReverse) {
                    std::memcpy(&d, &v, 4);
                } else {
                    d = static_cast<float>(v & 0x00FFFFFFu) / 16777215.0f;
                }
                outDepth[static_cast<std::size_t>(y) * m_width + x] = d;
            }
        }
        m_context->Unmap(staging.Get(), 0);
        return true;
    }
    // =========================================================================================
    // GPU paged cluster geometry streaming
    //
    // Unit of residency = one DAG group (all of its clusters). Every root group (no coarser group holds clusters
    // simplified from it) is pinned in a tightly packed region at the start of the vertex / triangle buffers; every
    // other cluster lives in the CPU backing store and is uploaded on demand into a fixed pool of equally sized
    // cluster slots (slotVertices x 32 B + slotTriangles x 4 B), so allocation and eviction are O(1) per cluster.
    //
    // Monotonic residency invariant (CPU-enforced, see ValidateStreamingInvariants):
    //   resident(R) => resident(P) for every parent P of R      (uploads load all missing ancestors first)
    //   evict(G) only while no child of G is resident            (residentChildren == 0)
    // With roots pinned, the GPU cut (NaniteCullCS) equals the static cut on err'(G) = resident ? err(G) : 0, which
    // stays monotonic along every refinement edge, so every root-to-leaf path has exactly one rendered cluster.
    // =========================================================================================
    void D3D11NaniteRenderer::SetGeometryStreaming(std::uint64_t poolBytes, std::uint64_t uploadBudgetBytesPerFrame)
    {
        m_stream.poolBytesSetting = poolBytes;
        m_stream.budgetBytesSetting = std::max<std::uint64_t>(uploadBudgetBytesPerFrame, 64ull << 10u);
    }

    void D3D11NaniteRenderer::ResetStreamingState()
    {
        ResetPrewarm();
        if (m_context && m_stream.mappedData) {
            m_context->Unmap(m_streamUploadData.buffer.Get(), 0);
        }
        if (m_context && m_stream.mappedCmds) {
            m_context->Unmap(m_streamUploadCmds.buffer.Get(), 0);
        }
        if (m_context && m_stream.mappedBitstreamCmds) {
            m_context->Unmap(m_streamBitstreamCmds.buffer.Get(), 0);
        }
        if (m_diskLoader && m_config.nonblockingReadback)
            DiskPageLoader::Retire(std::move(m_diskLoader));
        else
            m_diskLoader.reset();
        const std::uint64_t pool = m_stream.poolBytesSetting;
        const std::uint64_t budget = m_stream.budgetBytesSetting;
        m_stream = StreamingState{};
        m_stream.poolBytesSetting = pool;
        m_stream.budgetBytesSetting = budget;
        m_streamUploadCmds = GpuBuffer{};
        m_streamBitstreamCmds = GpuBuffer{};
        m_streamUploadData = GpuBuffer{};
        m_bitstreamTiming = {};
        m_bitstreamTimingCursor = 0;
        m_bitstreamTimingLastFrame = 0;
        ResetDecodedCacheSceneResources();
        m_streamStats = GeometryStreamingStats{};
    }

    void D3D11NaniteRenderer::ResetDecodedCacheSceneResources()
    {
        m_decodedCache.compressedVramWords = {};
        m_decodedCache.compressedClusterMeta = {};
        m_decodedCache.compressedCanopies = {};
        m_decodedCache.clusterCacheSlot = {};
        m_decodedCache.clusterTouchStamp = {};
        m_decodedCache.slotOwner = {};
        m_decodedCache.slotLastUsedEpoch = {};
        m_decodedCache.missList = {};
        m_decodedCache.victimSlots = {};
        m_decodedCache.decodeCmds = {};
        m_decodedCache.cacheState = {};
        m_decodedCache.indirectArgs = {};
        m_decodedCache.surveyOverflowScratch.Reset();
        m_decodedCache.totalClusters = 0u;
        m_decodedCache.slotVertices = 0u;
        m_decodedCache.slotTriangles = 0u;
        m_decodedCache.totalSlots = 0u;
        m_decodedCache.usableSlots = 0u;
        m_decodedCache.maxMisses = 0u;
        m_decodedCache.totalPoolVertices = 0u;
        m_decodedCache.totalPoolTriangles = 0u;
        m_decodedCache.epoch = 0u;
        m_decodedCache.activePassEpoch = 0u;
        m_decodedCache.clockOffset = 0u;
        m_decodedCache.tier1PinnedWords = 0u;
        m_decodedCache.tier1PoolWords = 0u;
        m_decodedCache.tier1TotalWords = 0u;
        m_decodedCache.decodedCacheBytes = 0ull;
        m_decodedCache.readbackRing = {};
        m_decodedCache.readbackCursor = 0u;
        m_decodedCache.lastTimingFrame = 0u;
    }

    std::uint32_t D3D11NaniteRenderer::AllocateDecodedCacheEpoch()
    {
        if (m_decodedCache.epoch == 0xFFFFFFFFu) {
            if (m_context) {
                const UINT zeros[4] = { 0u, 0u, 0u, 0u };
                if (m_decodedCache.clusterTouchStamp.uav) {
                    m_context->ClearUnorderedAccessViewUint(m_decodedCache.clusterTouchStamp.uav.Get(), zeros);
                }
                if (m_decodedCache.slotLastUsedEpoch.uav) {
                    m_context->ClearUnorderedAccessViewUint(m_decodedCache.slotLastUsedEpoch.uav.Get(), zeros);
                }
            }
            m_decodedCache.epoch = 1u;
            return 1u;
        }
        return ++m_decodedCache.epoch;
    }

    void D3D11NaniteRenderer::UpdateDecodedCacheCB(const DecodedCacheConstants& c)
    {
        if (!m_context || !m_decodedCache.cb) return;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_decodedCache.cb.Get(), 0u, D3D11_MAP_WRITE_DISCARD, 0u, &mapped))) {
            std::memcpy(mapped.pData, &c, sizeof(c));
            m_context->Unmap(m_decodedCache.cb.Get(), 0u);
        }
    }

    void D3D11NaniteRenderer::ResolveDecodedCacheReadbacks(bool blocking)
    {
        if (!m_context || !m_stream.compressedVramPool) return;
        const std::size_t n = m_decodedCache.readbackRing.size();
        for (std::size_t k = 0; k < n; ++k) {
            auto& slot = m_decodedCache.readbackRing[(m_decodedCache.readbackCursor + k) % n];
            if (!slot.pending) continue;

            if (slot.hasTimestamps && slot.disjoint && slot.start && slot.end) {
                D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
                HRESULT hr = S_FALSE;
                do {
                    hr = m_context->GetData(slot.disjoint.Get(), &dj, sizeof(dj), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
                } while (blocking && hr == S_FALSE);
                if (hr != S_OK) continue;
                std::uint64_t t0 = 0, t1 = 0;
                HRESULT hr0 = S_FALSE, hr1 = S_FALSE;
                do {
                    hr0 = m_context->GetData(slot.start.Get(), &t0, sizeof(t0), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
                } while (blocking && hr0 == S_FALSE);
                if (hr0 != S_OK) continue;
                do {
                    hr1 = m_context->GetData(slot.end.Get(), &t1, sizeof(t1), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
                } while (blocking && hr1 == S_FALSE);
                if (hr1 != S_OK) continue;

                if (!slot.retired && !dj.Disjoint && dj.Frequency > 0 && t1 >= t0) {
                    const double ms = static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(dj.Frequency);
                    if (slot.frameIndex > m_decodedCache.lastTimingFrame) {
                        m_decodedCache.lastTimingFrame = slot.frameIndex;
                        m_streamStats.decodedCacheDecodeGpuMsLastFrame = ms;
                    } else if (slot.frameIndex == m_decodedCache.lastTimingFrame) {
                        m_streamStats.decodedCacheDecodeGpuMsLastFrame += ms;
                    }
                    m_streamStats.decodedCacheDecodeGpuMsPeak = std::max(
                        m_streamStats.decodedCacheDecodeGpuMsPeak, m_streamStats.decodedCacheDecodeGpuMsLastFrame);
                }
            }

            if (slot.stateStaging) {
                D3D11_MAPPED_SUBRESOURCE mapped{};
                const HRESULT hr = m_context->Map(slot.stateStaging.Get(), 0u, D3D11_MAP_READ,
                                                  blocking ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
                if (hr == DXGI_ERROR_WAS_STILL_DRAWING) continue;
                if (SUCCEEDED(hr)) {
                    if (!slot.retired) {
                        const auto* words = static_cast<const std::uint32_t*>(mapped.pData);
                        // CacheState words [5..9]: cumulative Hits, Misses, Evictions, Overflows, SlotsUsed.
                        m_streamStats.decodedCacheHits = words[5];
                        m_streamStats.decodedCacheMisses = words[6];
                        m_streamStats.decodedCacheEvictions = words[7];
                        m_streamStats.decodedCacheOverflows = words[8];
                        m_streamStats.decodedCacheSlotsUsed = words[9];
                    }
                    m_context->Unmap(slot.stateStaging.Get(), 0u);
                }
            }
            slot.pending = false;
            slot.retired = false;
        }
    }

    void D3D11NaniteRenderer::FlushDecodedCacheStatsForTests()
    {
        if (!m_context || !m_stream.compressedVramPool || !m_decodedCache.cacheState.buffer) return;
        ResolveDecodedCacheReadbacks(true);
        if (m_decodedCache.readbackRing[0].stateStaging) {
            m_context->CopyResource(m_decodedCache.readbackRing[0].stateStaging.Get(),
                                    m_decodedCache.cacheState.buffer.Get());
            D3D11_MAPPED_SUBRESOURCE mapped{};
            if (SUCCEEDED(m_context->Map(m_decodedCache.readbackRing[0].stateStaging.Get(), 0u,
                                         D3D11_MAP_READ, 0u, &mapped))) {
                const auto* words = static_cast<const std::uint32_t*>(mapped.pData);
                m_streamStats.decodedCacheHits = words[5];
                m_streamStats.decodedCacheMisses = words[6];
                m_streamStats.decodedCacheEvictions = words[7];
                m_streamStats.decodedCacheOverflows = words[8];
                m_streamStats.decodedCacheSlotsUsed = words[9];
                m_context->Unmap(m_decodedCache.readbackRing[0].stateStaging.Get(), 0u);
            }
        }
        RefreshStreamingStats();
    }

    void D3D11NaniteRenderer::EnsureActiveClustersDecoded(bool isSun, bool isSunDag, std::uint32_t phase, bool includeSwSurvivors)
    {
        auto& dc = m_decodedCache;
        if (!m_context || !m_stream.compressedVramPool || !m_csBitstreamDecode || !dc.ShadersReady() ||
            !dc.compressedVramWords.srv || dc.totalClusters == 0u || dc.usableSlots == 0u) {
            return;
        }
        if (dc.activePassEpoch == 0u) {
            dc.activePassEpoch = AllocateDecodedCacheEpoch();
        }
        ResolveDecodedCacheReadbacks(false);

        DecodedCacheTimingSlot* ts = nullptr;
        for (std::size_t k = 0; k < dc.readbackRing.size(); ++k) {
            auto& cand = dc.readbackRing[(dc.readbackCursor + k) % dc.readbackRing.size()];
            if (!cand.pending && cand.stateStaging) {
                ts = &cand;
                dc.readbackCursor = static_cast<std::uint32_t>((dc.readbackCursor + k + 1u) % dc.readbackRing.size());
                break;
            }
        }
        const bool recordTs = ts && m_config.enableTimestamps && ts->disjoint && ts->start && ts->end;
        if (recordTs) {
            m_context->Begin(ts->disjoint.Get());
            m_context->End(ts->start.Get());
        }

        dc.clockOffset = (dc.clockOffset + 997u) % dc.usableSlots;

        DecodedCacheConstants c{};
        c.currentEpoch = dc.activePassEpoch;
        c.totalClusters = dc.totalClusters;
        c.usableSlots = dc.usableSlots;
        c.maxMisses = dc.maxMisses;
        c.slotVertices = dc.slotVertices;
        c.slotTriangles = dc.slotTriangles;
        c.totalPoolVertices = dc.totalPoolVertices;
        c.totalPoolTriangles = dc.totalPoolTriangles;
        c.clockOffset = dc.clockOffset;
        c.passFlags = (isSun ? 1u : 0u) | (isSunDag ? 2u : 0u);
        UpdateDecodedCacheCB(c);

        ID3D11Buffer* dcCb = dc.cb.Get();
        m_context->CSSetConstantBuffers(4, 1, &dcCb);

        ID3D11ShaderResourceView* nullSrvs[8] = {};
        ID3D11UnorderedAccessView* nullUavs[8] = {};

        // Step 1: Reset per-pass transient counters in CacheState.
        ID3D11UnorderedAccessView* resetUav = dc.cacheState.uav.Get();
        m_context->CSSetUnorderedAccessViews(0, 1, &resetUav, nullptr);
        m_context->CSSetShader(dc.csResetPass.Get(), nullptr, 0);
        m_context->Dispatch(1, 1, 1);
        m_context->CSSetUnorderedAccessViews(0, 1, nullUavs, nullptr);

        // Step 2: Collect unique active clusters from each survivor source.
        auto collectSource = [&](ID3D11UnorderedAccessView* countUav, std::uint32_t countByteOffset,
                                 std::uint32_t countCap, ID3D11ShaderResourceView* survivorsSrv, bool isU4) {
            if (!countUav || !survivorsSrv || countCap == 0u) return;
            c.countByteOffset = countByteOffset;
            c.countCap = countCap;
            UpdateDecodedCacheCB(c);

            ID3D11UnorderedAccessView* buildUavs[3] = {
                dc.cacheState.uav.Get(), countUav, dc.indirectArgs.uav.Get()
            };
            m_context->CSSetUnorderedAccessViews(0, 3, buildUavs, nullptr);
            m_context->CSSetShader(dc.csBuildCollectArgs.Get(), nullptr, 0);
            m_context->Dispatch(1, 1, 1);
            m_context->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);

            ID3D11ShaderResourceView* colSrvs[2] = { survivorsSrv, dc.clusterCacheSlot.srv.Get() };
            ID3D11UnorderedAccessView* colUavs[6] = {
                dc.clusterTouchStamp.uav.Get(), dc.slotLastUsedEpoch.uav.Get(),
                dc.missList.uav.Get(), dc.cacheState.uav.Get(),
                m_clusters.uav.Get(), m_stats.uav.Get()
            };
            m_context->CSSetShaderResources(0, 2, colSrvs);
            m_context->CSSetUnorderedAccessViews(0, 6, colUavs, nullptr);
            m_context->CSSetShader(isU4 ? dc.csCollectU4.Get() : dc.csCollectU2.Get(), nullptr, 0);
            m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 0u);
            m_context->CSSetShaderResources(0, 2, nullSrvs);
            m_context->CSSetUnorderedAccessViews(0, 6, nullUavs, nullptr);
        };

        if (isSun) {
            if (isSunDag) {
                // SunSurvivors in m_candidates (uint2), count in WorkState[4] (SDAG_WS_TOTAL_SURVIVORS).
                collectSource(m_workState.uav.Get(), 4u, m_config.candidateCapacity * 2u, m_candidates.srv.Get(), false);
            } else {
                // Legacy SunChunks in m_candidates (uint2), clamped post-CSSunArgs count in SunArgs[4].
                const std::uint32_t chunkLimit = std::min(m_config.candidateCapacity * 2u, 524288u);
                collectSource(m_indirectArgs.uav.Get(), 4u, chunkLimit, m_candidates.srv.Get(), false);
            }
        } else {
            const std::uint32_t survOffset = (phase == 2u) ? 20u : 16u;
            collectSource(m_workState.uav.Get(), survOffset, m_config.survivorCapacity, m_clusterScratch.srv.Get(), true);
            if (includeSwSurvivors && m_swSurvivors.srv) {
                collectSource(m_workState.uav.Get(), 32u, m_config.survivorCapacity * 2u, m_swSurvivors.srv.Get(), false);
            }
        }

        // Step 3: Build indirect args for Scan / Prefix / Assign (0 groups on 0 misses).
        ID3D11UnorderedAccessView* scanArgsUavs[2] = { dc.cacheState.uav.Get(), dc.indirectArgs.uav.Get() };
        m_context->CSSetUnorderedAccessViews(0, 2, scanArgsUavs, nullptr);
        m_context->CSSetShader(dc.csBuildScanArgs.Get(), nullptr, 0);
        m_context->Dispatch(1, 1, 1);
        m_context->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);

        // Step 4: 6-bucket age-ordered LRU victim scan (Count -> Prefix -> Gather).
        ID3D11ShaderResourceView* evictSrvs[2] = { dc.slotOwner.srv.Get(), dc.slotLastUsedEpoch.srv.Get() };
        ID3D11UnorderedAccessView* countUav = dc.cacheState.uav.Get();
        m_context->CSSetShaderResources(0, 2, evictSrvs);
        m_context->CSSetUnorderedAccessViews(0, 1, &countUav, nullptr);
        m_context->CSSetShader(dc.csCountVictims.Get(), nullptr, 0);
        m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 12u);

        m_context->CSSetShader(dc.csPrefixVictims.Get(), nullptr, 0);
        m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 24u);

        ID3D11UnorderedAccessView* gatherUavs[2] = { dc.cacheState.uav.Get(), dc.victimSlots.uav.Get() };
        m_context->CSSetUnorderedAccessViews(0, 2, gatherUavs, nullptr);
        m_context->CSSetShader(dc.csGatherVictims.Get(), nullptr, 0);
        m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 12u);
        m_context->CSSetShaderResources(0, 2, nullSrvs);
        m_context->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);

        // Step 5: Assign victim slots to missed clusters & emit 64 B BitstreamDecodeCmds.
        ID3D11ShaderResourceView* assignSrvs[4] = {
            dc.missList.srv.Get(), dc.victimSlots.srv.Get(),
            dc.compressedClusterMeta.srv.Get(), dc.compressedCanopies.srv.Get()
        };
        ID3D11UnorderedAccessView* assignUavs[7] = {
            dc.clusterCacheSlot.uav.Get(), dc.slotOwner.uav.Get(), dc.slotLastUsedEpoch.uav.Get(),
            m_clusters.uav.Get(), dc.decodeCmds.uav.Get(), dc.cacheState.uav.Get(), m_stats.uav.Get()
        };
        m_context->CSSetShaderResources(0, 4, assignSrvs);
        m_context->CSSetUnorderedAccessViews(0, 7, assignUavs, nullptr);
        m_context->CSSetShader(dc.csAssign.Get(), nullptr, 0);
        m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 36u);
        m_context->CSSetShaderResources(0, 4, nullSrvs);
        m_context->CSSetUnorderedAccessViews(0, 7, nullUavs, nullptr);

        // Step 6: Build exact 1D DecodeIndirectArgs (+ fail-closed sun overflow zeroing).
        ID3D11UnorderedAccessView* decArgsUavs[3] = {
            dc.cacheState.uav.Get(), dc.indirectArgs.uav.Get(), m_indirectArgs.uav.Get()
        };
        m_context->CSSetUnorderedAccessViews(0, 3, decArgsUavs, nullptr);
        m_context->CSSetShader(dc.csBuildDecodeArgs.Get(), nullptr, 0);
        m_context->Dispatch(1, 1, 1);
        m_context->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);

        // Step 7: Decode cache misses into Tier-2 active-cut decoded cache via NaniteBitstreamDecodeCS.
        SetDispatchConstants(0u, { dc.maxMisses });
        ID3D11Buffer* decCbs[2] = { m_frameCb.Get(), m_dispatchCb.Get() };
        m_context->CSSetConstantBuffers(0, 2, decCbs);
        ID3D11ShaderResourceView* decSrvs[2] = { dc.decodeCmds.srv.Get(), dc.compressedVramWords.srv.Get() };
        ID3D11UnorderedAccessView* decUavs[3] = { m_vertices.uav.Get(), m_triangles.uav.Get(), m_clusters.uav.Get() };
        m_context->CSSetShaderResources(0, 2, decSrvs);
        m_context->CSSetUnorderedAccessViews(0, 3, decUavs, nullptr);
        m_context->CSSetShader(m_csBitstreamDecode.Get(), nullptr, 0);
        m_context->DispatchIndirect(dc.indirectArgs.buffer.Get(), 48u);

        m_context->CSSetShaderResources(0, 2, nullSrvs);
        m_context->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
        m_context->CSSetShader(nullptr, nullptr, 0);
        ID3D11Buffer* nullCb = nullptr;
        m_context->CSSetConstantBuffers(4, 1, &nullCb);

        if (ts) {
            if (recordTs) {
                m_context->End(ts->end.Get());
                m_context->End(ts->disjoint.Get());
            }
            m_context->CopyResource(ts->stateStaging.Get(), dc.cacheState.buffer.Get());
            ts->pending = true;
            ts->retired = false;
            ts->hasTimestamps = recordTs;
            ts->frameIndex = m_frameIndex;
        }
        m_dispatchesLastFrame += 10u;
    }

    bool D3D11NaniteRenderer::BuildCompressedVramResources(bool streamingMode,
        std::vector<SnanGpuVertex>& vertices, std::vector<std::uint32_t>& triangles,
        std::vector<SnanGpuCluster>& clusters, const std::vector<SnanGpuGroup>& groups,
        const std::vector<NaniteAssetGpu>& assets, std::vector<SnanDiskSource> assetDisk,
        std::vector<TreeCanopy> canopies, std::vector<PreEncodedBitstreamAsset> preBitstream,
        std::string* outError, bool* outAllocFailed)
    {
        if (outAllocFailed) *outAllocFailed = false;
        StreamingState& st = m_stream;
        auto& dc = m_decodedCache;

        const auto groupCount = static_cast<std::uint32_t>(groups.size());
        const auto clusterCount = static_cast<std::uint32_t>(clusters.size());
        const auto assetCount = static_cast<std::uint32_t>(assets.size());
        if (assetCount >= (1u << 20u)) {
            m_compressedVramFallbackReason = "asset count exceeds 20-bit CompressedClusterMeta limit";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }

        assetDisk.resize(assetCount);
        canopies.resize(assetCount);
        preBitstream.resize(assetCount);
        st.assetDisk = std::move(assetDisk);
        st.canopies = std::move(canopies);
        st.compressedVramPool = true;
        st.bitstream = true;
        st.compact = false;

        std::uint32_t diskAssets = 0u;
        for (const auto& d : st.assetDisk) diskAssets += d.Valid() ? 1u : 0u;
        st.anyDisk = streamingMode && diskAssets > 0u;
        st.allDisk = streamingMode && !assets.empty() && diskAssets == assets.size();

        st.groups.assign(groupCount, StreamGroup{});
        st.clusters.assign(clusterCount, StreamCluster{});
        st.assetBitstream.assign(assetCount, 1u);
        st.assetPosExp.assign(assetCount, 0);
        st.assetGroupOffset.assign(assetCount, 0u);
        st.clusterLod.assign(clusterCount, 0u);
        st.bitstreamClusterOffset.assign(clusterCount, 0xFFFFFFFFu);
        st.bitstreamClusterWords.assign(clusterCount, 0u);
        for (std::uint32_t c = 0u; c < clusterCount; ++c) {
            st.clusterLod[c] = UnpackClusterLodLevel(clusters[c].packedMeta);
        }
        for (std::uint32_t a = 0u; a < assetCount; ++a) {
            st.assetGroupOffset[a] = assets[a].groupOffset;
            st.assetPosExp[a] = st.assetDisk[a].isSnanV2 ? st.assetDisk[a].snanV2PosExp : preBitstream[a].posExp;
        }

        // Build parent DAG edges (identical to BuildStreamingState).
        std::vector<std::uint64_t> pairs;
        pairs.reserve(clusterCount);
        for (std::uint32_t c = 0u; c < clusterCount; ++c) {
            const SnanGpuCluster& cl = clusters[c];
            if (cl.refinedGroup >= 0 && static_cast<std::uint32_t>(cl.refinedGroup) < groupCount && cl.parentGroup < groupCount) {
                pairs.push_back((static_cast<std::uint64_t>(cl.refinedGroup) << 32u) | cl.parentGroup);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        st.edges.resize(pairs.size());
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto child = static_cast<std::uint32_t>(pairs[i] >> 32u);
            StreamGroup& g = st.groups[child];
            if (g.parentCount == 0u) g.parentOffset = static_cast<std::uint32_t>(i);
            ++g.parentCount;
            st.edges[i] = static_cast<std::uint32_t>(pairs[i] & 0xFFFFFFFFull);
        }
        for (std::uint32_t a = 0u; a < assetCount; ++a) {
            const std::uint32_t end = std::min(assets[a].groupOffset + assets[a].groupCount, groupCount);
            for (std::uint32_t g = assets[a].groupOffset; g < end; ++g) {
                st.groups[g].asset = a;
            }
        }

        // Gather per-cluster dimensions, pinned SNBC words, and non-pinned in-memory SNBC words.
        std::uint32_t maxV = 1u, maxT = 1u, maxGroupClusters = 0u;
        std::uint64_t streamableClusters = 0ull;
        std::uint32_t maxNonPinnedBlocks = 0u;
        bool anyUnknownDiskSizes = false;

        std::vector<std::uint32_t> pinnedWords;
        std::vector<std::array<std::uint32_t, 2>> metaInit(std::max<std::size_t>(clusterCount, 1u), { 0xFFFFFFFFu, 0u });
        std::vector<std::uint32_t> knownNonPinnedBlocks;

        for (std::uint32_t gi = 0u; gi < groupCount; ++gi) {
            StreamGroup& g = st.groups[gi];
            const SnanGpuGroup& src = groups[gi];
            g.clusterOffset = std::min(src.clusterOffset, clusterCount);
            g.clusterCount = std::min(src.clusterCount, clusterCount - g.clusterOffset);
            g.depth = src.depth & ~(DistantSun::keptGroup | DistantSun::leafGroup);
            g.pinned = !streamingMode || g.parentCount == 0u || ((src.depth & DistantSun::keptGroup) != 0u);
            const SnanDiskSource& disk = st.assetDisk[g.asset];
            g.disk = !g.pinned && disk.Valid();
            const std::uint32_t cBase = assets[g.asset].clusterOffset;

            std::uint64_t rawBytes = 0ull;
            for (std::uint32_t c = g.clusterOffset; c < g.clusterOffset + g.clusterCount; ++c) {
                const SnanGpuCluster& cl = clusters[c];
                StreamCluster& sc = st.clusters[c];
                sc.srcVertex = cl.vertexOffset;
                sc.srcTriangle = cl.triangleOffset;
                sc.packedCounts = cl.packedCounts;
                const std::uint32_t vc = UnpackClusterVertexCount(cl.packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(cl.packedCounts);
                maxV = std::max(maxV, vc);
                maxT = std::max(maxT, tc);
                rawBytes += static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) + static_cast<std::uint64_t>(tc) * 4ull;

                const std::uint32_t lc = c - cBase;
                if (g.pinned) {
                    std::span<const std::uint32_t> rec;
                    if (disk.isSnanV2) {
                        if (lc >= disk.snbcClusterSpans.size()) {
                            SetError(outError, "CompressedVramPool: .snan v2 pinned cluster span out of bounds.");
                            return false;
                        }
                        const auto& cs = disk.snbcClusterSpans[lc];
                        if (cs.wordCount < kBitstreamFixedClusterHeaderWords || cs.wordCount > 4095u ||
                            static_cast<std::uint64_t>(cs.wordOffset) + cs.wordCount > disk.snbcPinnedWords.size()) {
                            SetError(outError, "CompressedVramPool: .snan v2 pinned word span out of bounds.");
                            return false;
                        }
                        rec = std::span<const std::uint32_t>(disk.snbcPinnedWords).subspan(cs.wordOffset, cs.wordCount);
                    } else {
                        const auto& pe = preBitstream[g.asset];
                        if (!pe.enabled || lc >= pe.clusterOffset.size() || pe.clusterOffset[lc] == 0xFFFFFFFFu) {
                            SetError(outError, "CompressedVramPool: missing pre-encoded SNBC record for pinned cluster.");
                            return false;
                        }
                        const std::uint32_t off = pe.clusterOffset[lc];
                        const std::uint32_t wc = pe.clusterWords[lc];
                        if (wc < kBitstreamFixedClusterHeaderWords || wc > 4095u ||
                            static_cast<std::uint64_t>(off) + wc > pe.words.size()) {
                            SetError(outError, "CompressedVramPool: pre-encoded pinned SNBC word span out of bounds.");
                            return false;
                        }
                        rec = std::span<const std::uint32_t>(pe.words).subspan(off, wc);
                    }
                    const auto dstOff = static_cast<std::uint32_t>(pinnedWords.size());
                    const auto wc = static_cast<std::uint32_t>(rec.size());
                    if (pinnedWords.size() + wc > 0x3FFFFFFFull) {
                        SetError(outError, "CompressedVramPool: Tier-1 pinned compressed buffer exceeds 4 GiB.");
                        return false;
                    }
                    pinnedWords.insert(pinnedWords.end(), rec.begin(), rec.end());
                    metaInit[c] = { dstOff, (wc & 0xFFFu) | (g.asset << 12u) };
                } else {
                    if (g.disk) {
                        if (disk.isSnanV2) {
                            if (lc >= disk.snbcClusterSpans.size()) {
                                SetError(outError, "CompressedVramPool: .snan v2 non-pinned cluster span out of bounds.");
                                return false;
                            }
                            const std::uint32_t wc = disk.snbcClusterSpans[lc].wordCount;
                            if (wc < kBitstreamFixedClusterHeaderWords || wc > 4095u) {
                                SetError(outError, "CompressedVramPool: .snan v2 non-pinned word count out of bounds.");
                                return false;
                            }
                            const std::uint32_t blks = (wc + kTier1BlockWords - 1u) / kTier1BlockWords;
                            maxNonPinnedBlocks = std::max(maxNonPinnedBlocks, blks);
                            knownNonPinnedBlocks.push_back(blks);
                        } else {
                            if (static_cast<std::uint64_t>(sc.srcVertex) + vc > disk.fileVertexCount ||
                                static_cast<std::uint64_t>(sc.srcTriangle) + tc > disk.fileTriangleCount) {
                                SetError(outError, "CompressedVramPool: disk cluster references outside .snan v1 sections.");
                                return false;
                            }
                            anyUnknownDiskSizes = true;
                        }
                    } else {
                        const auto& pe = preBitstream[g.asset];
                        if (!pe.enabled || lc >= pe.clusterOffset.size() || pe.clusterOffset[lc] == 0xFFFFFFFFu) {
                            SetError(outError, "CompressedVramPool: missing in-memory SNBC record for non-pinned cluster.");
                            return false;
                        }
                        const std::uint32_t off = pe.clusterOffset[lc];
                        const std::uint32_t wc = pe.clusterWords[lc];
                        if (wc < kBitstreamFixedClusterHeaderWords || wc > 4095u ||
                            static_cast<std::uint64_t>(off) + wc > pe.words.size()) {
                            SetError(outError, "CompressedVramPool: in-memory SNBC word span out of bounds.");
                            return false;
                        }
                        const auto cpuOff = static_cast<std::uint32_t>(st.bitstreamWords.size());
                        st.bitstreamWords.insert(st.bitstreamWords.end(),
                                                 pe.words.begin() + off, pe.words.begin() + off + wc);
                        st.bitstreamClusterOffset[c] = cpuOff;
                        st.bitstreamClusterWords[c] = wc;
                        const std::uint32_t blks = (wc + kTier1BlockWords - 1u) / kTier1BlockWords;
                        maxNonPinnedBlocks = std::max(maxNonPinnedBlocks, blks);
                        knownNonPinnedBlocks.push_back(blks);
                    }
                }
            }
            g.uploadBytes = static_cast<std::uint32_t>(std::min<std::uint64_t>(rawBytes, 0xFFFFFFFFull));
            if (!g.pinned) {
                maxGroupClusters = std::max(maxGroupClusters, g.clusterCount);
                streamableClusters += g.clusterCount;
            }
        }

        // Release CPU copies of pinned .snan v2 words and raw vertices/triangles immediately (0 B duplicate RAM).
        for (auto& d : st.assetDisk) {
            std::vector<std::uint32_t>().swap(d.snbcPinnedWords);
        }
        std::vector<SnanGpuVertex>().swap(st.vertices);
        std::vector<std::uint32_t>().swap(st.triangles);
        std::vector<SnanGpuVertex>().swap(vertices);
        std::vector<std::uint32_t>().swap(triangles);

        // Pad Tier-1 pinned word count to a 4-word (16 B) block boundary.
        while ((pinnedWords.size() % kTier1BlockWords) != 0u) {
            pinnedWords.push_back(0u);
        }
        if (pinnedWords.empty()) {
            pinnedWords.resize(kTier1BlockWords, 0u);
        }
        dc.tier1PinnedWords = static_cast<std::uint32_t>(pinnedWords.size());
        st.pinnedBytes = static_cast<std::uint64_t>(dc.tier1PinnedWords) * 4ull;

        // Tier-1 non-root compressed VRAM pool allocator (16-byte / 4-word blocks).
        dc.tier1PoolWords = 0u;
        st.tier1PoolBytes = 0ull;
        if (streamingMode && streamableClusters > 0ull) {
            if (anyUnknownDiskSizes) {
                const std::uint32_t v1WorstBlks = (maxV <= 64u && maxT <= 128u)
                    ? 256u
                    : std::min<std::uint32_t>(1024u, (10u + maxV * 8u + maxT + 3u) / 4u);
                maxNonPinnedBlocks = std::max(maxNonPinnedBlocks, v1WorstBlks);
            }
            const std::uint32_t itemCap = std::clamp(maxNonPinnedBlocks, 64u, 1024u);
            const std::uint32_t pageBlocks = std::max(512u, CompactPoolAllocator::RoundUpClassSize(itemCap));
            CompactPoolAllocator probe;
            probe.Initialize(0u, pageBlocks, itemCap);
            const std::uint64_t pageBytes = static_cast<std::uint64_t>(pageBlocks) * kTier1BlockWords * 4ull;
            const std::uint32_t maxCls = probe.ClassForCount(itemCap);
            const std::uint32_t minPerPage = std::max(1u, probe.ClassCapacity(maxCls));
            const std::uint64_t floorClusters = 4ull * maxGroupClusters;
            const std::uint64_t floorPages = std::max<std::uint64_t>(1ull, (floorClusters + minPerPage - 1ull) / minPerPage);
            std::uint64_t capPages = 0ull;
            if (!anyUnknownDiskSizes) {
                std::array<std::uint64_t, CompactPoolAllocator::kAllClasses.size() + 1u> clsCounts{};
                for (const std::uint32_t b : knownNonPinnedBlocks) {
                    const std::uint32_t cls = probe.ClassForCount(std::max(1u, b));
                    if (cls != CompactPoolAllocator::kNoClass) ++clsCounts[cls];
                }
                for (std::size_t cls = 0; cls < clsCounts.size(); ++cls) {
                    if (clsCounts[cls] > 0ull) {
                        const std::uint32_t perPage = std::max(1u, probe.ClassCapacity(static_cast<std::uint32_t>(cls)));
                        capPages += (clsCounts[cls] + perPage - 1ull) / perPage;
                    }
                }
            } else {
                capPages = std::max<std::uint64_t>(floorPages, st.poolBytesSetting / std::max<std::uint64_t>(1ull, pageBytes));
            }
            const std::uint64_t targetPages = std::clamp<std::uint64_t>(
                pageBytes ? (st.poolBytesSetting / pageBytes) : 0ull,
                floorPages, std::max(floorPages, capPages));
            const std::uint64_t poolBlocks = targetPages * pageBlocks;
            if (poolBlocks > 0xFFFFFFFFull || (static_cast<std::uint64_t>(dc.tier1PinnedWords) + poolBlocks * kTier1BlockWords) * 4ull > 0xFFFFFFFFull) {
                m_compressedVramFallbackReason = "Tier-1 compressed VRAM pool exceeds 4 GiB D3D11 buffer limit";
                if (outAllocFailed) *outAllocFailed = true;
                return false;
            }
            st.tier1Alloc.Initialize(static_cast<std::uint32_t>(poolBlocks), pageBlocks, itemCap);
            st.tier1Handles.assign(clusterCount, CompactAllocHandle{});
            dc.tier1PoolWords = st.tier1Alloc.CapacityUnits() * kTier1BlockWords;
            st.tier1PoolBytes = static_cast<std::uint64_t>(dc.tier1PoolWords) * 4ull;
        } else {
            st.tier1Handles.clear();
        }
        dc.tier1TotalWords = dc.tier1PinnedWords + dc.tier1PoolWords;

        // Tier-2 Decoded Active-Cut GPU LRU Cache sizing (slot 0 = permanently zeroed sentinel).
        const std::uint64_t slotBytes = static_cast<std::uint64_t>(maxV) * sizeof(SnanGpuVertex) +
                                        static_cast<std::uint64_t>(maxT) * 4ull;
        const std::uint64_t cacheBudgetBytes = static_cast<std::uint64_t>(std::clamp(m_config.decodedCacheMB, 8u, 256u)) << 20u;
        std::uint32_t totalSlots = static_cast<std::uint32_t>(
            std::clamp<std::uint64_t>(slotBytes ? (cacheBudgetBytes / slotBytes) : 2ull, 2ull, 65536ull));
        if (m_forceDecodedCacheUsableSlotsForTests > 0u) {
            totalSlots = std::min<std::uint32_t>(m_forceDecodedCacheUsableSlotsForTests, 65535u) + 1u;
        } else if (clusterCount > 0u) {
            totalSlots = std::min<std::uint32_t>(totalSlots, clusterCount + 1u);
        }
        totalSlots = std::max(totalSlots, 2u);

        const std::uint32_t usableSlots = totalSlots - 1u;
        const std::uint32_t maxMisses = std::min(usableSlots, 65535u);
        const std::uint64_t poolV64 = static_cast<std::uint64_t>(totalSlots) * maxV;
        const std::uint64_t poolT64 = static_cast<std::uint64_t>(totalSlots) * maxT;
        if (poolV64 * sizeof(SnanGpuVertex) > 0xFFFFFFFFull || poolT64 * 4ull > 0xFFFFFFFFull) {
            m_compressedVramFallbackReason = "Tier-2 decoded cache exceeds 4 GiB D3D11 buffer limit";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }

        dc.totalClusters = clusterCount;
        dc.slotVertices = maxV;
        dc.slotTriangles = maxT;
        dc.totalSlots = totalSlots;
        dc.usableSlots = usableSlots;
        dc.maxMisses = maxMisses;
        dc.totalPoolVertices = static_cast<std::uint32_t>(poolV64);
        dc.totalPoolTriangles = static_cast<std::uint32_t>(poolT64);
        dc.decodedCacheBytes = poolV64 * sizeof(SnanGpuVertex) + poolT64 * 4ull;

        // Every cluster initially points at sentinel slot 0 until decoded on demand.
        for (auto& cl : clusters) {
            cl.vertexOffset = 0u;
            cl.triangleOffset = 0u;
        }

        // Create Tier-2 decoded vertex & triangle pools (sentinel slot 0 zeroed; full init on background upload).
        const bool needInitialData = (m_uploadOwner != nullptr) || !m_context;
        std::vector<SnanGpuVertex> zeroV;
        std::vector<std::uint32_t> zeroT;
        if (needInitialData) {
            zeroV.assign(dc.totalPoolVertices, SnanGpuVertex{});
            zeroT.assign(dc.totalPoolTriangles, 0u);
        }
        if (!CreateStructuredBuffer(m_vertices, sizeof(SnanGpuVertex), dc.totalPoolVertices,
                                    needInitialData ? zeroV.data() : nullptr, true, outError) ||
            !CreateStructuredBuffer(m_triangles, 4u, dc.totalPoolTriangles,
                                    needInitialData ? zeroT.data() : nullptr, true, outError)) {
            m_compressedVramFallbackReason = "failed to allocate Tier-2 decoded cache buffers";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }
        if (!needInitialData) {
            std::vector<SnanGpuVertex> sentinelV(maxV, SnanGpuVertex{});
            std::vector<std::uint32_t> sentinelT(maxT, 0u);
            const D3D11_BOX vBox{ 0u, 0u, 0u, maxV * static_cast<UINT>(sizeof(SnanGpuVertex)), 1u, 1u };
            const D3D11_BOX tBox{ 0u, 0u, 0u, maxT * 4u, 1u, 1u };
            m_context->UpdateSubresource(m_vertices.buffer.Get(), 0, &vBox, sentinelV.data(), 0, 0);
            m_context->UpdateSubresource(m_triangles.buffer.Get(), 0, &tBox, sentinelT.data(), 0, 0);
        }

        // Create Tier-1 compressed VRAM word buffer + metadata + canopies.
        const bool tier1FullInit = needInitialData || dc.tier1PoolWords == 0u;
        if (tier1FullInit) {
            pinnedWords.resize(dc.tier1TotalWords, 0u);
        }
        if (!CreateStructuredBuffer(dc.compressedVramWords, 4u, dc.tier1TotalWords,
                                    tier1FullInit ? pinnedWords.data() : nullptr, streamingMode, outError)) {
            m_compressedVramFallbackReason = "failed to allocate Tier-1 compressed VRAM buffer";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }
        if (!tier1FullInit && dc.tier1PinnedWords > 0u) {
            const D3D11_BOX pBox{ 0u, 0u, 0u, dc.tier1PinnedWords * 4u, 1u, 1u };
            m_context->UpdateSubresource(dc.compressedVramWords.buffer.Get(), 0, &pBox, pinnedWords.data(), 0, 0);
        }
        std::vector<std::uint32_t>().swap(pinnedWords);

        std::vector<std::array<float, 4>> canopyInit(std::max<std::size_t>(assetCount, 1u) * 2u, { 0.f, 0.f, 0.f, 0.f });
        for (std::uint32_t a = 0u; a < assetCount; ++a) {
            const TreeCanopy& cp = st.canopies[a];
            if (cp.density > 0.f) {
                canopyInit[static_cast<std::size_t>(a) * 2u + 0u] = { cp.center[0], cp.center[1], cp.center[2], cp.density };
                canopyInit[static_cast<std::size_t>(a) * 2u + 1u] = { cp.inverse[0], cp.inverse[1], cp.inverse[2], 0.f };
            }
        }
        if (!CreateStructuredBuffer(dc.compressedClusterMeta, 8u, std::max(clusterCount, 1u), metaInit.data(), streamingMode, outError) ||
            !CreateStructuredBuffer(dc.compressedCanopies, 16u, static_cast<std::uint32_t>(canopyInit.size()), canopyInit.data(), false, outError)) {
            m_compressedVramFallbackReason = "failed to allocate Tier-1 compressed metadata buffers";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }

        // Create Tier-2 cache state & metadata buffers (explicit initial data for background uploads).
        std::vector<std::uint32_t> zeroClusters(std::max(clusterCount, 1u), 0u);
        std::vector<std::uint32_t> freeOwners(totalSlots, 0xFFFFFFFFu);
        std::vector<std::uint32_t> zeroSlots(totalSlots, 0u);
        if (!CreateStructuredBuffer(dc.clusterCacheSlot, 4u, std::max(clusterCount, 1u), zeroClusters.data(), true, outError) ||
            !CreateStructuredBuffer(dc.clusterTouchStamp, 4u, std::max(clusterCount, 1u), zeroClusters.data(), true, outError) ||
            !CreateStructuredBuffer(dc.slotOwner, 4u, totalSlots, freeOwners.data(), true, outError) ||
            !CreateStructuredBuffer(dc.slotLastUsedEpoch, 4u, totalSlots, zeroSlots.data(), true, outError) ||
            !CreateStructuredBuffer(dc.missList, 4u, std::max(maxMisses, 1u), nullptr, true, outError) ||
            !CreateStructuredBuffer(dc.victimSlots, 4u, std::max(maxMisses, 1u), nullptr, true, outError) ||
            !CreateStructuredBuffer(dc.decodeCmds, sizeof(BitstreamDecodeCmdGpu), std::max(maxMisses, 1u), nullptr, true, outError) ||
            !CreateRawBuffer(dc.cacheState, 144u, true, false, false, outError) ||
            !CreateRawBuffer(dc.indirectArgs, 64u, true, false, true, outError)) {
            m_compressedVramFallbackReason = "failed to allocate Tier-2 decoded cache metadata buffers";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }

        {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = 16u;
            sd.Usage = D3D11_USAGE_DEFAULT;
            sd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            const std::uint32_t zero4[4] = {};
            const D3D11_SUBRESOURCE_DATA init{ zero4, 0u, 0u };
            if (FAILED(m_device->CreateBuffer(&sd, &init, dc.surveyOverflowScratch.ReleaseAndGetAddressOf()))) {
                m_compressedVramFallbackReason = "failed to allocate survey overflow scratch buffer";
                if (outAllocFailed) *outAllocFailed = true;
                return false;
            }
        }

        // Readback & timing ring (device-safe creation, works on background upload threads).
        D3D11_BUFFER_DESC stg{};
        stg.ByteWidth = 144u;
        stg.Usage = D3D11_USAGE_STAGING;
        stg.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        D3D11_QUERY_DESC qd{};
        qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
        D3D11_QUERY_DESC qt{};
        qt.Query = D3D11_QUERY_TIMESTAMP;
        for (auto& slot : dc.readbackRing) {
            slot = DecodedCacheTimingSlot{};
            if (FAILED(m_device->CreateBuffer(&stg, nullptr, slot.stateStaging.ReleaseAndGetAddressOf()))) {
                m_compressedVramFallbackReason = "failed to allocate decoded cache staging buffer";
                if (outAllocFailed) *outAllocFailed = true;
                return false;
            }
            if (m_config.enableTimestamps) {
                (void)m_device->CreateQuery(&qd, slot.disjoint.GetAddressOf());
                (void)m_device->CreateQuery(&qt, slot.start.GetAddressOf());
                (void)m_device->CreateQuery(&qt, slot.end.GetAddressOf());
            }
        }
        dc.readbackCursor = 0u;
        dc.lastTimingFrame = 0u;

        if (!streamingMode) {
            if (!CreateStructuredBuffer(m_residency, 4u, 0u, &kZeroWord, false, outError) ||
                !CreateRawBuffer(m_stats, kStatCount * 4u, true, false, false, outError)) {
                return false;
            }
            st.enabled = false;
            RefreshStreamingStats();
            return true;
        }

        // Streaming residency, feedback readback, disk loader, and dynamic Tier-1 upload buffers.
        if (st.anyDisk) {
            st.diskState.assign(groupCount, kDiskNone);
            st.diskCacheCapBytes = std::max<std::uint64_t>(64ull << 20u, 8ull * st.budgetBytesSetting);
            m_diskLoader = std::make_unique<DiskPageLoader>(m_diskStore, 64u, 4u);
        }

        st.groupWords = std::max((groupCount + 31u) / 32u, 1u);
        st.assetWords = std::max((assetCount + 31u) / 32u, 1u);
        st.residencyBits.assign(static_cast<std::size_t>(st.groupWords) + st.assetWords, 0u);
        st.assetGroupCount.assign(assetCount, 0u);
        st.assetResidentGroups.assign(assetCount, 0u);
        st.requestStamp.assign(groupCount, 0u);
        for (std::uint32_t gi = 0u; gi < groupCount; ++gi) {
            StreamGroup& g = st.groups[gi];
            ++st.assetGroupCount[g.asset];
            if (g.pinned) {
                g.resident = true;
                st.residencyBits[gi >> 5u] |= 1u << (gi & 31u);
                ++st.assetResidentGroups[g.asset];
                ++st.residentCount;
                ++st.pinnedCount;
                for (std::uint32_t e = g.parentOffset; e < g.parentOffset + g.parentCount; ++e) {
                    ++st.groups[st.edges[e]].residentChildren;
                }
            }
        }
        for (std::uint32_t a = 0u; a < assetCount; ++a) {
            if (st.assetResidentGroups[a] == st.assetGroupCount[a]) {
                st.residencyBits[st.groupWords + (a >> 5u)] |= 1u << (a & 31u);
            }
        }
        if (!CreateStructuredBuffer(m_residency, 4u, static_cast<std::uint32_t>(st.residencyBits.size()),
                                    st.residencyBits.data(), false, outError) ||
            !CreateRawBuffer(m_stats, kStreamFeedbackBaseBytes + st.groupWords * 16u, true, false, false, outError)) {
            return false;
        }
        for (auto& rb : st.readback) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = (st.groupWords * 16u + 15u) & ~15u;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(m_device->CreateBuffer(&sd, nullptr, rb.staging.ReleaseAndGetAddressOf()))) {
                SetError(outError, "Failed to create streaming feedback staging buffer.");
                return false;
            }
        }

        std::uint32_t maxGroupBytes = 16384u;
        for (const StreamGroup& g : st.groups) {
            if (!g.pinned) {
                maxGroupBytes = std::max<std::uint32_t>(maxGroupBytes, std::max<std::uint32_t>((g.uploadBytes + 1u) / 2u, 16384u));
            }
        }
        const std::uint64_t budgetForStaging = std::clamp<std::uint64_t>((st.budgetBytesSetting + 1u) / 2u, 256ull << 10u, 32ull << 20u);
        const std::uint64_t dataBytes = std::max<std::uint64_t>(budgetForStaging, 2ull * maxGroupBytes + 16384ull);
        st.uploadDataCapacityWords = static_cast<std::uint32_t>(dataBytes / 4u);
        st.uploadCmdCapacity = static_cast<std::uint32_t>(dataBytes / 512u) + 256u;

        auto makeDynamic = [&](GpuBuffer& out, std::uint32_t stride, std::uint32_t count) -> bool {
            out = GpuBuffer{};
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = stride * count;
            d.Usage = D3D11_USAGE_DYNAMIC;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            d.StructureByteStride = stride;
            HRESULT hr = m_device->CreateBuffer(&d, nullptr, out.buffer.ReleaseAndGetAddressOf());
            if (SUCCEEDED(hr)) {
                D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
                sv.Format = DXGI_FORMAT_UNKNOWN;
                sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
                sv.Buffer.FirstElement = 0;
                sv.Buffer.NumElements = count;
                hr = m_device->CreateShaderResourceView(out.buffer.Get(), &sv, out.srv.ReleaseAndGetAddressOf());
            }
            return SUCCEEDED(hr);
        };
        if (!makeDynamic(m_streamUploadData, 4u, st.uploadDataCapacityWords) ||
            !makeDynamic(m_streamUploadCmds, 16u, st.uploadCmdCapacity)) {
            m_compressedVramFallbackReason = "failed to create Tier-1 dynamic upload buffers";
            if (outAllocFailed) *outAllocFailed = true;
            return false;
        }

        st.enabled = true;
        RefreshStreamingStats();
        return true;
    }

    bool D3D11NaniteRenderer::BuildStreamingState(std::vector<SnanGpuVertex>& vertices, std::vector<std::uint32_t>& triangles,
        std::vector<SnanGpuCluster>& clusters, const std::vector<SnanGpuGroup>& groups, const std::vector<NaniteAssetGpu>& assets,
        std::vector<SnanDiskSource> assetDisk, std::vector<TreeCanopy> canopies,
        std::vector<PreEncodedBitstreamAsset> preBitstream, std::string* outError, bool* outBitstreamAllocFailed)
    {
        if (outBitstreamAllocFailed) *outBitstreamAllocFailed = false;
        StreamingState& st = m_stream;
        assetDisk.resize(assets.size());
        preBitstream.resize(assets.size());
        st.assetDisk = std::move(assetDisk);
        st.canopies = std::move(canopies);
        std::uint32_t diskAssets = 0;
        for (const auto& d : st.assetDisk) {
            diskAssets += d.Valid() ? 1u : 0u;
        }
        st.anyDisk = diskAssets > 0;
        st.allDisk = !assets.empty() && diskAssets == assets.size();
        const auto groupCount = static_cast<std::uint32_t>(groups.size());
        const auto clusterCount = static_cast<std::uint32_t>(clusters.size());
        const auto assetCount = static_cast<std::uint32_t>(assets.size());

        bool anyBitstream = false;
        for (const auto& pe : preBitstream) {
            if (pe.enabled) {
                anyBitstream = true;
                break;
            }
        }
        st.bitstream = anyBitstream && m_csBitstreamDecode != nullptr;
        // Spec §4.3: NaniteBitstreamCompression automatically activates CompactStreamingPool segregated slab packing.
        const bool useCompact = m_config.compactStreamingPool || st.bitstream;
        st.groups.assign(groupCount, StreamGroup{});
        st.clusters.assign(clusterCount, StreamCluster{});
        if (useCompact) {
            st.compactVHandles.assign(clusterCount, CompactAllocHandle{});
            st.compactTHandles.assign(clusterCount, CompactAllocHandle{});
        } else {
            st.compactVHandles.clear();
            st.compactTHandles.clear();
        }
        if (st.bitstream) {
            st.assetBitstream.assign(assetCount, 0u);
            st.assetPosExp.assign(assetCount, 0);
            st.clusterLod.assign(clusterCount, 0u);
            st.bitstreamClusterOffset.assign(clusterCount, 0xFFFFFFFFu);
            st.bitstreamClusterWords.assign(clusterCount, 0u);
            for (std::uint32_t c = 0; c < clusterCount; ++c) {
                st.clusterLod[c] = UnpackClusterLodLevel(clusters[c].packedMeta);
            }
            for (std::uint32_t a = 0; a < assetCount; ++a) {
                if (!preBitstream[a].enabled) continue;
                st.assetBitstream[a] = 1u;
                st.assetPosExp[a] = preBitstream[a].posExp;
                if (!preBitstream[a].words.empty()) {
                    const std::uint32_t wordBase = static_cast<std::uint32_t>(st.bitstreamWords.size());
                    st.bitstreamWords.insert(st.bitstreamWords.end(),
                                             preBitstream[a].words.begin(), preBitstream[a].words.end());
                    const std::uint32_t cBase = assets[a].clusterOffset;
                    const std::uint32_t cCount = std::min<std::uint32_t>(
                        assets[a].clusterCount, static_cast<std::uint32_t>(preBitstream[a].clusterOffset.size()));
                    for (std::uint32_t lc = 0; lc < cCount; ++lc) {
                        const std::uint32_t off = preBitstream[a].clusterOffset[lc];
                        if (off != 0xFFFFFFFFu && cBase + lc < clusterCount) {
                            st.bitstreamClusterOffset[cBase + lc] = wordBase + off;
                            st.bitstreamClusterWords[cBase + lc] = preBitstream[a].clusterWords[lc];
                        }
                    }
                }
            }
        }

        // Parent edges: cluster c (in group P) simplified from group R -> P is a parent of R.
        std::vector<std::uint64_t> pairs;
        pairs.reserve(clusterCount);
        for (std::uint32_t c = 0; c < clusterCount; ++c) {
            const SnanGpuCluster& cl = clusters[c];
            if (cl.refinedGroup >= 0 && static_cast<std::uint32_t>(cl.refinedGroup) < groupCount && cl.parentGroup < groupCount) {
                pairs.push_back((static_cast<std::uint64_t>(cl.refinedGroup) << 32u) | cl.parentGroup);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        st.edges.resize(pairs.size());
        for (std::size_t i = 0; i < pairs.size(); ++i) {
            const auto child = static_cast<std::uint32_t>(pairs[i] >> 32u);
            StreamGroup& g = st.groups[child];
            if (g.parentCount == 0) {
                g.parentOffset = static_cast<std::uint32_t>(i);
            }
            ++g.parentCount;
            st.edges[i] = static_cast<std::uint32_t>(pairs[i] & 0xFFFFFFFFull);
        }

        st.assetGroupOffset.assign(assetCount, 0u);
        for (std::uint32_t a = 0; a < assetCount; ++a) {
            st.assetGroupOffset[a] = assets[a].groupOffset;
            const std::uint32_t end = std::min(assets[a].groupOffset + assets[a].groupCount, groupCount);
            for (std::uint32_t g = assets[a].groupOffset; g < end; ++g) {
                st.groups[g].asset = a;
            }
        }

        // Per-cluster backing-store sources, pinned roots, slot dimensions.
        std::uint32_t maxV = 0, maxT = 0, maxGroupClusters = 0;
        std::uint64_t pinnedVerts = 0, pinnedTris = 0, streamableClusters = 0;
        for (std::uint32_t gi = 0; gi < groupCount; ++gi) {
            StreamGroup& g = st.groups[gi];
            const SnanGpuGroup& src = groups[gi];
            g.clusterOffset = std::min(src.clusterOffset, clusterCount);
            g.clusterCount = std::min(src.clusterCount, clusterCount - g.clusterOffset);
            g.depth = src.depth & ~(DistantSun::keptGroup | DistantSun::leafGroup);
            g.pinned = g.parentCount == 0 || (src.depth & DistantSun::keptGroup);
            const SnanDiskSource& disk = st.assetDisk[g.asset];
            g.disk = !g.pinned && disk.Valid();
            const std::uint64_t vLimit = g.disk ? disk.fileVertexCount : vertices.size();
            const std::uint64_t tLimit = g.disk ? disk.fileTriangleCount : triangles.size();
            std::uint64_t bytes = 0;
            for (std::uint32_t c = g.clusterOffset; c < g.clusterOffset + g.clusterCount; ++c) {
                const SnanGpuCluster& cl = clusters[c];
                StreamCluster& sc = st.clusters[c];
                sc.srcVertex = cl.vertexOffset;
                sc.srcTriangle = cl.triangleOffset;
                sc.packedCounts = cl.packedCounts;
                const std::uint32_t vc = UnpackClusterVertexCount(cl.packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(cl.packedCounts);
                if (static_cast<std::uint64_t>(sc.srcVertex) + vc > vLimit || static_cast<std::uint64_t>(sc.srcTriangle) + tc > tLimit) {
                    SetError(outError, "Geometry streaming: cluster " + std::to_string(c) + " references data outside the " +
                                           (g.disk ? "disk-backed .snan sections." : "scene buffers."));
                    return false;
                }
                bytes += static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) + static_cast<std::uint64_t>(tc) * 4u;
                if (g.pinned) {
                    pinnedVerts += vc;
                    pinnedTris += tc;
                } else {
                    maxV = std::max(maxV, vc);
                    maxT = std::max(maxT, tc);
                }
            }
            g.uploadBytes = static_cast<std::uint32_t>(std::min<std::uint64_t>(bytes, 0xFFFFFFFFull));
            if (!g.pinned) {
                maxGroupClusters = std::max(maxGroupClusters, g.clusterCount);
                streamableClusters += g.clusterCount;
            }
        }

        st.compact = useCompact;
        st.slotVertices = maxV;
        st.slotTriangles = maxT;
        std::uint64_t totalVerts = 0u;
        std::uint64_t totalTris = 0u;
        if (st.compact) {
            const std::uint32_t vPageUnits = std::max(256u, CompactPoolAllocator::RoundUpClassSize(std::max(1u, maxV)));
            const std::uint32_t tPageUnits = std::max(512u, CompactPoolAllocator::RoundUpClassSize(std::max(1u, maxT)));
            CompactPoolAllocator vProbe, tProbe;
            vProbe.Initialize(0u, vPageUnits, std::max(1u, maxV));
            tProbe.Initialize(0u, tPageUnits, std::max(1u, maxT));
            std::array<std::uint64_t, CompactPoolAllocator::kAllClasses.size() + 1u> vClassCounts{};
            std::array<std::uint64_t, CompactPoolAllocator::kAllClasses.size() + 1u> tClassCounts{};
            for (std::uint32_t gi = 0; gi < groupCount; ++gi) {
                const StreamGroup& g = st.groups[gi];
                if (g.pinned) continue;
                for (std::uint32_t c = g.clusterOffset; c < g.clusterOffset + g.clusterCount; ++c) {
                    const std::uint32_t vc = UnpackClusterVertexCount(st.clusters[c].packedCounts);
                    const std::uint32_t tc = UnpackClusterTriangleCount(st.clusters[c].packedCounts);
                    if (vc > 0u) {
                        const std::uint32_t cls = vProbe.ClassForCount(vc);
                        if (cls != CompactPoolAllocator::kNoClass) ++vClassCounts[cls];
                    }
                    if (tc > 0u) {
                        const std::uint32_t cls = tProbe.ClassForCount(tc);
                        if (cls != CompactPoolAllocator::kNoClass) ++tClassCounts[cls];
                    }
                }
            }
            const std::uint64_t vPageBytes = static_cast<std::uint64_t>(vPageUnits) * sizeof(SnanGpuVertex);
            const std::uint64_t tPageBytes = static_cast<std::uint64_t>(tPageUnits) * 4ull;
            std::uint64_t capVPages = 0ull, capTPages = 0ull;
            for (std::size_t cls = 0; cls < vClassCounts.size(); ++cls) {
                if (vClassCounts[cls] > 0ull) {
                    const std::uint32_t perPage = std::max(1u, vProbe.ClassCapacity(static_cast<std::uint32_t>(cls)));
                    capVPages += (vClassCounts[cls] + perPage - 1ull) / perPage;
                }
            }
            for (std::size_t cls = 0; cls < tClassCounts.size(); ++cls) {
                if (tClassCounts[cls] > 0ull) {
                    const std::uint32_t perPage = std::max(1u, tProbe.ClassCapacity(static_cast<std::uint32_t>(cls)));
                    capTPages += (tClassCounts[cls] + perPage - 1ull) / perPage;
                }
            }
            const std::uint32_t vMaxPerPage = std::max(1u, vProbe.ClassCapacity(vProbe.ClassForCount(std::max(1u, maxV))));
            const std::uint32_t tMaxPerPage = std::max(1u, tProbe.ClassCapacity(tProbe.ClassForCount(std::max(1u, maxT))));
            const std::uint64_t floorClusters = 4ull * maxGroupClusters;
            const std::uint64_t floorVPages = floorClusters ? ((floorClusters + vMaxPerPage - 1ull) / vMaxPerPage) : 0ull;
            const std::uint64_t floorTPages = floorClusters ? ((floorClusters + tMaxPerPage - 1ull) / tMaxPerPage) : 0ull;

            const std::uint64_t capVBytes = capVPages * vPageBytes;
            const std::uint64_t capTBytes = capTPages * tPageBytes;
            const std::uint64_t capTotalBytes = capVBytes + capTBytes;
            std::uint64_t targetVBytes = 0ull, targetTBytes = 0ull;
            if (capTotalBytes > 0ull) {
                targetVBytes = static_cast<std::uint64_t>((static_cast<long double>(st.poolBytesSetting) * static_cast<long double>(capVBytes)) /
                                                          static_cast<long double>(capTotalBytes));
                targetTBytes = st.poolBytesSetting > targetVBytes ? (st.poolBytesSetting - targetVBytes) : 0ull;
            } else {
                targetVBytes = (st.poolBytesSetting * 4ull) / 5ull;
                targetTBytes = st.poolBytesSetting - targetVBytes;
            }
            const std::uint64_t vPages = std::clamp<std::uint64_t>(vPageBytes ? (targetVBytes / vPageBytes) : 0ull, floorVPages, std::max(floorVPages, capVPages));
            const std::uint64_t tPages = std::clamp<std::uint64_t>(tPageBytes ? (targetTBytes / tPageBytes) : 0ull, floorTPages, std::max(floorTPages, capTPages));

            const std::uint64_t poolVertsReq = vPages * vPageUnits;
            const std::uint64_t poolTrisReq = tPages * tPageUnits;
            if (poolVertsReq > 0xFFFFFFFFull || poolTrisReq > 0xFFFFFFFFull) {
                SetError(outError, "Compact geometry streaming pool exceeds index limits.");
                return false;
            }
            st.vertexAlloc.Initialize(static_cast<std::uint32_t>(poolVertsReq), vPageUnits, std::max(1u, maxV));
            st.triangleAlloc.Initialize(static_cast<std::uint32_t>(poolTrisReq), tPageUnits, std::max(1u, maxT));
            st.poolVertices = st.vertexAlloc.CapacityUnits();
            st.poolTriangles = st.triangleAlloc.CapacityUnits();
            st.compactPoolBytes = static_cast<std::uint64_t>(st.poolVertices) * sizeof(SnanGpuVertex) +
                                  static_cast<std::uint64_t>(st.poolTriangles) * 4ull;
            st.slotCount = 0u;
            totalVerts = pinnedVerts + st.poolVertices;
            totalTris = pinnedTris + st.poolTriangles;
        } else {
            const std::uint64_t slotBytes = static_cast<std::uint64_t>(maxV) * sizeof(SnanGpuVertex) + static_cast<std::uint64_t>(maxT) * 4u;
            std::uint64_t slots = slotBytes ? st.poolBytesSetting / slotBytes : 0u;
            if (slotBytes) {
                slots = std::max<std::uint64_t>(slots, 4ull * maxGroupClusters);   // always room for a group + its ancestors
                // Each cluster can own at most one slot. Even a fully resident small
                // world cannot use the remaining capacity of a large configured pool.
                slots = std::min(slots, streamableClusters);
            }
            st.slotCount = static_cast<std::uint32_t>(slots);
            totalVerts = pinnedVerts + slots * maxV;
            totalTris = pinnedTris + slots * maxT;
        }
        if (totalVerts * sizeof(SnanGpuVertex) > 0xFFFFFFFFull || totalTris * 4u > 0xFFFFFFFFull) {
            SetError(outError, "Geometry streaming pool exceeds 4 GB.");
            return false;
        }
        st.pinnedVertices = static_cast<std::uint32_t>(pinnedVerts);
        st.pinnedTriangles = static_cast<std::uint32_t>(pinnedTris);
        st.pinnedBytes = pinnedVerts * sizeof(SnanGpuVertex) + pinnedTris * 4u;

        // Pinned region, packed tightly; non-pinned clusters point past it until streamed (never read while their
        // group is non-resident).
        std::vector<SnanGpuVertex> pinnedV;
        std::vector<std::uint32_t> pinnedT;
        pinnedV.reserve(static_cast<std::size_t>(m_uploadOwner ? totalVerts : pinnedVerts));
        pinnedT.reserve(static_cast<std::size_t>(m_uploadOwner ? totalTris : pinnedTris));
        for (std::uint32_t gi = 0; gi < groupCount; ++gi) {
            const StreamGroup& g = st.groups[gi];
            for (std::uint32_t c = g.clusterOffset; c < g.clusterOffset + g.clusterCount; ++c) {
                SnanGpuCluster& cl = clusters[c];
                if (!g.pinned) {
                    cl.vertexOffset = st.pinnedVertices;
                    cl.triangleOffset = st.pinnedTriangles;
                    continue;
                }
                const StreamCluster& sc = st.clusters[c];
                const std::uint32_t vc = UnpackClusterVertexCount(sc.packedCounts);
                const std::uint32_t tc = UnpackClusterTriangleCount(sc.packedCounts);
                cl.vertexOffset = static_cast<std::uint32_t>(pinnedV.size());
                cl.triangleOffset = static_cast<std::uint32_t>(pinnedT.size());
                pinnedV.insert(pinnedV.end(), vertices.begin() + sc.srcVertex, vertices.begin() + sc.srcVertex + vc);
                pinnedT.insert(pinnedT.end(), triangles.begin() + sc.srcTriangle, triangles.begin() + sc.srcTriangle + tc);
            }
        }

        // Device-only creation requires initial data for the entire buffer. Initialize
        // the unused pool tail here so the worker never borrows the immediate context.
        if (m_uploadOwner) {
            pinnedV.resize(static_cast<std::size_t>(totalVerts));
            pinnedT.resize(static_cast<std::size_t>(totalTris));
        }
        if (!CreateStructuredBuffer(m_vertices, sizeof(SnanGpuVertex), static_cast<std::uint32_t>(totalVerts),
                                    m_uploadOwner ? pinnedV.data() : nullptr, true, outError) ||
            !CreateStructuredBuffer(m_triangles, 4u, static_cast<std::uint32_t>(totalTris),
                                    m_uploadOwner ? pinnedT.data() : nullptr, true, outError)) {
            return false;
        }
        if (!m_uploadOwner && !pinnedV.empty()) {
            const D3D11_BOX box{ 0u, 0u, 0u, static_cast<UINT>(pinnedV.size() * sizeof(SnanGpuVertex)), 1u, 1u };
            m_context->UpdateSubresource(m_vertices.buffer.Get(), 0, &box, pinnedV.data(), 0, 0);
        }
        if (!m_uploadOwner && !pinnedT.empty()) {
            const D3D11_BOX box{ 0u, 0u, 0u, static_cast<UINT>(pinnedT.size() * 4u), 1u, 1u };
            m_context->UpdateSubresource(m_triangles.buffer.Get(), 0, &box, pinnedT.data(), 0, 0);
        }

        // CPU backing store: keep default-OFF behavior bit-identical (free only when st.allDisk).
        // When st.bitstream is active, also free raw CPU vertices/triangles if every non-disk streamable asset compressed cleanly.
        bool freeRawCpuBacking = st.allDisk;
        if (!freeRawCpuBacking && st.bitstream) {
            bool needRawCpuBacking = false;
            for (std::uint32_t gi = 0; gi < groupCount; ++gi) {
                const StreamGroup& g = st.groups[gi];
                if (!g.pinned && !g.disk && !st.assetBitstream[g.asset]) {
                    needRawCpuBacking = true;
                    break;
                }
            }
            freeRawCpuBacking = !needRawCpuBacking;
        }
        if (freeRawCpuBacking) {
            std::vector<SnanGpuVertex>().swap(st.vertices);
            std::vector<std::uint32_t>().swap(st.triangles);
            std::vector<SnanGpuVertex>().swap(vertices);
            std::vector<std::uint32_t>().swap(triangles);
        } else {
            st.vertices = std::move(vertices);
            st.triangles = std::move(triangles);
            vertices.clear();
            triangles.clear();
        }
        if (st.anyDisk) {
            st.diskState.assign(groupCount, kDiskNone);
            st.diskCacheCapBytes = std::max<std::uint64_t>(64ull << 20u, 8ull * st.budgetBytesSetting);
            m_diskLoader = std::make_unique<DiskPageLoader>(m_diskStore, 64u, 4u);
        }

        if (!st.compact) {
            st.freeSlots.resize(st.slotCount);
            for (std::uint32_t i = 0; i < st.slotCount; ++i) {
                st.freeSlots[i] = st.slotCount - 1u - i;   // pop_back hands out slot 0, 1, 2, ...
            }
        }

        // Residency bits: pinned roots resident from frame 1.
        st.groupWords = std::max((groupCount + 31u) / 32u, 1u);
        st.assetWords = std::max((assetCount + 31u) / 32u, 1u);
        st.residencyBits.assign(static_cast<std::size_t>(st.groupWords) + st.assetWords, 0u);
        st.assetGroupCount.assign(assetCount, 0u);
        st.assetResidentGroups.assign(assetCount, 0u);
        st.requestStamp.assign(groupCount, 0u);
        for (std::uint32_t gi = 0; gi < groupCount; ++gi) {
            StreamGroup& g = st.groups[gi];
            ++st.assetGroupCount[g.asset];
            if (g.pinned) {
                g.resident = true;
                st.residencyBits[gi >> 5u] |= 1u << (gi & 31u);
                ++st.assetResidentGroups[g.asset];
                ++st.residentCount;
                ++st.pinnedCount;
                for (std::uint32_t e = g.parentOffset; e < g.parentOffset + g.parentCount; ++e)
                    ++st.groups[st.edges[e]].residentChildren;
            }
        }
        for (std::uint32_t a = 0; a < assetCount; ++a) {
            if (st.assetResidentGroups[a] == st.assetGroupCount[a]) {
                st.residencyBits[st.groupWords + (a >> 5u)] |= 1u << (a & 31u);
            }
        }
        if (!CreateStructuredBuffer(m_residency, 4u, static_cast<std::uint32_t>(st.residencyBits.size()), st.residencyBits.data(), false, outError) ||
            !CreateRawBuffer(m_stats, kStreamFeedbackBaseBytes + st.groupWords * 16u, true, false, false, outError)) {
            return false;
        }

        // Feedback readback ring.
        for (auto& rb : st.readback) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = (st.groupWords * 16u + 15u) & ~15u;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            const HRESULT hr = m_device->CreateBuffer(&sd, nullptr, rb.staging.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, "Failed to create streaming feedback staging buffer: " + HrToString(hr));
                return false;
            }
        }

        // Dynamic upload buffers (one Map(WRITE_DISCARD) + one scatter/transcode dispatch per batch).
        std::uint32_t maxGroupBytes = 0;
        bool allStreamableBitstream = st.bitstream;
        for (const StreamGroup& g : st.groups) {
            if (!g.pinned) {
                const bool gBs = st.bitstream && st.assetBitstream[g.asset] != 0u;
                allStreamableBitstream &= gBs;
                std::uint32_t effBytes = g.uploadBytes;
                if (gBs && !g.disk) {
                    std::uint64_t compBytes = 0;
                    for (std::uint32_t c = g.clusterOffset; c < g.clusterOffset + g.clusterCount; ++c) {
                        compBytes += static_cast<std::uint64_t>(st.bitstreamClusterWords[c]) * 4ull;
                    }
                    effBytes = static_cast<std::uint32_t>(std::min<std::uint64_t>(compBytes, 0xFFFFFFFFull));
                } else if (gBs && g.disk) {
                    effBytes = std::max<std::uint32_t>((g.uploadBytes + 1u) / 2u, 16384u);
                }
                maxGroupBytes = std::max(maxGroupBytes, effBytes);
            }
        }
        const std::uint64_t budgetForStaging = allStreamableBitstream
            ? std::clamp<std::uint64_t>((st.budgetBytesSetting + 1u) / 2u, 256ull << 10u, 32ull << 20u)
            : std::clamp<std::uint64_t>(st.budgetBytesSetting, 256ull << 10u, 64ull << 20u);
        const std::uint64_t stagingPad = st.bitstream ? 16384ull : 4096ull;
        const std::uint64_t dataBytes = std::max<std::uint64_t>(budgetForStaging, 2ull * maxGroupBytes + stagingPad);
        st.uploadDataCapacityWords = static_cast<std::uint32_t>(dataBytes / 4u);
        const std::uint32_t cmdCap = static_cast<std::uint32_t>(dataBytes / 512u) + 256u;
        auto makeDynamic = [&](GpuBuffer& out, std::uint32_t stride, std::uint32_t count) -> bool {
            out = GpuBuffer{};
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = stride * count;
            d.Usage = D3D11_USAGE_DYNAMIC;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
            d.StructureByteStride = stride;
            HRESULT hr = m_device->CreateBuffer(&d, nullptr, out.buffer.ReleaseAndGetAddressOf());
            if (SUCCEEDED(hr)) {
                D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
                sv.Format = DXGI_FORMAT_UNKNOWN;
                sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
                sv.Buffer.FirstElement = 0;
                sv.Buffer.NumElements = count;
                hr = m_device->CreateShaderResourceView(out.buffer.Get(), &sv, out.srv.ReleaseAndGetAddressOf());
            }
            if (FAILED(hr)) {
                SetError(outError, "Failed to create streaming upload buffer: " + HrToString(hr));
                return false;
            }
            return true;
        };
        if (!makeDynamic(m_streamUploadData, 4u, st.uploadDataCapacityWords)) {
            return false;
        }
        if (st.bitstream) {
            st.bitstreamUploadCmdCapacity = cmdCap;
            if (m_forceBitstreamBufferAllocFailForTests ||
                !makeDynamic(m_streamBitstreamCmds, sizeof(BitstreamDecodeCmdGpu), st.bitstreamUploadCmdCapacity)) {
                m_bitstreamFallbackReason = m_forceBitstreamBufferAllocFailForTests
                    ? "forced bitstream command buffer allocation failure (test)"
                    : "failed to allocate bitstream decode command buffer";
                spdlog::warn("[NaniteBitstream] {}; falling back to uncompressed streaming with unsnapped roots.", m_bitstreamFallbackReason);
                if (outBitstreamAllocFailed) *outBitstreamAllocFailed = true;
                return false;
            }
            if (!allStreamableBitstream) {
                st.uploadCmdCapacity = cmdCap;
                if (!makeDynamic(m_streamUploadCmds, 16u, st.uploadCmdCapacity)) {
                    return false;
                }
            }
            if (m_config.enableTimestamps) {
                D3D11_QUERY_DESC qd{};
                qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
                D3D11_QUERY_DESC qt{};
                qt.Query = D3D11_QUERY_TIMESTAMP;
                for (auto& slot : m_bitstreamTiming) {
                    slot = BitstreamTimingSlot{};
                    (void)m_device->CreateQuery(&qd, slot.disjoint.GetAddressOf());
                    (void)m_device->CreateQuery(&qt, slot.start.GetAddressOf());
                    (void)m_device->CreateQuery(&qt, slot.end.GetAddressOf());
                }
                m_bitstreamTimingCursor = 0;
                m_bitstreamTimingLastFrame = 0;
            }
        } else {
            st.uploadCmdCapacity = cmdCap;
            if (!makeDynamic(m_streamUploadCmds, 16u, st.uploadCmdCapacity)) {
                return false;
            }
        }
        st.enabled = true;
        return true;
    }

    bool D3D11NaniteRenderer::EnsureScatterCmdBuffer()
    {
        if (m_streamUploadCmds.buffer && m_streamUploadCmds.srv && m_stream.uploadCmdCapacity > 0u) {
            return true;
        }
        const std::uint32_t cap = std::max<std::uint32_t>(m_stream.bitstreamUploadCmdCapacity, 256u);
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = 16u * cap;
        d.Usage = D3D11_USAGE_DYNAMIC;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        d.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        d.StructureByteStride = 16u;
        GpuBuffer buf{};
        if (FAILED(m_device->CreateBuffer(&d, nullptr, buf.buffer.ReleaseAndGetAddressOf()))) {
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = DXGI_FORMAT_UNKNOWN;
        sv.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        sv.Buffer.FirstElement = 0;
        sv.Buffer.NumElements = cap;
        if (FAILED(m_device->CreateShaderResourceView(buf.buffer.Get(), &sv, buf.srv.ReleaseAndGetAddressOf()))) {
            return false;
        }
        m_streamUploadCmds = std::move(buf);
        m_stream.uploadCmdCapacity = cap;
        return true;
    }

    void D3D11NaniteRenderer::ResolveBitstreamTimings(bool blocking)
    {
        if (!m_context || !m_stream.bitstream || !m_config.enableTimestamps) {
            return;
        }
        // Resolve in oldest-first FIFO order so per-frame peaks stay exact across multi-batch frames.
        const std::size_t n = m_bitstreamTiming.size();
        for (std::size_t k = 0; k < n; ++k) {
            auto& slot = m_bitstreamTiming[(m_bitstreamTimingCursor + k) % n];
            if (!slot.pending || !slot.disjoint || !slot.start || !slot.end) continue;
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj{};
            HRESULT hr = S_FALSE;
            do {
                hr = m_context->GetData(slot.disjoint.Get(), &dj, sizeof(dj), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
            } while (blocking && hr == S_FALSE);
            if (hr != S_OK) continue;
            std::uint64_t t0 = 0, t1 = 0;
            HRESULT hr0 = S_FALSE, hr1 = S_FALSE;
            do {
                hr0 = m_context->GetData(slot.start.Get(), &t0, sizeof(t0), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
            } while (blocking && hr0 == S_FALSE);
            if (hr0 != S_OK) continue;
            do {
                hr1 = m_context->GetData(slot.end.Get(), &t1, sizeof(t1), blocking ? 0u : D3D11_ASYNC_GETDATA_DONOTFLUSH);
            } while (blocking && hr1 == S_FALSE);
            if (hr1 != S_OK) continue;

            slot.pending = false;
            if (!slot.retired && !dj.Disjoint && dj.Frequency > 0 && t1 >= t0) {
                const double ms = static_cast<double>(t1 - t0) * 1000.0 / static_cast<double>(dj.Frequency);
                m_streamStats.bitstreamTranscodeGpuMsTotal += ms;
                if (slot.frameIndex > m_bitstreamTimingLastFrame) {
                    m_bitstreamTimingLastFrame = slot.frameIndex;
                    m_streamStats.bitstreamTranscodeGpuMsLastFrame = ms;
                } else if (slot.frameIndex == m_bitstreamTimingLastFrame) {
                    m_streamStats.bitstreamTranscodeGpuMsLastFrame += ms;
                }
                m_streamStats.bitstreamTranscodeGpuMsPeak = std::max(
                    m_streamStats.bitstreamTranscodeGpuMsPeak, m_streamStats.bitstreamTranscodeGpuMsLastFrame);
            }
            slot.retired = false;
        }
    }

    void D3D11NaniteRenderer::UpdatePrediction(const ExternalRenderParams* view)
    {
        auto& st = m_stream;
        const bool enable = st.enabled && view && view->predictiveStreaming && !view->fullGeometry &&
                            view->debugMode == DebugMode::Lit;
        if (!enable && !st.predicting) return;

        bool reset = !enable || !st.predicting;
        if (enable) {
            const auto& vp = view->viewProj;
            // For both RH and LH projection the clip-W column points into the scene.
            const XMVECTOR forward = XMVector3Normalize(XMVectorSet(vp._14, vp._24, vp._34, 0.f));
            const XMVECTOR previous = XMLoadFloat3(&st.lastForward);
            const XMVECTOR step = XMVectorSubtract(XMLoadFloat3(&view->cameraWorldPos), XMLoadFloat3(&st.lastEye));
            const float cosine = XMVectorGetX(XMVector3Dot(forward, previous));
            const float length = XMVectorGetX(XMVector3Length(step));
            reset |= !(cosine > 0.8f && length <= 2048.f);
            st.lead = {};
            st.inverseTurn = { 0, 0, 0, 1 };
            if (!reset) {
                // Eight main views of lead, bounded to one cell and ~23 degrees.
                // Ignore roll. The inverse rotation lets the GPU reuse the current
                // frustum planes, including asymmetric / ultrawide projections.
                XMStoreFloat3(&st.lead, XMVectorScale(step, std::min(8.f, 4096.f / std::max(1.f, length))));
                const XMVECTOR axis = XMVector3Cross(forward, previous);
                const float sine = XMVectorGetX(XMVector3Length(axis));
                if (sine > 1.e-5f) {
                    const float angle = std::min(0.4f, 8.f * std::atan2(sine, cosine));
                    XMStoreFloat4(&st.inverseTurn, XMQuaternionRotationAxis(axis, angle));
                }
            }
            st.lastEye = view->cameraWorldPos;
            XMStoreFloat3(&st.lastForward, forward);
        }
        if (reset) {
            ++st.predictionEpoch;
            st.predicted.clear();
            st.central.clear();
            m_streamStats.prefetchRequests = 0;
        }
        st.predicting = enable;
    }

    void D3D11NaniteRenderer::BeginStreamingFrame()
    {
        m_streamStats.prefetchedThisFrame = 0;
        m_streamStats.streamedInThisFrame = 0;
        m_streamStats.evictedThisFrame = 0;
        m_streamStats.poolBlockedThisFrame = false;
        m_streamStats.budgetBlockedThisFrame = false;
        m_streamStats.tooLargeThisFrame = 0;
        m_streamStats.uploadedMBThisFrame = 0.0;
        m_streamStats.cpuMsThisFrame = 0.0;
        m_streamStats.cpuWaitMsThisFrame = 0.0;
        m_streamStats.feedbackReadbacks = 0;
        m_streamStats.diskReadsThisFrame = 0;
        m_streamStats.diskDeferredThisFrame = 0;
        m_stream.uploadedBytesThisFrame = 0;
    }

    void D3D11NaniteRenderer::UpdateStreaming(bool blocking, bool unlimitedBudget)
    {
        if (!m_stream.enabled || !m_sceneCommitted) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        CollectStreamingFeedback(blocking);
        ProcessStreamingRequests(unlimitedBudget, blocking);
        UploadResidencyIfDirty();
        if (m_stream.bitstream) {
            ResolveBitstreamTimings(blocking);
        }
        m_streamStats.cpuMsThisFrame += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        RefreshStreamingStats();
    }

    void D3D11NaniteRenderer::FlushStreamingSync()
    {
        UpdateStreaming(true, true);
    }

    void D3D11NaniteRenderer::FlushDiskStreamingForTests()
    {
        if (!m_diskLoader) {
            return;
        }
        m_diskLoader->WaitIdle();
        DrainDiskCompletions();
        RefreshStreamingStats();
    }

    bool D3D11NaniteRenderer::RequestDiskRead(std::uint32_t g, bool unlimited)
    {
        StreamingState& st = m_stream;
        if (!m_diskLoader || st.diskState[g] != kDiskNone) {
            return false;
        }
        if (!unlimited && st.diskInFlightBytes + st.diskReadyBytes >= st.diskCacheCapBytes) {
            return false;   // bounded read-ahead: the disk queue never holds more than the payload cache cap
        }
        const StreamGroup& gr = st.groups[g];
        const SnanDiskSource& disk = st.assetDisk[gr.asset];
        if (disk.isSnanV2) {
            if (gr.clusterCount == 0u || gr.asset >= st.assetGroupOffset.size()) {
                st.diskState[g] = kDiskFailed;
                return false;
            }
            const std::uint32_t localGroup = g - st.assetGroupOffset[gr.asset];
            if (localGroup >= disk.snbcGroupSpans.size()) {
                st.diskState[g] = kDiskFailed;
                return false;
            }
            const SnanV2SnbcGroupSpan& gs = disk.snbcGroupSpans[localGroup];
            if (gs.wordCount == 0u || gs.clusterCount != gr.clusterCount ||
                static_cast<std::uint64_t>(gs.clusterOffset) + gs.clusterCount > disk.snbcClusterSpans.size()) {
                st.diskState[g] = kDiskFailed;
                return false;
            }
            DiskPageLoader::Request req;
            req.group = g;
            req.isSnanV2Snbc = true;
            req.encodeBitstream = st.bitstream && gr.asset < st.assetBitstream.size() && st.assetBitstream[gr.asset] != 0u;
            req.posExp = disk.snanV2PosExp;
            req.canopy = st.canopies[gr.asset];
            req.ref.snanFileIndex = disk.fileIndex;
            req.vertexBegin = st.clusters[gr.clusterOffset].srcVertex;
            req.triangleBegin = st.clusters[gr.clusterOffset].srcTriangle;
            req.snbcGroupFileOffset = disk.snbcPayloadFileOffset + static_cast<std::uint64_t>(gs.wordOffset) * 4ull;
            req.snbcGroupWordCount = gs.wordCount;
            req.snbcClusterWordCounts.reserve(gs.clusterCount);
            req.snbcClusterPackedCounts.reserve(gs.clusterCount);
            std::uint32_t cursor = 0u;
            for (std::uint32_t lc = 0u; lc < gs.clusterCount; ++lc) {
                const SnanV2SnbcClusterSpan& cs = disk.snbcClusterSpans[gs.clusterOffset + lc];
                if (cs.wordOffset < gs.wordOffset || cs.wordOffset - gs.wordOffset != cursor ||
                    cursor + cs.wordCount > gs.wordCount) {
                    st.diskState[g] = kDiskFailed;
                    return false;
                }
                req.snbcClusterWordCounts.push_back(cs.wordCount);
                req.snbcClusterPackedCounts.push_back(st.clusters[gr.clusterOffset + lc].packedCounts);
                cursor += cs.wordCount;
            }
            if (cursor != gs.wordCount) {
                st.diskState[g] = kDiskFailed;
                return false;
            }
            st.diskInFlightBytes += static_cast<std::uint64_t>(gs.wordCount) * 4ull;
            ++st.diskInFlight;
            st.diskState[g] = kDiskInFlight;
            m_diskLoader->Submit(std::move(req));
            return true;
        }
        // Covering ranges of every cluster of the group (contiguous in cooked files; gaps are read and ignored).
        std::uint32_t vBegin = 0xFFFFFFFFu, vEnd = 0, tBegin = 0xFFFFFFFFu, tEnd = 0;
        for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
            const StreamCluster& sc = st.clusters[c];
            vBegin = std::min(vBegin, sc.srcVertex);
            vEnd = std::max(vEnd, sc.srcVertex + UnpackClusterVertexCount(sc.packedCounts));
            tBegin = std::min(tBegin, sc.srcTriangle);
            tEnd = std::max(tEnd, sc.srcTriangle + UnpackClusterTriangleCount(sc.packedCounts));
        }
        if (gr.clusterCount == 0 || vEnd <= vBegin || tEnd <= tBegin) {
            st.diskState[g] = kDiskFailed;
            return false;
        }
        DiskPageLoader::Request req;
        req.group = g;
        req.canopy = st.canopies[gr.asset];
        req.ref.snanFileIndex = disk.fileIndex;
        req.ref.vertexFileByteOffset = disk.vertexSectionOffset + static_cast<std::uint64_t>(vBegin) * sizeof(SnanGpuVertex);
        req.ref.vertexCount = vEnd - vBegin;
        req.ref.triangleFileByteOffset = disk.triangleSectionOffset + static_cast<std::uint64_t>(tBegin) * 4u;
        req.ref.triangleCount = tEnd - tBegin;
        req.vertexBegin = vBegin;
        req.triangleBegin = tBegin;
        req.encodeBitstream = st.bitstream && gr.asset < st.assetBitstream.size() && st.assetBitstream[gr.asset] != 0u;
        req.posExp = req.encodeBitstream ? st.assetPosExp[gr.asset] : 0;
        req.clusterSpans.reserve(static_cast<std::size_t>(gr.clusterCount) * 4u);
        if (req.encodeBitstream) {
            req.clusterLods.reserve(gr.clusterCount);
        }
        for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
            const StreamCluster& sc = st.clusters[c];
            req.clusterSpans.push_back(sc.srcVertex - vBegin);
            req.clusterSpans.push_back(UnpackClusterVertexCount(sc.packedCounts));
            req.clusterSpans.push_back(sc.srcTriangle - tBegin);
            req.clusterSpans.push_back(UnpackClusterTriangleCount(sc.packedCounts));
            if (req.encodeBitstream) {
                req.clusterLods.push_back(c < st.clusterLod.size() ? st.clusterLod[c] : 0u);
            }
        }
        st.diskInFlightBytes += static_cast<std::uint64_t>(req.ref.vertexCount) * sizeof(SnanGpuVertex) +
                                static_cast<std::uint64_t>(req.ref.triangleCount) * 4u;
        ++st.diskInFlight;
        st.diskState[g] = kDiskInFlight;
        m_diskLoader->Submit(std::move(req));
        return true;
    }

    void D3D11NaniteRenderer::DrainDiskCompletions()
    {
        StreamingState& st = m_stream;
        if (!m_diskLoader) {
            return;
        }
        std::vector<DiskPageLoader::Result> done;
        m_diskLoader->Drain(done);
        for (auto& r : done) {
            st.diskInFlight = st.diskInFlight > 0 ? st.diskInFlight - 1u : 0u;
            st.diskInFlightBytes = st.diskInFlightBytes > r.bytes ? st.diskInFlightBytes - r.bytes : 0u;
            ++m_streamStats.diskReadsThisFrame;
            if (r.group >= st.groups.size()) {
                continue;
            }
            if (!r.ok) {
                if (r.encodeRejected) {
                    ++m_streamStats.bitstreamEncodeErrors;
                } else {
                    ++m_streamStats.diskReadErrors;
                }
                st.diskState[r.group] = kDiskFailed;   // the resident ancestor keeps rendering (crack-free)
                continue;
            }
            ++m_streamStats.diskReadsTotal;
            m_streamStats.diskReadMBTotal += static_cast<double>(r.bytes) / 1048576.0;
            m_streamStats.diskReadMsTotal += r.ms;
            if (st.groups[r.group].resident || st.diskState[r.group] != kDiskInFlight) {
                st.diskState[r.group] = st.groups[r.group].resident ? kDiskNone : st.diskState[r.group];
                continue;
            }
            DiskPayload payload;
            payload.words = std::move(r.words);
            payload.vertexBegin = r.vertexBegin;
            payload.vertexWords = r.vertexWords;
            payload.triangleBegin = r.triangleBegin;
            payload.readyFrame = m_frameIndex;
            payload.bitstream = r.bitstream;
            payload.clusterOffsets = std::move(r.clusterOffsets);
            st.diskReadyBytes += payload.words.size() * 4u;
            st.diskReady[r.group] = std::move(payload);
            st.diskReadyOrder.emplace_back(r.group, m_frameIndex);
            st.diskState[r.group] = kDiskReady;
        }
        // Bounded payload cache: drop payloads nobody consumed for kStaleFrames (camera moved on) and the oldest ones
        // beyond the cap; they are re-read on demand. FIFO order = arrival order, so the newest closures survive.
        constexpr std::uint64_t kStaleFrames = 120;
        std::size_t head = 0;
        while (head < st.diskReadyOrder.size()) {
            const auto [g, frame] = st.diskReadyOrder[head];
            const auto it = st.diskReady.find(g);
            if (it == st.diskReady.end() || it->second.readyFrame != frame) {
                ++head;   // consumed (or superseded by a newer read listed later)
                continue;
            }
            const bool stale = m_frameIndex > it->second.readyFrame + kStaleFrames;
            if (!stale && st.diskReadyBytes <= st.diskCacheCapBytes) {
                break;
            }
            ++head;
            st.diskReadyBytes -= it->second.words.size() * 4u;
            st.diskReady.erase(it);
            st.diskState[g] = kDiskNone;
        }
        if (head > 0) {
            st.diskReadyOrder.erase(st.diskReadyOrder.begin(), st.diskReadyOrder.begin() + static_cast<std::ptrdiff_t>(head));
        }
        if (st.diskReadyOrder.size() > 4u * st.diskReady.size() + 1024u) {
            std::erase_if(st.diskReadyOrder, [&](const std::pair<std::uint32_t, std::uint64_t>& e) {
                const auto it = st.diskReady.find(e.first);
                return it == st.diskReady.end() || it->second.readyFrame != e.second;
            });
        }
    }

    void D3D11NaniteRenderer::CollectStreamingFeedback(bool blocking)
    {
        StreamingState& st = m_stream;
        std::array<StreamReadbackSlot*, kQueryRingSize> order{};
        std::size_t n = 0;
        for (auto& rb : st.readback) {
            if (rb.pending) {
                order[n++] = &rb;
            }
        }
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n),
            [](const StreamReadbackSlot* a, const StreamReadbackSlot* b) { return a->frameIndex < b->frameIndex; });

        const auto groupCount = static_cast<std::uint32_t>(st.groups.size());
        bool processedAny = false;
        std::vector<std::uint32_t> requests;
        for (std::size_t i = 0; i < n; ++i) {
            StreamReadbackSlot& rb = *order[i];
            // The oldest slot only waits when the whole ring is in flight (GPU >= 4 frames behind the CPU, e.g. an
            // unthrottled headless loop); with Present-throttled frame latency (<= 3) this never stalls.
            const bool wait = blocking || (!m_config.nonblockingReadback && !m_prewarm.active && i == 0 && n == kQueryRingSize);
            D3D11_MAPPED_SUBRESOURCE mapped{};
            const auto w0 = std::chrono::steady_clock::now();
            const HRESULT hr = m_context->Map(rb.staging.Get(), 0, D3D11_MAP_READ, wait ? 0u : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
            if (wait) {
                m_streamStats.cpuWaitMsThisFrame += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
            }
            if (hr == DXGI_ERROR_WAS_STILL_DRAWING) {
                // Keep frame order: newer slots cannot be complete either. Without a Present (headless benchmark /
                // tests) nothing submits the copy, so push the command buffer once the slot is two frames old
                // (Flush never waits for the GPU).
                if (m_frameIndex >= rb.frameIndex + 2u) {
                    m_context->Flush();
                }
                break;
            }
            rb.pending = false;
            if (FAILED(hr)) {
                ++m_streamStats.feedbackDropped;
                continue;
            }
            if (!processedAny) {
                processedAny = true;
                ++st.requestEpoch;
            }
            const auto* req = static_cast<const std::uint32_t*>(mapped.pData);
            const std::uint32_t* used = req + st.groupWords;
            for (std::uint32_t w = 0; w < st.groupWords; ++w) {
                std::uint32_t bits = used[w];
                while (bits) {
                    const std::uint32_t g = w * 32u + static_cast<std::uint32_t>(std::countr_zero(bits));
                    bits &= bits - 1u;
                    if (g < groupCount) {
                        auto& gr = st.groups[g];
                        if (gr.speculative && rb.frameIndex >= gr.lastUsed) {
                            gr.speculative = false;
                            st.speculativeSlots -= gr.clusterCount;
                            if (st.compact || st.compressedVramPool) {
                                st.speculativeBytes = st.speculativeBytes >= gr.uploadBytes ? (st.speculativeBytes - gr.uploadBytes) : 0ull;
                            }
                            ++m_streamStats.totalPrefetchHits;
                        }
                        TouchGroup(g, rb.frameIndex);
                    }
                }
            }
            for (std::uint32_t w = 0; w < st.groupWords; ++w) {
                std::uint32_t bits = req[w];
                while (bits) {
                    const std::uint32_t g = w * 32u + static_cast<std::uint32_t>(std::countr_zero(bits));
                    bits &= bits - 1u;
                    if (g < groupCount && !st.groups[g].resident && st.requestStamp[g] != st.requestEpoch) {
                        st.requestStamp[g] = st.requestEpoch;
                        requests.push_back(g);
                    }
                }
            }
            // Accumulate real demand across completed frames, but only the
            // newest prediction is relevant. A group can occur in both masks
            // when the same mesh appears on and off screen.
            st.predicted.clear();
            st.central.clear();
            if (st.predicting && rb.predictionEpoch == st.predictionEpoch) {
                const auto* hint = used + st.groupWords;
                st.central.assign(hint + st.groupWords, hint + 2u * st.groupWords);
                for (std::uint32_t w = 0; w < st.groupWords; ++w) {
                    std::uint32_t bits = hint[w];
                    while (bits) {
                        const auto g = w * 32u + static_cast<std::uint32_t>(std::countr_zero(bits));
                        bits &= bits - 1u;
                        if (g < groupCount && !st.groups[g].resident && st.requestStamp[g] != st.requestEpoch)
                            st.predicted.push_back(g);
                    }
                }
            }
            m_streamStats.prefetchRequests = static_cast<std::uint32_t>(st.predicted.size());
            m_context->Unmap(rb.staging.Get(), 0);
            st.lastFeedbackFrame = st.haveFeedback ? std::max(st.lastFeedbackFrame, rb.frameIndex) : rb.frameIndex;
            st.eyeFeedback[rb.eye] = rb.frameIndex;
            st.haveFeedback = true;
            ++m_streamStats.feedbackReadbacks;
        }
        // The GPU re-requests everything it still wants every frame: the newest feedback replaces the queue.
        if (processedAny) {
            st.pending = std::move(requests);
        }
    }

    void D3D11NaniteRenderer::ProcessStreamingRequests(bool unlimitedBudget, bool blockingDisk)
    {
        StreamingState& st = m_stream;
        DrainDiskCompletions();
        if (st.pending.empty() && st.predicted.empty()) {
            return;
        }
        const std::uint64_t budget = unlimitedBudget ? std::numeric_limits<std::uint64_t>::max() : st.budgetBytesSetting;
        const std::uint64_t now = m_frameIndex;

        // Coarse first: refines the largest screen areas first and loads ancestors before descendants.
        const auto central = [&](std::uint32_t g) {
            return !st.central.empty() && (st.central[g >> 5u] & (1u << (g & 31u)));
        };
        const auto first = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint32_t da = st.groups[a].depth, db = st.groups[b].depth;
            if (da != db) return da > db;
            if (central(a) != central(b)) return central(a);
            return a < b;
        };
        std::sort(st.pending.begin(), st.pending.end(), first);

        std::vector<std::uint32_t> closure;
        auto visit = [&](auto&& self, std::uint32_t x) -> void {
            StreamGroup& gx = st.groups[x];
            if (gx.resident || gx.visitStamp == st.visitEpoch) {
                return;
            }
            gx.visitStamp = st.visitEpoch;
            for (std::uint32_t e = gx.parentOffset; e < gx.parentOffset + gx.parentCount; ++e) {
                self(self, st.edges[e]);
            }
            closure.push_back(x);   // post-order: every missing ancestor precedes its descendants
        };
        // Every disk-backed member of the closure must have its payload in the ready cache; missing ones are queued
        // on the background reader and the request waits for a later frame. Reads are issued per WHOLE closure and only
        // while in-flight + ready bytes stay under the cache cap (always when nothing is in flight), so partially read
        // closures can never fill the cap and starve each other.
        auto closureOnDisk = [&](bool issue) -> bool {
            bool waiting = false;
            std::uint64_t missingBytes = 0;
            for (const std::uint32_t x : closure) {
                if (!st.groups[x].disk || st.diskState[x] == kDiskReady) {
                    continue;
                }
                waiting = true;
                if (st.diskState[x] == kDiskNone) {
                    missingBytes += st.groups[x].uploadBytes;
                }
            }
            const bool fits = unlimitedBudget || st.diskInFlight == 0 ||
                              st.diskInFlightBytes + st.diskReadyBytes + missingBytes <= st.diskCacheCapBytes;
            if (issue && missingBytes > 0 && fits) {
                for (const std::uint32_t x : closure) {
                    if (st.groups[x].disk && st.diskState[x] == kDiskNone) {
                        RequestDiskRead(x, true);
                    }
                }
            }
            return waiting;
        };

        std::vector<std::uint32_t> closureVerts;
        std::vector<std::uint32_t> closureTris;
        std::vector<std::uint32_t> closureTier1Blocks;
        auto gatherTier1Blocks = [&]() {
            closureTier1Blocks.clear();
            for (const std::uint32_t x : closure) {
                const StreamGroup& gx = st.groups[x];
                if (gx.disk) {
                    const auto it = st.diskReady.find(x);
                    if (it != st.diskReady.end() && it->second.bitstream &&
                        it->second.clusterOffsets.size() == static_cast<std::size_t>(gx.clusterCount) + 1u) {
                        for (std::uint32_t lc = 0u; lc < gx.clusterCount; ++lc) {
                            const std::uint32_t wc = it->second.clusterOffsets[lc + 1u] - it->second.clusterOffsets[lc];
                            closureTier1Blocks.push_back((wc + kTier1BlockWords - 1u) / kTier1BlockWords);
                        }
                    }
                } else {
                    for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                        const std::uint32_t wc = st.bitstreamClusterWords[c];
                        closureTier1Blocks.push_back((wc + kTier1BlockWords - 1u) / kTier1BlockWords);
                    }
                }
            }
        };
        auto canEverFit = [](const CompactPoolAllocator& alloc, std::span<const std::uint32_t> counts) -> bool {
            std::array<std::uint32_t, CompactPoolAllocator::kAllClasses.size() + 1u> need{};
            for (const std::uint32_t c : counts) {
                if (c == 0u) continue;
                const std::uint32_t cls = alloc.ClassForCount(c);
                if (cls == CompactPoolAllocator::kNoClass) return false;
                ++need[cls];
            }
            std::uint64_t pages = 0ull;
            for (std::uint32_t cls = 0u; cls < static_cast<std::uint32_t>(need.size()); ++cls) {
                if (need[cls] == 0u) continue;
                const std::uint32_t cap = alloc.ClassCapacity(cls);
                if (cap == 0u) return false;
                pages += (static_cast<std::uint64_t>(need[cls]) + cap - 1ull) / cap;
            }
            return pages <= alloc.TotalPages();
        };

        auto groupPcieUploadBytes = [&](std::uint32_t x) -> std::uint64_t {
            const StreamGroup& gx = st.groups[x];
            if (st.bitstream && gx.asset < st.assetBitstream.size() && st.assetBitstream[gx.asset] != 0u) {
                if (gx.disk) {
                    const auto it = st.diskReady.find(x);
                    if (it != st.diskReady.end() && it->second.bitstream) {
                        return static_cast<std::uint64_t>(it->second.words.size()) * 4ull +
                               static_cast<std::uint64_t>(gx.clusterCount) * sizeof(BitstreamDecodeCmdGpu);
                    }
                } else {
                    std::uint64_t compBytes = 0ull;
                    for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                        compBytes += static_cast<std::uint64_t>(st.bitstreamClusterWords[c]) * 4ull +
                                     sizeof(BitstreamDecodeCmdGpu);
                    }
                    return compBytes;
                }
            }
            return gx.uploadBytes;
        };

        auto validateClosureBitstream = [&]() -> bool {
            if (!st.bitstream) return true;
            for (const std::uint32_t x : closure) {
                const StreamGroup& gx = st.groups[x];
                if (gx.asset >= st.assetBitstream.size() || !st.assetBitstream[gx.asset]) continue;
                if (gx.disk) {
                    const auto it = st.diskReady.find(x);
                    bool valid = (it != st.diskReady.end() && it->second.bitstream &&
                                  it->second.clusterOffsets.size() == static_cast<std::size_t>(gx.clusterCount) + 1u);
                    if (valid) {
                        const auto& p = it->second;
                        for (std::uint32_t lc = 0; lc < gx.clusterCount; ++lc) {
                            const std::uint32_t c = gx.clusterOffset + lc;
                            const std::uint32_t off = p.clusterOffsets[lc];
                            const std::uint32_t end = p.clusterOffsets[lc + 1u];
                            const std::uint32_t vc = UnpackClusterVertexCount(st.clusters[c].packedCounts);
                            const std::uint32_t tc = UnpackClusterTriangleCount(st.clusters[c].packedCounts);
                            if (end < off || end > p.words.size() ||
                                end - off < kBitstreamFixedClusterHeaderWords ||
                                (p.words[off] & 0xFFu) != vc ||
                                ((p.words[off] >> 8u) & 0xFFu) != tc ||
                                (p.words[off + 9u] >> 16u) != (end - off)) {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if (!valid) {
                        if (it != st.diskReady.end()) {
                            st.diskReadyBytes = st.diskReadyBytes >= it->second.words.size() * 4ull
                                ? (st.diskReadyBytes - it->second.words.size() * 4ull) : 0ull;
                            st.diskReady.erase(it);
                        }
                        st.diskState[x] = kDiskFailed;
                        return false;
                    }
                } else {
                    for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                        const std::uint32_t off = st.bitstreamClusterOffset[c];
                        const std::uint32_t wc = st.bitstreamClusterWords[c];
                        if (off == 0xFFFFFFFFu || wc < kBitstreamFixedClusterHeaderWords ||
                            static_cast<std::size_t>(off) + wc > st.bitstreamWords.size()) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };

        std::vector<std::uint32_t> deferred;
        constexpr std::uint32_t kMaxCompactBlockedSkip = 16u;
        for (int pass = 0; pass < 2; ++pass) {
            deferred.clear();
            bool exhaustedCold = false;
            CompactColdBudget coldBudget{};
            std::uint32_t compactBlockedSkipped = 0u;
            std::size_t i = 0;
            for (; i < st.pending.size(); ++i) {
                const std::uint32_t g = st.pending[i];
                if (st.groups[g].resident) {
                    continue;
                }
                ++st.visitEpoch;
                closure.clear();
                visit(visit, g);
                std::uint64_t bytes = 0;
                std::uint32_t slotsNeeded = 0;
                if (st.compact) {
                    closureVerts.clear();
                    closureTris.clear();
                }
                for (const std::uint32_t x : closure) {
                    const StreamGroup& gx = st.groups[x];
                    slotsNeeded += gx.clusterCount;
                    if (st.compact) {
                        for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                            closureVerts.push_back(UnpackClusterVertexCount(st.clusters[c].packedCounts));
                            closureTris.push_back(UnpackClusterTriangleCount(st.clusters[c].packedCounts));
                        }
                    }
                }
                if (st.compressedVramPool) {
                    // Tier-1 compressed block fit is validated after disk payloads arrive (exact word counts).
                } else if (st.compact ? (!canEverFit(st.vertexAlloc, closureVerts) || !canEverFit(st.triangleAlloc, closureTris))
                                      : (slotsNeeded > st.slotCount)) {
                    ++m_streamStats.tooLargeThisFrame;
                    continue;   // can never fit this pool: the resident ancestor keeps rendering (crack-free)
                }
                if (st.anyDisk) {
                    bool failed = false;
                    for (const std::uint32_t x : closure) {
                        failed |= st.diskState[x] == kDiskFailed;
                    }
                    if (failed) {
                        continue;   // unreadable payload: keep the coarser resident cut
                    }
                    if (closureOnDisk(true)) {
                        deferred.push_back(g);
                        ++m_streamStats.diskDeferredThisFrame;
                        continue;
                    }
                }
                if (!validateClosureBitstream()) {
                    continue;   // fail-closed Layer 1: keep coarser resident cut, never set residency bit
                }
                if (st.compressedVramPool) {
                    gatherTier1Blocks();
                    if (!canEverFit(st.tier1Alloc, closureTier1Blocks)) {
                        ++m_streamStats.tooLargeThisFrame;
                        continue;
                    }
                }
                for (const std::uint32_t x : closure) {
                    bytes += groupPcieUploadBytes(x);
                }
                if (st.uploadedBytesThisFrame > 0 && st.uploadedBytesThisFrame + bytes > budget) {
                    m_streamStats.budgetBlockedThisFrame = true;
                    break;      // per-frame budget spent: continue next frame
                }
                // The closure's resident parents must survive the evictions below.
                for (const std::uint32_t x : closure) {
                    const StreamGroup& gx = st.groups[x];
                    for (std::uint32_t e = gx.parentOffset; e < gx.parentOffset + gx.parentCount; ++e) {
                        const std::uint32_t pe = st.edges[e];
                        const StreamGroup& gp = st.groups[pe];
                        if (gp.resident) {
                            if (st.compact && coldBudget.computed && !gp.pinned && st.IsCold(gp.lastUsed, m_config.stereoFeedback)) {
                                for (std::uint32_t c = gp.clusterOffset; c < gp.clusterOffset + gp.clusterCount; ++c) {
                                    const std::uint64_t vu = st.vertexAlloc.HandleSlottedUnits(st.compactVHandles[c]);
                                    const std::uint64_t tu = st.triangleAlloc.HandleSlottedUnits(st.compactTHandles[c]);
                                    coldBudget.coldVUnits = coldBudget.coldVUnits >= vu ? (coldBudget.coldVUnits - vu) : 0ull;
                                    coldBudget.coldTUnits = coldBudget.coldTUnits >= tu ? (coldBudget.coldTUnits - tu) : 0ull;
                                }
                            }
                            TouchGroup(pe, now);
                        }
                    }
                }
                if (st.compressedVramPool) {
                    const auto bNeed = st.tier1Alloc.ComputeNeed(closureTier1Blocks);
                    const bool fitsNow = st.tier1Alloc.CanAllocate(bNeed);
                    if (!fitsNow && (exhaustedCold || !EvictForTier1Closure(bNeed, exhaustedCold))) {
                        m_streamStats.poolBlockedThisFrame = true;
                        deferred.push_back(g);
                        if (++compactBlockedSkipped >= kMaxCompactBlockedSkip) {
                            ++i;
                            break;
                        }
                        continue;
                    }
                    if (!AllocateClosureTier1(closure)) {
                        m_streamStats.poolBlockedThisFrame = true;
                        deferred.push_back(g);
                        ++i;
                        break;
                    }
                } else if (st.compact) {
                    const auto vNeed = st.vertexAlloc.ComputeNeed(closureVerts);
                    const auto tNeed = st.triangleAlloc.ComputeNeed(closureTris);
                    const bool fitsNow = st.vertexAlloc.CanAllocate(vNeed) && st.triangleAlloc.CanAllocate(tNeed);
                    if (!fitsNow && (exhaustedCold || !EvictForClosure(vNeed, tNeed, coldBudget, exhaustedCold))) {
                        m_streamStats.poolBlockedThisFrame = true;
                        deferred.push_back(g);
                        if (++compactBlockedSkipped >= kMaxCompactBlockedSkip) {
                            ++i;
                            break;
                        }
                        continue; // Skip blocked class so other classes with free slots keep streaming (M2).
                    }
                    if (!AllocateClosureCompact(closure)) {
                        m_streamStats.poolBlockedThisFrame = true;
                        deferred.push_back(g);
                        ++i;
                        break;
                    }
                } else if (st.freeSlots.size() < slotsNeeded && !EvictForSlots(slotsNeeded)) {
                    m_streamStats.poolBlockedThisFrame = true;
                    break;      // pool saturated by geometry in use: keep the cut, retry when something cools down
                }
                for (std::size_t ci = 0; ci < closure.size(); ++ci) {
                    const std::uint32_t x = closure[ci];
                    const std::uint64_t xPcieBytes = groupPcieUploadBytes(x); // capture before MakeGroupResident consumes diskReady
                    if (!MakeGroupResident(x)) {
                        if (st.compressedVramPool) {
                            for (std::size_t rem = ci + 1u; rem < closure.size(); ++rem) {
                                const StreamGroup& grRem = st.groups[closure[rem]];
                                for (std::uint32_t c = grRem.clusterOffset; c < grRem.clusterOffset + grRem.clusterCount; ++c) {
                                    st.tier1Alloc.Free(st.tier1Handles[c]);
                                }
                            }
                        } else if (st.compact) {
                            for (std::size_t rem = ci + 1u; rem < closure.size(); ++rem) {
                                const StreamGroup& grRem = st.groups[closure[rem]];
                                for (std::uint32_t c = grRem.clusterOffset; c < grRem.clusterOffset + grRem.clusterCount; ++c) {
                                    st.vertexAlloc.Free(st.compactVHandles[c]);
                                    st.triangleAlloc.Free(st.compactTHandles[c]);
                                }
                            }
                        }
                        break;
                    }
                    st.uploadedBytesThisFrame += xPcieBytes;
                }
            }
            // Read-ahead for the requests the upload budget postponed: their payloads load while this frame renders.
            if (st.anyDisk) {
                for (std::size_t j = i; j < st.pending.size(); ++j) {
                    const std::uint32_t g = st.pending[j];
                    if (st.groups[g].resident) {
                        continue;
                    }
                    if (!unlimitedBudget && st.diskInFlightBytes + st.diskReadyBytes >= st.diskCacheCapBytes) {
                        break;
                    }
                    ++st.visitEpoch;
                    closure.clear();
                    visit(visit, g);
                    (void)closureOnDisk(true);
                }
            }
            // Remaining queue: requests still waiting on disk, then everything the budget / pool postponed.
            std::vector<std::uint32_t> remaining = deferred;
            remaining.insert(remaining.end(), st.pending.begin() + static_cast<std::ptrdiff_t>(i), st.pending.end());
            st.pending = std::move(remaining);
            if (!blockingDisk || deferred.empty() || !m_diskLoader) {
                break;
            }
            // Deterministic flush (tests / benchmark): wait for the reader, then service the deferred requests.
            m_diskLoader->WaitIdle();
            DrainDiskCompletions();
        }
        // Never evict, enqueue ahead of visible requests, or spend the last
        // eighth of the pool on prediction. Bound both the resident speculative
        // set and the cost of a bad guess, including disk reads still in flight.
        if (!st.predicted.empty() && !m_streamStats.tooLargeThisFrame &&
            !m_streamStats.budgetBlockedThisFrame && !m_streamStats.poolBlockedThisFrame) {
            const std::uint32_t reserve = (st.slotCount + 7u) / 8u;
            const std::uint32_t limit = std::max(2u, reserve);
            const auto cap = std::min<std::uint64_t>(st.budgetBytesSetting / 4u, 512u << 10u);
            std::uint64_t spare = std::min(cap, budget - std::min(st.uploadedBytesThisFrame, budget));
            // Outstanding visible reads may outlast the frame. Append at most
            // 16 hint pages behind them, and stop adding work to a busy reader.
            std::uint32_t left = st.pending.empty() ? 32u : 16u;
            const auto count = std::min<std::size_t>(st.predicted.size(), 256);
            std::partial_sort(st.predicted.begin(), st.predicted.begin() + count, st.predicted.end(), first);
            st.predicted.resize(count);
            for (const auto g : st.predicted) {
                if (!left || !spare) break;
                if (!st.compact && !st.compressedVramPool && (st.freeSlots.size() <= reserve || st.speculativeSlots >= limit)) break;
                if (st.groups[g].resident) continue;
                ++st.visitEpoch;
                closure.clear();
                visit(visit, g);
                if (closure.size() > left) continue;
                std::uint64_t poolBytes = 0;
                std::uint64_t pcieBytes = 0;
                std::uint32_t slots = 0;
                bool failed = false;
                if (st.compact) {
                    closureVerts.clear();
                    closureTris.clear();
                }
                for (const auto x : closure) {
                    const StreamGroup& gx = st.groups[x];
                    poolBytes += gx.uploadBytes;
                    pcieBytes += groupPcieUploadBytes(x);
                    slots += gx.clusterCount;
                    failed |= gx.disk && st.diskState[x] == kDiskFailed;
                    if (st.compact) {
                        for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                            closureVerts.push_back(UnpackClusterVertexCount(st.clusters[c].packedCounts));
                            closureTris.push_back(UnpackClusterTriangleCount(st.clusters[c].packedCounts));
                        }
                    }
                }
                if (failed || pcieBytes > spare) continue;
                if (st.compressedVramPool) {
                    const std::uint64_t byteReserve = (st.tier1PoolBytes + 7ull) / 8ull;
                    const std::uint64_t usedBytes = static_cast<std::uint64_t>(st.tier1Alloc.UsedSlottedUnits()) * kTier1BlockWords * 4ull;
                    const std::uint64_t freeBytes = st.tier1PoolBytes > usedBytes ? (st.tier1PoolBytes - usedBytes) : 0ull;
                    std::uint64_t estCompBytes = 0ull;
                    for (const auto x : closure) {
                        const StreamGroup& gx = st.groups[x];
                        if (gx.disk && st.diskState[x] != kDiskReady) {
                            estCompBytes += std::max<std::uint64_t>(gx.uploadBytes / 3ull, 256ull);
                        } else {
                            estCompBytes += groupPcieUploadBytes(x);
                        }
                    }
                    const std::uint64_t specLimitBytes = std::max<std::uint64_t>(5120ull, byteReserve * 3ull);
                    if (estCompBytes + byteReserve > freeBytes || st.speculativeBytes + poolBytes > specLimitBytes) {
                        continue;
                    }
                } else if (st.compact) {
                    const std::uint64_t byteReserve = (st.compactPoolBytes + 7ull) / 8ull;
                    const std::uint64_t usedBytes = static_cast<std::uint64_t>(st.vertexAlloc.UsedSlottedUnits()) * sizeof(SnanGpuVertex) +
                                                    static_cast<std::uint64_t>(st.triangleAlloc.UsedSlottedUnits()) * 4ull;
                    const std::uint64_t freeBytes = st.compactPoolBytes > usedBytes ? (st.compactPoolBytes - usedBytes) : 0ull;
                    const std::uint64_t specLimitBytes = std::max<std::uint64_t>(5120ull, byteReserve);
                    if (poolBytes + byteReserve > freeBytes || st.speculativeBytes + poolBytes > specLimitBytes ||
                        !st.vertexAlloc.CanAllocate(closureVerts) || !st.triangleAlloc.CanAllocate(closureTris)) {
                        continue;
                    }
                } else if (slots + reserve > st.freeSlots.size() || st.speculativeSlots + slots > limit) {
                    continue;
                }
                if (st.anyDisk && closureOnDisk(false) &&
                    (st.diskInFlight + closure.size() > 128u || st.diskInFlightBytes + poolBytes > (4u << 20u) ||
                     st.diskReadyBytes + st.diskInFlightBytes + poolBytes > st.diskCacheCapBytes / 2u)) continue;
                if (st.anyDisk && closureOnDisk(true)) {
                    spare -= pcieBytes;
                    left -= static_cast<std::uint32_t>(closure.size());
                    continue;
                }
                if (!validateClosureBitstream()) continue;
                if (st.compressedVramPool) {
                    gatherTier1Blocks();
                    if (!st.tier1Alloc.CanAllocate(closureTier1Blocks) || !AllocateClosureTier1(closure)) continue;
                } else if (st.compact && !AllocateClosureCompact(closure)) {
                    continue;
                }
                spare -= pcieBytes;
                left -= static_cast<std::uint32_t>(closure.size());
                for (std::size_t ci = 0; ci < closure.size(); ++ci) {
                    const std::uint32_t x = closure[ci];
                    const std::uint64_t xPcieBytes = groupPcieUploadBytes(x); // capture before MakeGroupResident consumes diskReady
                    if (!MakeGroupResident(x, true)) {
                        if (st.compressedVramPool) {
                            for (std::size_t rem = ci + 1u; rem < closure.size(); ++rem) {
                                const StreamGroup& grRem = st.groups[closure[rem]];
                                for (std::uint32_t c = grRem.clusterOffset; c < grRem.clusterOffset + grRem.clusterCount; ++c) {
                                    st.tier1Alloc.Free(st.tier1Handles[c]);
                                }
                            }
                        } else if (st.compact) {
                            for (std::size_t rem = ci + 1u; rem < closure.size(); ++rem) {
                                const StreamGroup& grRem = st.groups[closure[rem]];
                                for (std::uint32_t c = grRem.clusterOffset; c < grRem.clusterOffset + grRem.clusterCount; ++c) {
                                    st.vertexAlloc.Free(st.compactVHandles[c]);
                                    st.triangleAlloc.Free(st.compactTHandles[c]);
                                }
                            }
                        }
                        break;
                    }
                    st.uploadedBytesThisFrame += xPcieBytes;
                }
            }
        }
        // No retry of obsolete hints. The GPU refreshes them while useful.
        st.predicted.clear();
        DispatchStreamUploads();
        m_streamStats.uploadedMBThisFrame = static_cast<double>(st.uploadedBytesThisFrame) / 1048576.0;
    }

    bool D3D11NaniteRenderer::EvictForSlots(std::uint32_t slotsNeeded)
    {
        StreamingState& st = m_stream;
        if (!st.haveFeedback) {
            return false;
        }
        // Coldest first. Evicting a leaf can turn its parent into a leaf, so a second sweep picks those up.
        for (int sweep = 0; sweep < 2 && st.freeSlots.size() < slotsNeeded; ++sweep) {
            std::uint32_t x = st.lruTail;
            while (x != kNoGroup && st.freeSlots.size() < slotsNeeded) {
                const StreamGroup& gx = st.groups[x];
                const std::uint32_t prev = gx.lruPrev;
                if (gx.resident && !gx.pinned && gx.residentChildren == 0 && st.IsCold(gx.lastUsed, m_config.stereoFeedback)) {
                    EvictGroup(x);
                }
                x = prev;
            }
        }
        return st.freeSlots.size() >= slotsNeeded;
    }

    bool D3D11NaniteRenderer::EvictForClosure(const CompactPoolAllocator::ClassNeed& vNeed,
                                              const CompactPoolAllocator::ClassNeed& tNeed,
                                              CompactColdBudget& coldBudget,
                                              bool& exhaustedCold)
    {
        StreamingState& st = m_stream;
        if (!st.haveFeedback) {
            exhaustedCold = true;
            return false;
        }
        auto fits = [&]() {
            return st.vertexAlloc.CanAllocate(vNeed) && st.triangleAlloc.CanAllocate(tNeed);
        };
        if (fits()) {
            return true;
        }

        // Compute total evictable cold capacity ONCE per ProcessStreamingRequests pass (M1) and maintain
        // it incrementally as groups warm or evict, avoiding repeated full-LRU walks under saturation.
        if (!coldBudget.computed) {
            coldBudget.computed = true;
            coldBudget.coldVUnits = 0ull;
            coldBudget.coldTUnits = 0ull;
            for (std::uint32_t x = st.lruTail; x != kNoGroup; x = st.groups[x].lruPrev) {
                const StreamGroup& gx = st.groups[x];
                if (gx.resident && !gx.pinned && st.IsCold(gx.lastUsed, m_config.stereoFeedback)) {
                    for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                        coldBudget.coldVUnits += st.vertexAlloc.HandleSlottedUnits(st.compactVHandles[c]);
                        coldBudget.coldTUnits += st.triangleAlloc.HandleSlottedUnits(st.compactTHandles[c]);
                    }
                }
            }
        }
        if (coldBudget.coldVUnits == 0ull && coldBudget.coldTUnits == 0ull) {
            exhaustedCold = true;
            return false;
        }
        const std::uint64_t availV = static_cast<std::uint64_t>(st.vertexAlloc.CapacityUnits() - st.vertexAlloc.UsedSlottedUnits()) + coldBudget.coldVUnits;
        const std::uint64_t availT = static_cast<std::uint64_t>(st.triangleAlloc.CapacityUnits() - st.triangleAlloc.UsedSlottedUnits()) + coldBudget.coldTUnits;
        if (availV < st.vertexAlloc.TotalNeededSlottedUnits(vNeed) ||
            availT < st.triangleAlloc.TotalNeededSlottedUnits(tNeed)) {
            // Keep exhaustedCold=false so smaller closures in the queue can still evict cold groups.
            return false;
        }

        auto evictTracked = [&](std::uint32_t gIdx) {
            const StreamGroup& gr = st.groups[gIdx];
            for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                const std::uint64_t vu = st.vertexAlloc.HandleSlottedUnits(st.compactVHandles[c]);
                const std::uint64_t tu = st.triangleAlloc.HandleSlottedUnits(st.compactTHandles[c]);
                coldBudget.coldVUnits = coldBudget.coldVUnits >= vu ? (coldBudget.coldVUnits - vu) : 0ull;
                coldBudget.coldTUnits = coldBudget.coldTUnits >= tu ? (coldBudget.coldTUnits - tu) : 0ull;
            }
            EvictGroup(gIdx);
        };

        auto groupRelievesDeficit = [&](const StreamGroup& gx, std::uint32_t vDeficitMask, std::uint32_t tDeficitMask) -> bool {
            const std::uint32_t vMinCls = vDeficitMask != 0u ? static_cast<std::uint32_t>(std::countr_zero(vDeficitMask)) : 32u;
            const std::uint32_t tMinCls = tDeficitMask != 0u ? static_cast<std::uint32_t>(std::countr_zero(tDeficitMask)) : 32u;
            for (std::uint32_t c = gx.clusterOffset; c < gx.clusterOffset + gx.clusterCount; ++c) {
                if (vDeficitMask != 0u) {
                    const CompactAllocHandle& vh = st.compactVHandles[c];
                    const std::uint8_t cls = st.vertexAlloc.HandleClass(vh);
                    if (cls != CompactPoolAllocator::kNoClass) {
                        if (cls >= vMinCls) return true;
                        std::uint32_t samePage = 0u;
                        for (std::uint32_t c2 = gx.clusterOffset; c2 < gx.clusterOffset + gx.clusterCount; ++c2) {
                            if (st.compactVHandles[c2].page == vh.page) ++samePage;
                        }
                        if (st.vertexAlloc.HandleFreesWholePage(vh, samePage)) return true;
                    }
                }
                if (tDeficitMask != 0u) {
                    const CompactAllocHandle& th = st.compactTHandles[c];
                    const std::uint8_t cls = st.triangleAlloc.HandleClass(th);
                    if (cls != CompactPoolAllocator::kNoClass) {
                        if (cls >= tMinCls) return true;
                        std::uint32_t samePage = 0u;
                        for (std::uint32_t c2 = gx.clusterOffset; c2 < gx.clusterOffset + gx.clusterCount; ++c2) {
                            if (st.compactTHandles[c2].page == th.page) ++samePage;
                        }
                        if (st.triangleAlloc.HandleFreesWholePage(th, samePage)) return true;
                    }
                }
            }
            return false;
        };

        // Stage 1: monotonicity-preserving targeted cold pass prioritizing victims that free a needed/borrowable
        // size-class slot or empty a whole slab page (reusable by any size class).
        std::uint32_t vDeficitMask = st.vertexAlloc.ComputeDeficitClassMask(vNeed);
        std::uint32_t tDeficitMask = st.triangleAlloc.ComputeDeficitClassMask(tNeed);
        for (std::uint32_t sweep = 0u; sweep < kMaxDagLevels; ++sweep) {
            std::uint32_t x = st.lruTail;
            bool evictedAny = false;
            while (x != kNoGroup) {
                const StreamGroup& gx = st.groups[x];
                const std::uint32_t prev = gx.lruPrev;
                if (gx.resident && !gx.pinned && gx.residentChildren == 0 && st.IsCold(gx.lastUsed, m_config.stereoFeedback) &&
                    groupRelievesDeficit(gx, vDeficitMask, tDeficitMask)) {
                    evictTracked(x);
                    evictedAny = true;
                    if (fits()) {
                        return true;
                    }
                    vDeficitMask = st.vertexAlloc.ComputeDeficitClassMask(vNeed);
                    tDeficitMask = st.triangleAlloc.ComputeDeficitClassMask(tNeed);
                }
                x = prev;
            }
            if (!evictedAny) {
                break;
            }
        }

        // Stage 2: general cold LRU fallback sweeping up to kMaxDagLevels (32) so deep cold DAG ancestors
        // (depth 4..8 in Tamriel) are never stranded while freeing mixed pages across classes.
        for (std::uint32_t sweep = 0u; sweep < kMaxDagLevels; ++sweep) {
            std::uint32_t x = st.lruTail;
            bool evictedAny = false;
            while (x != kNoGroup) {
                const StreamGroup& gx = st.groups[x];
                const std::uint32_t prev = gx.lruPrev;
                if (gx.resident && !gx.pinned && gx.residentChildren == 0 && st.IsCold(gx.lastUsed, m_config.stereoFeedback)) {
                    evictTracked(x);
                    evictedAny = true;
                    if (fits()) {
                        return true;
                    }
                }
                x = prev;
            }
            if (!evictedAny) {
                break;
            }
        }
        exhaustedCold = true;
        return false;
    }

    bool D3D11NaniteRenderer::AllocateClosureCompact(std::span<const std::uint32_t> closure)
    {
        StreamingState& st = m_stream;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> byVerts;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> byTris;
        for (const std::uint32_t g : closure) {
            const StreamGroup& gr = st.groups[g];
            for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                const StreamCluster& sc = st.clusters[c];
                byVerts.emplace_back(UnpackClusterVertexCount(sc.packedCounts), c);
                byTris.emplace_back(UnpackClusterTriangleCount(sc.packedCounts), c);
            }
        }
        // Descending order matches CanAllocate's largest-to-smallest simulation + larger-class borrow.
        std::sort(byVerts.begin(), byVerts.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(byTris.begin(), byTris.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        bool ok = true;
        for (const auto& [vc, c] : byVerts) {
            if (!st.vertexAlloc.Allocate(vc, st.compactVHandles[c])) {
                ok = false;
                break;
            }
        }
        if (ok) {
            for (const auto& [tc, c] : byTris) {
                if (!st.triangleAlloc.Allocate(tc, st.compactTHandles[c])) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            assert(false && "AllocateClosureCompact failed after CanAllocate succeeded");
            for (const auto& [vc, c] : byVerts) {
                (void)vc;
                st.vertexAlloc.Free(st.compactVHandles[c]);
            }
            for (const auto& [tc, c] : byTris) {
                (void)tc;
                st.triangleAlloc.Free(st.compactTHandles[c]);
            }
            return false;
        }
        return true;
    }

    bool D3D11NaniteRenderer::EvictForTier1Closure(const CompactPoolAllocator::ClassNeed& bNeed, bool& exhaustedCold)
    {
        StreamingState& st = m_stream;
        if (!st.haveFeedback) {
            exhaustedCold = true;
            return false;
        }
        if (st.tier1Alloc.CanAllocate(bNeed)) {
            return true;
        }
        for (int sweep = 0; sweep < 2; ++sweep) {
            std::uint32_t x = st.lruTail;
            bool evictedAny = false;
            while (x != kNoGroup) {
                const StreamGroup& gx = st.groups[x];
                const std::uint32_t prev = gx.lruPrev;
                if (gx.resident && !gx.pinned && gx.residentChildren == 0 && st.IsCold(gx.lastUsed, m_config.stereoFeedback)) {
                    EvictGroup(x);
                    evictedAny = true;
                    if (st.tier1Alloc.CanAllocate(bNeed)) {
                        return true;
                    }
                }
                x = prev;
            }
            if (!evictedAny) break;
        }
        exhaustedCold = true;
        return false;
    }

    bool D3D11NaniteRenderer::AllocateClosureTier1(std::span<const std::uint32_t> closure)
    {
        StreamingState& st = m_stream;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> byBlocks;
        for (const std::uint32_t g : closure) {
            const StreamGroup& gr = st.groups[g];
            const DiskPayload* payload = nullptr;
            if (gr.disk) {
                const auto it = st.diskReady.find(g);
                if (it != st.diskReady.end() && it->second.bitstream) payload = &it->second;
            }
            for (std::uint32_t lc = 0u; lc < gr.clusterCount; ++lc) {
                const std::uint32_t c = gr.clusterOffset + lc;
                std::uint32_t wc = 0u;
                if (payload && lc + 1u < payload->clusterOffsets.size()) {
                    wc = payload->clusterOffsets[lc + 1u] - payload->clusterOffsets[lc];
                } else if (!gr.disk && c < st.bitstreamClusterWords.size()) {
                    wc = st.bitstreamClusterWords[c];
                }
                const std::uint32_t blks = wc ? ((wc + kTier1BlockWords - 1u) / kTier1BlockWords) : 0u;
                byBlocks.emplace_back(blks, c);
            }
        }
        std::sort(byBlocks.begin(), byBlocks.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        bool ok = true;
        for (const auto& [blks, c] : byBlocks) {
            if (!st.tier1Alloc.Allocate(blks, st.tier1Handles[c])) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (const auto& [blks, c] : byBlocks) {
                (void)blks;
                st.tier1Alloc.Free(st.tier1Handles[c]);
            }
            return false;
        }
        return true;
    }

    void D3D11NaniteRenderer::EvictGroup(std::uint32_t g)
    {
        StreamingState& st = m_stream;
        StreamGroup& gr = st.groups[g];
        for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
            StreamCluster& sc = st.clusters[c];
            if (st.compressedVramPool) {
                st.tier1Alloc.Free(st.tier1Handles[c]);
            } else if (st.compact) {
                st.vertexAlloc.Free(st.compactVHandles[c]);
                st.triangleAlloc.Free(st.compactTHandles[c]);
            } else if (sc.slot != 0xFFFFFFFFu) {
                st.freeSlots.push_back(sc.slot);
                sc.slot = 0xFFFFFFFFu;
            }
        }
        if (gr.speculative) {
            st.speculativeSlots -= gr.clusterCount;
            if (st.compact || st.compressedVramPool) {
                st.speculativeBytes = st.speculativeBytes >= gr.uploadBytes ? (st.speculativeBytes - gr.uploadBytes) : 0ull;
            }
            gr.speculative = false;
            ++m_streamStats.prefetchDiscards;
        }
        gr.resident = false;
        SetResidentBit(g, false);
        for (std::uint32_t e = gr.parentOffset; e < gr.parentOffset + gr.parentCount; ++e) {
            StreamGroup& p = st.groups[st.edges[e]];
            if (p.residentChildren > 0) {
                --p.residentChildren;
            }
        }
        LruRemove(g);
        if (st.assetResidentGroups[gr.asset]-- == st.assetGroupCount[gr.asset]) {
            st.residencyBits[st.groupWords + (gr.asset >> 5u)] &= ~(1u << (gr.asset & 31u));
        }
        --st.residentCount;
        ++m_streamStats.evictedThisFrame;
        ++m_streamStats.totalEvicted;
    }

    bool D3D11NaniteRenderer::MakeGroupResident(std::uint32_t g, bool speculative)
    {
        StreamingState& st = m_stream;
        StreamGroup& gr = st.groups[g];
        const DiskPayload* payload = nullptr;
        auto payloadIt = st.diskReady.end();
        if (gr.disk) {
            payloadIt = st.diskReady.find(g);
            payload = payloadIt != st.diskReady.end() ? &payloadIt->second : nullptr;
        }
        bool allUploaded = true;
        if (st.compressedVramPool) {
            for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                assert(st.tier1Handles[c].Valid());
                if (!QueueClusterUpload(c, gr.asset, c - gr.clusterOffset, payload)) {
                    allUploaded = false;
                    break;
                }
            }
            if (!allUploaded) {
                for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                    st.tier1Alloc.Free(st.tier1Handles[c]);
                }
            }
        } else if (st.compact) {
            for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                assert(st.compactVHandles[c].Valid() && st.compactTHandles[c].Valid());
                if (!QueueClusterUpload(c, gr.asset, c - gr.clusterOffset, payload)) {
                    allUploaded = false;
                    break;
                }
            }
            if (!allUploaded) {
                for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                    st.vertexAlloc.Free(st.compactVHandles[c]);
                    st.triangleAlloc.Free(st.compactTHandles[c]);
                }
            }
        } else {
            std::uint32_t allocatedEnd = gr.clusterOffset;
            for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                st.clusters[c].slot = st.freeSlots.back();
                st.freeSlots.pop_back();
                allocatedEnd = c + 1u;
                if (!QueueClusterUpload(c, gr.asset, c - gr.clusterOffset, payload)) {
                    allUploaded = false;
                    break;
                }
            }
            if (!allUploaded) {
                for (std::uint32_t c = gr.clusterOffset; c < allocatedEnd; ++c) {
                    if (st.clusters[c].slot != 0xFFFFFFFFu) {
                        st.freeSlots.push_back(st.clusters[c].slot);
                        st.clusters[c].slot = 0xFFFFFFFFu;
                    }
                }
            }
        }
        if (gr.disk) {
            // The payload now lives in the upload batch / GPU pool (or failed upload): free the CPU copy so retry is clean.
            if (payloadIt != st.diskReady.end()) {
                st.diskReadyBytes -= payloadIt->second.words.size() * 4u;
                st.diskReady.erase(payloadIt);
            }
            st.diskState[g] = kDiskNone;
        }
        if (!allUploaded) {
            return false;
        }
        gr.resident = true;
        SetResidentBit(g, true);
        for (std::uint32_t e = gr.parentOffset; e < gr.parentOffset + gr.parentCount; ++e) {
            ++st.groups[st.edges[e]].residentChildren;
        }
        gr.lastUsed = m_frameIndex;
        gr.speculative = speculative;
        if (speculative) {
            // Leave unconfirmed predictions at the cold end until actual use.
            gr.lruNext = kNoGroup;
            gr.lruPrev = st.lruTail;
            if (st.lruTail != kNoGroup) st.groups[st.lruTail].lruNext = g;
            else st.lruHead = g;
            st.lruTail = g;
            st.speculativeSlots += gr.clusterCount;
            if (st.compact || st.compressedVramPool) st.speculativeBytes += gr.uploadBytes;
            ++m_streamStats.prefetchedThisFrame;
            ++m_streamStats.totalPrefetched;
        } else {
            LruPushFront(g);
        }
        if (++st.assetResidentGroups[gr.asset] == st.assetGroupCount[gr.asset]) {
            st.residencyBits[st.groupWords + (gr.asset >> 5u)] |= 1u << (gr.asset & 31u);
        }
        ++st.residentCount;
        ++m_streamStats.streamedInThisFrame;
        ++m_streamStats.totalStreamedIn;
        return true;
    }

    bool D3D11NaniteRenderer::QueueClusterUpload(std::uint32_t clusterIndex, std::uint32_t assetIndex,
                                                  std::uint32_t localClusterIndex, const DiskPayload* payload)
    {
        StreamingState& st = m_stream;
        const StreamCluster& sc = st.clusters[clusterIndex];
        const std::uint32_t vc = UnpackClusterVertexCount(sc.packedCounts);
        const std::uint32_t tc = UnpackClusterTriangleCount(sc.packedCounts);
        if (st.compressedVramPool) {
            std::span<const std::uint32_t> bsRec;
            if (payload && payload->bitstream && localClusterIndex + 1u < payload->clusterOffsets.size()) {
                const std::uint32_t off = payload->clusterOffsets[localClusterIndex];
                const std::uint32_t end = payload->clusterOffsets[localClusterIndex + 1u];
                if (end >= off && end <= payload->words.size()) {
                    bsRec = std::span<const std::uint32_t>(payload->words).subspan(off, end - off);
                }
            } else if (!payload && clusterIndex < st.bitstreamClusterOffset.size()) {
                const std::uint32_t off = st.bitstreamClusterOffset[clusterIndex];
                const std::uint32_t wc = st.bitstreamClusterWords[clusterIndex];
                if (off != 0xFFFFFFFFu && static_cast<std::size_t>(off) + wc <= st.bitstreamWords.size()) {
                    bsRec = std::span<const std::uint32_t>(st.bitstreamWords).subspan(off, wc);
                }
            }
            const auto recWords = static_cast<std::uint32_t>(bsRec.size());
            const CompactAllocHandle& h = st.tier1Handles[clusterIndex];
            const std::uint32_t dstWordOff = m_decodedCache.tier1PinnedWords + h.offset * kTier1BlockWords;
            const bool validRec = !bsRec.empty() && recWords >= kBitstreamFixedClusterHeaderWords &&
                                  recWords <= 4095u && recWords <= st.uploadDataCapacityWords &&
                                  (bsRec[0] & 0xFFu) == vc && ((bsRec[0] >> 8u) & 0xFFu) == tc &&
                                  (bsRec[9] >> 16u) == recWords &&
                                  h.Valid() && dstWordOff <= m_decodedCache.tier1TotalWords &&
                                  recWords <= m_decodedCache.tier1TotalWords - dstWordOff;
            if (!validRec || !m_decodedCache.csCompressedUpload || !m_streamUploadCmds.buffer) {
                return false;
            }
            if (st.batchMode != UploadBatchMode::None && st.batchMode != UploadBatchMode::CompressedTier1) {
                DispatchStreamUploads();
            }
            if (st.batchCmds >= st.uploadCmdCapacity || st.batchWords + recWords > st.uploadDataCapacityWords) {
                DispatchStreamUploads();
            }
            if (!st.mappedData) {
                D3D11_MAPPED_SUBRESOURCE md{}, mc{};
                if (FAILED(m_context->Map(m_streamUploadData.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &md))) {
                    return false;
                }
                if (FAILED(m_context->Map(m_streamUploadCmds.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mc))) {
                    m_context->Unmap(m_streamUploadData.buffer.Get(), 0);
                    return false;
                }
                st.mappedData = static_cast<std::uint32_t*>(md.pData);
                st.mappedCmds = static_cast<std::uint32_t*>(mc.pData);
                st.batchMode = UploadBatchMode::CompressedTier1;
                st.batchCmds = 0u;
                st.batchWords = 0u;
            }
            std::uint32_t* cmd = st.mappedCmds + static_cast<std::size_t>(st.batchCmds) * 4u;
            cmd[0] = clusterIndex;
            cmd[1] = dstWordOff;
            cmd[2] = st.batchWords;
            cmd[3] = (recWords & 0xFFFu) | (assetIndex << 12u);
            std::memcpy(st.mappedData + st.batchWords, bsRec.data(), static_cast<std::size_t>(recWords) * 4u);
            st.batchWords += recWords;
            ++st.batchCmds;

            m_streamStats.bitstreamCompressedUploadBytes += static_cast<std::uint64_t>(recWords) * 4ull + 16ull;
            m_streamStats.bitstreamUncompressedUploadBytes += static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) +
                                                              static_cast<std::uint64_t>(tc) * 4ull + 16ull;
            ++m_streamStats.bitstreamTranscodedClusters;
            m_streamStats.bitstreamTranscodedTriangles += tc;
            return true;
        }
        const std::uint32_t dstVOff = st.pinnedVertices + (st.compact ? st.compactVHandles[clusterIndex].offset : sc.slot * st.slotVertices);
        const std::uint32_t dstTOff = st.pinnedTriangles + (st.compact ? st.compactTHandles[clusterIndex].offset : sc.slot * st.slotTriangles);
        const std::uint32_t totalPoolV = st.pinnedVertices + (st.compact ? st.poolVertices : st.slotCount * st.slotVertices);
        const std::uint32_t totalPoolT = st.pinnedTriangles + (st.compact ? st.poolTriangles : st.slotCount * st.slotTriangles);

        const bool isBitstreamCluster = st.bitstream && assetIndex < st.assetBitstream.size() && st.assetBitstream[assetIndex] != 0u;
        std::span<const std::uint32_t> bsRec;
        if (isBitstreamCluster) {
            if (payload && payload->bitstream && localClusterIndex + 1u < payload->clusterOffsets.size()) {
                const std::uint32_t off = payload->clusterOffsets[localClusterIndex];
                const std::uint32_t end = payload->clusterOffsets[localClusterIndex + 1u];
                if (end >= off && end <= payload->words.size()) {
                    bsRec = std::span<const std::uint32_t>(payload->words).subspan(off, end - off);
                }
            } else if (!payload && clusterIndex < st.bitstreamClusterOffset.size()) {
                const std::uint32_t off = st.bitstreamClusterOffset[clusterIndex];
                const std::uint32_t wc = st.bitstreamClusterWords[clusterIndex];
                if (off != 0xFFFFFFFFu && static_cast<std::size_t>(off) + wc <= st.bitstreamWords.size()) {
                    bsRec = std::span<const std::uint32_t>(st.bitstreamWords).subspan(off, wc);
                }
            }

            const bool dstFits = (dstVOff <= totalPoolV && vc <= totalPoolV - dstVOff) &&
                                 (dstTOff <= totalPoolT && tc <= totalPoolT - dstTOff);
            const bool recFits = !bsRec.empty() && bsRec.size() <= st.uploadDataCapacityWords &&
                                 bsRec.size() >= kBitstreamFixedClusterHeaderWords &&
                                 (bsRec[0] & 0xFFu) == vc && ((bsRec[0] >> 8u) & 0xFFu) == tc &&
                                 (bsRec[9] >> 16u) == bsRec.size();
            if (!m_forceBitstreamCpuFallbackForTests && dstFits && recFits && m_csBitstreamDecode && m_streamBitstreamCmds.buffer) {
                if (st.batchMode == UploadBatchMode::Scatter) {
                    DispatchStreamUploads();
                }
                const auto recWords = static_cast<std::uint32_t>(bsRec.size());
                if (st.batchCmds >= st.bitstreamUploadCmdCapacity || st.batchWords + recWords > st.uploadDataCapacityWords) {
                    DispatchStreamUploads();
                }
                if (!st.mappedData) {
                    D3D11_MAPPED_SUBRESOURCE md{}, mc{};
                    if (SUCCEEDED(m_context->Map(m_streamUploadData.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &md))) {
                        if (SUCCEEDED(m_context->Map(m_streamBitstreamCmds.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mc))) {
                            st.mappedData = static_cast<std::uint32_t*>(md.pData);
                            st.mappedBitstreamCmds = static_cast<BitstreamDecodeCmdGpu*>(mc.pData);
                            st.batchMode = UploadBatchMode::Bitstream;
                            st.batchCmds = 0;
                            st.batchWords = 0;
                        } else {
                            m_context->Unmap(m_streamUploadData.buffer.Get(), 0);
                        }
                    }
                }
                if (st.mappedData && st.mappedBitstreamCmds && st.batchMode == UploadBatchMode::Bitstream) {
                    BitstreamDecodeCmdGpu cmd{};
                    cmd.clusterIndex = clusterIndex;
                    cmd.dstVertexOffset = dstVOff;
                    cmd.dstTriangleOffset = dstTOff;
                    cmd.srcWordOffset = st.batchWords;
                    cmd.srcWordLimit = st.batchWords + recWords;
                    cmd.dstVertexCapacity = totalPoolV;
                    cmd.dstTriangleCapacity = totalPoolT;
                    cmd.flags = kBitstreamDecodeFlagPatchCluster;
                    if (assetIndex < st.canopies.size() && st.canopies[assetIndex].density > 0.f) {
                        const TreeCanopy& cp = st.canopies[assetIndex];
                        std::copy_n(cp.center, 3, cmd.canopyCenter);
                        cmd.canopyDensity = cp.density;
                        std::copy_n(cp.inverse, 3, cmd.canopyInverse);
                    }
                    st.mappedBitstreamCmds[st.batchCmds] = cmd;
                    std::memcpy(st.mappedData + st.batchWords, bsRec.data(), static_cast<std::size_t>(recWords) * 4u);
                    st.batchWords += recWords;
                    ++st.batchCmds;

                    m_streamStats.bitstreamCompressedUploadBytes += static_cast<std::uint64_t>(recWords) * 4ull + sizeof(BitstreamDecodeCmdGpu);
                    m_streamStats.bitstreamUncompressedUploadBytes += static_cast<std::uint64_t>(vc) * sizeof(SnanGpuVertex) +
                                                                      static_cast<std::uint64_t>(tc) * 4ull + 16ull;
                    ++m_streamStats.bitstreamTranscodedClusters;
                    m_streamStats.bitstreamTranscodedTriangles += tc;
                    return true;
                }
            }
            // Crack-free fallback for bitstream cluster: decode via CPU reference codec BEFORE mapping/writing any scatter command.
            // If fallback decode fails (or record is missing), return false immediately so residency is withheld (fail-closed).
            ++m_streamStats.bitstreamFallbackClusters;
        }

        std::vector<SnanGpuVertex> decodedFbV;
        std::vector<std::uint32_t> decodedFbT;
        const void* srcV = nullptr;
        const void* srcT = nullptr;
        if (isBitstreamCluster) {
            if (bsRec.empty()) {
                return false;
            }
            BitstreamCanopyParams cpParams{};
            const BitstreamCanopyParams* cpPtr = nullptr;
            if (assetIndex < st.canopies.size() && st.canopies[assetIndex].density > 0.f) {
                std::copy_n(st.canopies[assetIndex].center, 3, cpParams.center);
                std::copy_n(st.canopies[assetIndex].inverse, 3, cpParams.inverse);
                cpParams.density = st.canopies[assetIndex].density;
                cpPtr = &cpParams;
            }
            if (!DecodeClusterBitstream(bsRec, decodedFbV, decodedFbT, cpPtr) ||
                decodedFbV.size() != vc || decodedFbT.size() != tc) {
                return false;
            }
            srcV = decodedFbV.data();
            srcT = decodedFbT.data();
        } else if (payload && !payload->bitstream) {
            srcV = payload->words.data() + static_cast<std::size_t>(sc.srcVertex - payload->vertexBegin) * 8u;
            srcT = payload->words.data() + payload->vertexWords + (sc.srcTriangle - payload->triangleBegin);
        } else if (static_cast<std::size_t>(sc.srcVertex) + vc <= st.vertices.size() && static_cast<std::size_t>(sc.srcTriangle) + tc <= st.triangles.size()) {
            srcV = st.vertices.data() + sc.srcVertex;
            srcT = st.triangles.data() + sc.srcTriangle;
        } else {
            return false;
        }

        // Uncompressed / fallback scatter path (StreamScatterCS).
        if (st.batchMode == UploadBatchMode::Bitstream) {
            DispatchStreamUploads();
        }
        if (!EnsureScatterCmdBuffer()) {
            return false;
        }
        const std::uint32_t words = vc * 8u + tc;
        if (st.batchCmds >= st.uploadCmdCapacity || st.batchWords + words > st.uploadDataCapacityWords) {
            DispatchStreamUploads();
        }
        if (!st.mappedData) {
            D3D11_MAPPED_SUBRESOURCE md{}, mc{};
            if (FAILED(m_context->Map(m_streamUploadData.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &md))) {
                return false;
            }
            if (FAILED(m_context->Map(m_streamUploadCmds.buffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mc))) {
                m_context->Unmap(m_streamUploadData.buffer.Get(), 0);
                return false;
            }
            st.mappedData = static_cast<std::uint32_t*>(md.pData);
            st.mappedCmds = static_cast<std::uint32_t*>(mc.pData);
            st.batchMode = UploadBatchMode::Scatter;
            st.batchCmds = 0;
            st.batchWords = 0;
        }
        std::uint32_t* cmd = st.mappedCmds + static_cast<std::size_t>(st.batchCmds) * 4u;
        cmd[0] = clusterIndex;
        cmd[1] = dstVOff;
        cmd[2] = dstTOff;
        cmd[3] = st.batchWords;
        std::memcpy(st.mappedData + st.batchWords, srcV, static_cast<std::size_t>(vc) * sizeof(SnanGpuVertex));
        std::memcpy(st.mappedData + st.batchWords + vc * 8u, srcT, static_cast<std::size_t>(tc) * 4u);
        st.batchWords += words;
        ++st.batchCmds;
        return true;
    }

    void D3D11NaniteRenderer::DispatchStreamUploads()
    {
        StreamingState& st = m_stream;
        if (!st.mappedData) {
            return;
        }
        const UploadBatchMode mode = st.batchMode;
        m_context->Unmap(m_streamUploadData.buffer.Get(), 0);
        if (mode == UploadBatchMode::Bitstream && st.mappedBitstreamCmds) {
            m_context->Unmap(m_streamBitstreamCmds.buffer.Get(), 0);
        } else if (st.mappedCmds) {
            m_context->Unmap(m_streamUploadCmds.buffer.Get(), 0);
        }
        st.mappedData = nullptr;
        st.mappedCmds = nullptr;
        st.mappedBitstreamCmds = nullptr;
        st.batchMode = UploadBatchMode::None;
        if (st.batchCmds == 0) {
            return;
        }

        if (mode == UploadBatchMode::CompressedTier1) {
            DecodedCacheConstants c{};
            c.uploadCmdCount = st.batchCmds;
            UpdateDecodedCacheCB(c);
            ID3D11Buffer* dcCb = m_decodedCache.cb.Get();
            m_context->CSSetConstantBuffers(4, 1, &dcCb);
            ID3D11ShaderResourceView* srvs[2] = { m_streamUploadCmds.srv.Get(), m_streamUploadData.srv.Get() };
            m_context->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[2] = {
                m_decodedCache.compressedVramWords.uav.Get(),
                m_decodedCache.compressedClusterMeta.uav.Get()
            };
            m_context->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
            m_context->CSSetShader(m_decodedCache.csCompressedUpload.Get(), nullptr, 0);
            Dispatch2D(st.batchCmds);
            ID3D11ShaderResourceView* nullSrvs[2] = {};
            ID3D11UnorderedAccessView* nullUavs[2] = {};
            m_context->CSSetShaderResources(0, 2, nullSrvs);
            m_context->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
            m_context->CSSetShader(nullptr, nullptr, 0);
            ID3D11Buffer* nullCb = nullptr;
            m_context->CSSetConstantBuffers(4, 1, &nullCb);
        } else if (mode == UploadBatchMode::Bitstream) {
            ResolveBitstreamTimings(false);
            BitstreamTimingSlot* ts = nullptr;
            if (m_config.enableTimestamps) {
                for (std::size_t k = 0; k < m_bitstreamTiming.size(); ++k) {
                    auto& cand = m_bitstreamTiming[(m_bitstreamTimingCursor + k) % m_bitstreamTiming.size()];
                    if (!cand.pending && cand.disjoint && cand.start && cand.end) {
                        ts = &cand;
                        m_bitstreamTimingCursor = static_cast<std::uint32_t>((m_bitstreamTimingCursor + k + 1u) % m_bitstreamTiming.size());
                        break;
                    }
                }
            }
            if (ts) {
                m_context->Begin(ts->disjoint.Get());
                m_context->End(ts->start.Get());
            } else if (m_config.enableTimestamps) {
                ++m_streamStats.bitstreamTranscodeDroppedSamples;
            }
            SetDispatchConstants(0u, { st.batchCmds });
            ID3D11Buffer* cbs[2] = { m_frameCb.Get(), m_dispatchCb.Get() };
            m_context->CSSetConstantBuffers(0, 2, cbs);
            ID3D11ShaderResourceView* srvs[2] = { m_streamBitstreamCmds.srv.Get(), m_streamUploadData.srv.Get() };
            m_context->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[3] = { m_vertices.uav.Get(), m_triangles.uav.Get(), m_clusters.uav.Get() };
            m_context->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            m_context->CSSetShader(m_csBitstreamDecode.Get(), nullptr, 0);
            Dispatch2D(st.batchCmds);
            ID3D11ShaderResourceView* nullSrvs[2] = {};
            ID3D11UnorderedAccessView* nullUavs[3] = {};
            m_context->CSSetShaderResources(0, 2, nullSrvs);
            m_context->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
            m_context->CSSetShader(nullptr, nullptr, 0);
            if (ts) {
                m_context->End(ts->end.Get());
                m_context->End(ts->disjoint.Get());
                ts->pending = true;
                ts->retired = false;
                ts->frameIndex = m_frameIndex;
            }
        } else {
            SetDispatchConstants(0u, { st.batchCmds });
            ID3D11Buffer* cbs[2] = { m_frameCb.Get(), m_dispatchCb.Get() };
            m_context->CSSetConstantBuffers(0, 2, cbs);
            ID3D11ShaderResourceView* srvs[2] = { m_streamUploadCmds.srv.Get(), m_streamUploadData.srv.Get() };
            m_context->CSSetShaderResources(0, 2, srvs);
            ID3D11UnorderedAccessView* uavs[3] = { m_vertices.uav.Get(), m_triangles.uav.Get(), m_clusters.uav.Get() };
            m_context->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
            m_context->CSSetShader(m_csStreamScatter.Get(), nullptr, 0);
            Dispatch2D(st.batchCmds);
            ID3D11ShaderResourceView* nullSrvs[2] = {};
            ID3D11UnorderedAccessView* nullUavs[3] = {};
            m_context->CSSetShaderResources(0, 2, nullSrvs);
            m_context->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);
            m_context->CSSetShader(nullptr, nullptr, 0);
        }
        st.batchCmds = 0;
        st.batchWords = 0;
    }

    void D3D11NaniteRenderer::UploadResidencyIfDirty()
    {
        if (m_stream.residencyDirty && m_residency.buffer) {
            m_context->UpdateSubresource(m_residency.buffer.Get(), 0, nullptr, m_stream.residencyBits.data(), 0, 0);
            m_stream.residencyDirty = false;
        }
    }

    void D3D11NaniteRenderer::SetResidentBit(std::uint32_t g, bool resident)
    {
        std::uint32_t& w = m_stream.residencyBits[g >> 5u];
        const std::uint32_t bit = 1u << (g & 31u);
        w = resident ? (w | bit) : (w & ~bit);
        m_stream.residencyDirty = true;
    }

    void D3D11NaniteRenderer::LruRemove(std::uint32_t g)
    {
        StreamingState& st = m_stream;
        StreamGroup& gr = st.groups[g];
        if (gr.lruPrev != kNoGroup) {
            st.groups[gr.lruPrev].lruNext = gr.lruNext;
        } else if (st.lruHead == g) {
            st.lruHead = gr.lruNext;
        }
        if (gr.lruNext != kNoGroup) {
            st.groups[gr.lruNext].lruPrev = gr.lruPrev;
        } else if (st.lruTail == g) {
            st.lruTail = gr.lruPrev;
        }
        gr.lruPrev = gr.lruNext = kNoGroup;
    }

    void D3D11NaniteRenderer::LruPushFront(std::uint32_t g)
    {
        StreamingState& st = m_stream;
        StreamGroup& gr = st.groups[g];
        gr.lruPrev = kNoGroup;
        gr.lruNext = st.lruHead;
        if (st.lruHead != kNoGroup) {
            st.groups[st.lruHead].lruPrev = g;
        }
        st.lruHead = g;
        if (st.lruTail == kNoGroup) {
            st.lruTail = g;
        }
    }

    void D3D11NaniteRenderer::TouchGroup(std::uint32_t g, std::uint64_t frame)
    {
        StreamGroup& gr = m_stream.groups[g];
        if (!gr.resident || gr.pinned) {
            return;
        }
        gr.lastUsed = std::max(gr.lastUsed, frame);
        if (m_stream.lruHead != g) {
            LruRemove(g);
            LruPushFront(g);
        }
    }

    void D3D11NaniteRenderer::RefreshStreamingStats()
    {
        GeometryStreamingStats& s = m_streamStats;
        const StreamingState& st = m_stream;
        s.enabled = st.enabled;
        s.compressedVramPool = st.compressedVramPool;
        if (st.compressedVramPool) {
            s.compressedPinnedVramMB = static_cast<double>(m_decodedCache.tier1PinnedWords) * 4.0 / 1048576.0;
            s.compressedPoolVramMB = static_cast<double>(m_decodedCache.tier1PoolWords) * 4.0 / 1048576.0;
            s.decodedCacheVramMB = static_cast<double>(m_decodedCache.decodedCacheBytes) / 1048576.0;
            s.decodedCacheSlotsTotal = m_decodedCache.usableSlots;
            s.pinnedMB = s.compressedPinnedVramMB;
        }
        if (!st.enabled) {
            return;
        }
        const double slotBytes = static_cast<double>(st.slotVertices) * sizeof(SnanGpuVertex) + static_cast<double>(st.slotTriangles) * 4.0;
        s.totalGroups = static_cast<std::uint32_t>(st.groups.size());
        s.residentGroups = st.residentCount;
        s.pinnedRootGroups = st.pinnedCount;
        s.pendingRequests = static_cast<std::uint32_t>(st.pending.size());
        s.poolSlotsTotal = (st.compact || st.compressedVramPool) ? 0u : st.slotCount;
        s.poolSlotsUsed = st.compressedVramPool ? st.tier1Alloc.LiveAllocations()
                        : (st.compact ? st.vertexAlloc.LiveAllocations() : (st.slotCount - static_cast<std::uint32_t>(st.freeSlots.size())));
        s.slotVertices = st.compressedVramPool ? m_decodedCache.slotVertices : st.slotVertices;
        s.slotTriangles = st.compressedVramPool ? m_decodedCache.slotTriangles : st.slotTriangles;
        s.compactPool = st.compact || st.compressedVramPool;
        if (st.compressedVramPool) {
            s.compactVertexPagesUsed = st.tier1Alloc.ActivePages();
            s.compactVertexPagesTotal = st.tier1Alloc.TotalPages();
            s.compactTrianglePagesUsed = 0u;
            s.compactTrianglePagesTotal = 0u;
            s.compactExactBytes = static_cast<std::uint64_t>(st.tier1Alloc.UsedExactUnits()) * kTier1BlockWords * 4ull;
            s.compactSlottedBytes = static_cast<std::uint64_t>(st.tier1Alloc.UsedSlottedUnits()) * kTier1BlockWords * 4ull;
            s.poolUsedMB = static_cast<double>(s.compactSlottedBytes) / 1048576.0;
            s.poolBudgetMB = static_cast<double>(st.tier1PoolBytes) / 1048576.0;
        } else if (st.compact) {
            s.compactVertexPagesUsed = st.vertexAlloc.ActivePages();
            s.compactVertexPagesTotal = st.vertexAlloc.TotalPages();
            s.compactTrianglePagesUsed = st.triangleAlloc.ActivePages();
            s.compactTrianglePagesTotal = st.triangleAlloc.TotalPages();
            s.compactExactBytes = static_cast<std::uint64_t>(st.vertexAlloc.UsedExactUnits()) * sizeof(SnanGpuVertex) +
                                  static_cast<std::uint64_t>(st.triangleAlloc.UsedExactUnits()) * 4ull;
            s.compactSlottedBytes = static_cast<std::uint64_t>(st.vertexAlloc.UsedSlottedUnits()) * sizeof(SnanGpuVertex) +
                                    static_cast<std::uint64_t>(st.triangleAlloc.UsedSlottedUnits()) * 4ull;
            s.poolUsedMB = static_cast<double>(s.compactSlottedBytes) / 1048576.0;
            s.poolBudgetMB = static_cast<double>(st.compactPoolBytes) / 1048576.0;
        } else {
            s.compactVertexPagesUsed = s.compactVertexPagesTotal = 0u;
            s.compactTrianglePagesUsed = s.compactTrianglePagesTotal = 0u;
            s.compactExactBytes = s.compactSlottedBytes = 0ull;
            s.poolUsedMB = slotBytes * s.poolSlotsUsed / 1048576.0;
            s.poolBudgetMB = slotBytes * s.poolSlotsTotal / 1048576.0;
        }
        s.pinnedMB = static_cast<double>(st.pinnedBytes) / 1048576.0;
        s.feedbackFrame = st.lastFeedbackFrame;
        s.diskBacked = st.anyDisk;
        s.diskBackedAssets = 0;
        for (const auto& d : st.assetDisk) {
            s.diskBackedAssets += d.Valid() ? 1u : 0u;
        }
        s.diskReadsInFlight = st.diskInFlight;
        s.diskPayloadsReady = static_cast<std::uint32_t>(st.diskReady.size());
        s.diskReadyMB = static_cast<double>(st.diskReadyBytes) / 1048576.0;
        s.openFileHandles = m_diskLoader ? m_diskLoader->OpenHandles() : 0u;
        s.bitstreamCompression = st.bitstream;
        s.cpuBackingStoreMB = (static_cast<double>(st.vertices.capacity()) * sizeof(SnanGpuVertex) +
                               static_cast<double>(st.triangles.capacity()) * 4.0 +
                               static_cast<double>(st.bitstreamWords.capacity()) * 4.0) /
                              1048576.0;
    }

    bool D3D11NaniteRenderer::IsGroupResident(std::uint32_t groupIndex) const noexcept
    {
        if (!m_stream.enabled) {
            return true;
        }
        return groupIndex < m_stream.groups.size() && m_stream.groups[groupIndex].resident;
    }

    std::string D3D11NaniteRenderer::ValidateStreamingInvariants() const
    {
        const StreamingState& st = m_stream;
        if (!st.enabled) {
            return {};
        }
        const auto groupCount = static_cast<std::uint32_t>(st.groups.size());
        std::vector<std::uint32_t> residentChildren(groupCount, 0u);
        std::uint64_t usedSlots = 0, speculativeSlots = 0, speculativeGroups = 0, speculativeBytes = 0;
        std::uint32_t resident = 0;
        std::vector<std::uint8_t> slotSeen((st.compact || st.compressedVramPool) ? 0u : st.slotCount, 0u);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> vIntervals;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> tIntervals;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> tier1Intervals;
        for (std::uint32_t g = 0; g < groupCount; ++g) {
            const StreamGroup& gr = st.groups[g];
            const bool bit = ((st.residencyBits[g >> 5u] >> (g & 31u)) & 1u) != 0u;
            if (bit != gr.resident) {
                return "group " + std::to_string(g) + ": GPU residency bit disagrees with the CPU state";
            }
            if (gr.speculative) {
                if (gr.pinned || !gr.resident) return "invalid speculative residency";
                ++speculativeGroups;
                speculativeSlots += gr.clusterCount;
                speculativeBytes += gr.uploadBytes;
            }
            if (gr.pinned && !gr.resident) {
                return "pinned root group " + std::to_string(g) + " is not resident";
            }
            if (!gr.resident) {
                continue;
            }
            ++resident;
            for (std::uint32_t e = gr.parentOffset; e < gr.parentOffset + gr.parentCount; ++e) {
                const std::uint32_t p = st.edges[e];
                if (!st.groups[p].resident) {
                    return "monotonic residency violated: group " + std::to_string(g) + " is resident but its parent group " +
                           std::to_string(p) + " is not";
                }
                ++residentChildren[p];
            }
            if (!gr.pinned) {
                for (std::uint32_t c = gr.clusterOffset; c < gr.clusterOffset + gr.clusterCount; ++c) {
                    const StreamCluster& sc = st.clusters[c];
                    if (st.compressedVramPool) {
                        const CompactAllocHandle& h = st.tier1Handles[c];
                        if (!h.Valid()) {
                            return "compressed Tier-1 cluster " + std::to_string(c) + " holds invalid slab handle";
                        }
                        if (h.exactCount > 0u) {
                            if (static_cast<std::uint64_t>(h.offset) + h.exactCount > st.tier1Alloc.CapacityUnits()) {
                                return "compressed Tier-1 cluster " + std::to_string(c) + " block interval out of bounds";
                            }
                            tier1Intervals.emplace_back(h.offset, h.offset + h.exactCount);
                        }
                        ++usedSlots;
                    } else if (st.compact) {
                        const std::uint32_t vc = UnpackClusterVertexCount(sc.packedCounts);
                        const std::uint32_t tc = UnpackClusterTriangleCount(sc.packedCounts);
                        const CompactAllocHandle& vh = st.compactVHandles[c];
                        const CompactAllocHandle& th = st.compactTHandles[c];
                        if (!vh.Valid() || !th.Valid()) {
                            return "compact cluster " + std::to_string(c) + " holds invalid slab handle";
                        }
                        if (vc > 0u) {
                            if (static_cast<std::uint64_t>(vh.offset) + vc > st.poolVertices) {
                                return "compact cluster " + std::to_string(c) + " vertex interval out of bounds";
                            }
                            vIntervals.emplace_back(vh.offset, vh.offset + vc);
                        }
                        if (tc > 0u) {
                            if (static_cast<std::uint64_t>(th.offset) + tc > st.poolTriangles) {
                                return "compact cluster " + std::to_string(c) + " triangle interval out of bounds";
                            }
                            tIntervals.emplace_back(th.offset, th.offset + tc);
                        }
                        ++usedSlots;
                    } else {
                        const std::uint32_t slot = sc.slot;
                        if (slot >= st.slotCount || slotSeen[slot]) {
                            return "cluster " + std::to_string(c) + " has an invalid or shared pool slot";
                        }
                        slotSeen[slot] = 1u;
                        ++usedSlots;
                    }
                }
            }
        }
        for (std::uint32_t g = 0; g < groupCount; ++g) {
            if (residentChildren[g] != st.groups[g].residentChildren) {
                return "group " + std::to_string(g) + ": residentChildren bookkeeping mismatch";
            }
        }
        if (speculativeSlots != st.speculativeSlots ||
            ((st.compact || st.compressedVramPool) && speculativeBytes != st.speculativeBytes) ||
            speculativeGroups + m_streamStats.totalPrefetchHits + m_streamStats.prefetchDiscards != m_streamStats.totalPrefetched) {
            return "prefetch accounting mismatch";
        }
        if (resident != st.residentCount) {
            return "resident group count mismatch";
        }
        if (st.compressedVramPool) {
            if (const std::string be = st.tier1Alloc.Validate(); !be.empty()) return be;
            if (tier1Intervals.size() != st.tier1Alloc.LiveAllocations()) {
                return "compressed Tier-1 live allocation count mismatch";
            }
            std::sort(tier1Intervals.begin(), tier1Intervals.end());
            for (std::size_t i = 1; i < tier1Intervals.size(); ++i) {
                if (tier1Intervals[i - 1].second > tier1Intervals[i].first) {
                    return "compressed Tier-1 block interval overlap detected";
                }
            }
        } else if (st.compact) {
            if (const std::string ve = st.vertexAlloc.Validate(); !ve.empty()) return ve;
            if (const std::string te = st.triangleAlloc.Validate(); !te.empty()) return te;
            if (vIntervals.size() != st.vertexAlloc.LiveAllocations() || tIntervals.size() != st.triangleAlloc.LiveAllocations()) {
                return "compact pool live allocation count mismatch";
            }
            std::sort(vIntervals.begin(), vIntervals.end());
            for (std::size_t i = 1; i < vIntervals.size(); ++i) {
                if (vIntervals[i - 1].second > vIntervals[i].first) {
                    return "compact pool vertex interval overlap detected";
                }
            }
            std::sort(tIntervals.begin(), tIntervals.end());
            for (std::size_t i = 1; i < tIntervals.size(); ++i) {
                if (tIntervals[i - 1].second > tIntervals[i].first) {
                    return "compact pool triangle interval overlap detected";
                }
            }
        } else if (usedSlots + st.freeSlots.size() != st.slotCount) {
            return "pool slot accounting mismatch (used " + std::to_string(usedSlots) + " + free " + std::to_string(st.freeSlots.size()) +
                   " != " + std::to_string(st.slotCount) + ")";
        }
        for (std::size_t a = 0; a < st.assetGroupCount.size(); ++a) {
            const bool full = st.assetResidentGroups[a] == st.assetGroupCount[a];
            const bool bit = ((st.residencyBits[st.groupWords + (a >> 5u)] >> (a & 31u)) & 1u) != 0u;
            if (full != bit) {
                return "asset " + std::to_string(a) + ": fully-resident bit mismatch";
            }
        }
        return {};
    }

    // =========================================================================================
    // Distant grass (Stage 2e-B)
    //
    // CPU: the whole SgrsGrassCache stays in RAM; a sliding window holds only the placement boxes within
    // range of any position in the camera cell. Gather and upload only when the camera enters a new cell.
    // GPU: CSGrassCull appends survivors by shared mesh topology. The IA reuses all indexed vertices within a tuft.
    // For oversized windows the original single chunk draw remains available.
    // =========================================================================================
    namespace
    {
        // The linear sampler can never exceed the maximum alpha of a mip,
        // even if a footprint touches a neighboring tile. Scan all tiles of
        // the two smallest mips once, after the SLOD payload was validated.
        std::uint32_t LodAlphaDrops(const pipeline::GrassLod& lod, std::size_t slice)
        {
            using Lod = pipeline::GrassLod;
            static_assert(Lod::mipCount == 4 && Lod::maxSlices <= 255);
            constexpr auto bytes3 = 4u * (Lod::size >> 3) * (Lod::size >> 3);
            constexpr auto bytes2 = 4u * (Lod::size >> 2) * (Lod::size >> 2);
            const auto* end = lod.rgba.data() + (slice + 1) * Lod::sliceBytes;
            const auto* mip3 = end - bytes3;
            std::uint32_t peak3 = 0;
            for (auto p = mip3; p != end; p += 4)
                peak3 = std::max(peak3, std::uint32_t(p[3]));
            std::uint32_t peak2 = peak3;
            for (auto p = mip3 - bytes2; p != mip3; p += 4)
                peak2 = std::max(peak2, std::uint32_t(p[3]));
            // Declines from 255 to peak2 and then to peak3. Zero metadata
            // preserves the original no-rejection behavior.
            return ((255u - peak2) << 8) | ((peak2 - peak3) << 16);
        }

        bool UploadLodTexture(ID3D11Device* dev, const pipeline::GrassLod& lod, ID3D11ShaderResourceView** view)
        {
            using Lod = pipeline::GrassLod;
            std::array<D3D11_SUBRESOURCE_DATA, Lod::maxSlices * Lod::mipCount> initial{};
            UINT index = 0;
            const auto* bytes = lod.rgba.data();
            for (size_t slice = 0; slice < lod.entries.size(); ++slice) {
                for (UINT level = 0; level < Lod::mipCount; ++level) {
                    const UINT size = Lod::size >> level;
                    initial[index++] = { bytes, size * 4u, 0 };
                    bytes += size * size * 4u;
                }
            }
            D3D11_TEXTURE2D_DESC d{};
            d.Width = d.Height = Lod::size;
            d.MipLevels = Lod::mipCount;
            d.ArraySize = UINT(lod.entries.size());
            d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            d.SampleDesc.Count = 1;
            d.Usage = D3D11_USAGE_IMMUTABLE;
            d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            ComPtr<ID3D11Texture2D> texture;
            D3D11_SHADER_RESOURCE_VIEW_DESC srv{};
            srv.Format = d.Format;
            srv.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            srv.Texture2DArray.ArraySize = d.ArraySize;
            srv.Texture2DArray.MipLevels = d.MipLevels;
            return SUCCEEDED(dev->CreateTexture2D(&d, initial.data(), &texture)) &&
                   SUCCEEDED(dev->CreateShaderResourceView(texture.Get(), &srv, view));
        }

        struct GrassYawBounds
        {
            XMFLOAT3 lo, hi;
        };
        static_assert(sizeof(GrassYawBounds) == 24);

        // The yaw is an 8-bit value, so all XY rotations can be bounded once at upload.
        // The shader applies the exact packed scale and per-frame vertical fade afterwards.
        bool MakeGrassBounds(std::span<const GrassMeshGpu> meshes, std::span<const std::uint32_t> counts,
                             std::span<const SgrsGrassVertex> all, std::vector<GrassYawBounds>& table)
        {
            // Limit preprocessing even for caches with overlapping ranges or many unused vertices.
            std::uint64_t work = 0;
            for (const auto n : counts) {
                work += n;
                if (!n || work > (1u << 17)) return false;
            }
            table.reserve(meshes.size() * 256u);
            for (std::size_t i = 0; i < meshes.size(); ++i) {
                const auto vertices = all.subspan(meshes[i].vertexOffset, counts[i]);
                float zMin = 0.0f, zMax = 0.0f;
                for (const auto& v : vertices) {
                    if (!std::isfinite(v.pos[0]) || !std::isfinite(v.pos[1]) || !std::isfinite(v.pos[2])) return false;
                    zMin = std::min(zMin, v.pos[2]);
                    zMax = std::max(zMax, v.pos[2]);
                }
                for (UINT yaw = 0; yaw < 256; ++yaw) {
                    const float angle = float(yaw) * (6.28318530718f / 255.0f);
                    const float co = std::cos(angle), si = std::sin(angle);
                    GrassYawBounds b{ { FLT_MAX, FLT_MAX, zMin }, { -FLT_MAX, -FLT_MAX, zMax } };
                    for (const auto& v : vertices) {
                        const float x = co * v.pos[0] - si * v.pos[1];
                        const float y = si * v.pos[0] + co * v.pos[1];
                        b.lo.x = std::min(b.lo.x, x);
                        b.lo.y = std::min(b.lo.y, y);
                        b.hi.x = std::max(b.hi.x, x);
                        b.hi.y = std::max(b.hi.y, y);
                    }
                    table.push_back(b);
                }
            }
            return true;
        }
    }

    bool D3D11NaniteRenderer::UploadGrassCache(SgrsGrassCache grass, std::span<const std::uint32_t> meshDiffuseSlices,
        std::string* outError, const pipeline::GrassLod* lod)
    {
        ClearGrass();
        if (!m_device) {
            SetError(outError, "Renderer not initialized.");
            return false;
        }
        if (grass.meshes.empty() || grass.meshes.size() > kMaxSgrsMeshes || grass.vertices.empty() || grass.indices.empty()) {
            SetError(outError, "Grass cache has no (or too many) meshes.");
            return false;
        }
        std::vector<GrassMeshGpu> meshes;
        meshes.reserve(grass.meshes.size());
        for (std::size_t i = 0; i < grass.meshes.size(); ++i) {
            const SgrsMeshRecord& m = grass.meshes[i];
            if (static_cast<std::size_t>(m.vertexOffset) + m.vertexCount > grass.vertices.size() ||
                static_cast<std::size_t>(m.indexOffset) + m.indexCount > grass.indices.size()) {
                SetError(outError, "Grass mesh " + std::to_string(i) + " vertex/index range out of bounds.");
                return false;
            }
            for (std::uint32_t k = 0; k < m.indexCount; ++k) {
                if (grass.indices[m.indexOffset + k] >= m.vertexCount) {
                    SetError(outError, "Grass mesh " + std::to_string(i) + " index out of range.");
                    return false;
                }
            }
            GrassMeshGpu g{};
            g.vertexOffset = m.vertexOffset;
            g.indexOffset = m.indexOffset;
            g.triangleCount = std::min(m.indexCount / 3u, kGrassChunkTriangles * kGrassMaxChunksPerMesh);
            g.diffuseSlice = i < meshDiffuseSlices.size() ? std::min(meshDiffuseSlices[i], kMaxDiffuseSlice) : 0u;
            g.alphaThreshold = std::clamp(m.alphaThreshold, 0.0f, 1.0f);
            g.boundingRadius = std::isfinite(m.boundingRadius) && m.boundingRadius > 0.0f ? m.boundingRadius : 64.0f;
            g.materialFlags = m.flags;
            g.chunkCount = (g.triangleCount + kGrassChunkTriangles - 1u) / kGrassChunkTriangles;
            meshes.push_back(g);
        }
        for (const auto& c : grass.cells) {
            if (static_cast<std::uint64_t>(c.instanceOffset) + c.instanceCount > grass.instances.size()) {
                SetError(outError, "Grass cell instance range out of bounds.");
                return false;
            }
        }
        GrassState& gs = m_grass;
        // Each plant's thinned vertices follow its own, so both draws share one mesh record.
        std::vector<SgrsGrassVertex> packed;
        std::vector<std::uint32_t> packedCounts;
        std::vector<std::vector<UINT>> thin(meshes.size());
        const bool thinning = m_config.indexedGrass && std::accumulate(grass.meshes.begin(), grass.meshes.end(), std::uint64_t{},
            [](auto sum, const auto& m) { return sum + m.vertexCount; }) <= (1u << 20);
        for (std::size_t i = 0; i < meshes.size(); ++i) {
            const auto& m = grass.meshes[i];
            packedCounts.push_back(m.vertexCount);
            if (!thinning) continue;
            const auto source = std::span(grass.vertices).subspan(m.vertexOffset, m.vertexCount);
            meshes[i].vertexOffset = static_cast<UINT>(packed.size());
            packed.insert(packed.end(), source.begin(), source.end());
            if (auto t = MakeThinGrass(source, std::span(grass.indices).subspan(m.indexOffset, meshes[i].triangleCount * 3u))) {
                packed.insert(packed.end(), t->vertices.begin(), t->vertices.end());
                packedCounts.back() += static_cast<UINT>(t->vertices.size());
                for (auto& index : t->indices) index += m.vertexCount;
                thin[i] = std::move(t->indices);
            }
        }
        const auto& vertices = thinning ? packed : grass.vertices;
        if (m_config.indexedGrass && std::all_of(grass.meshes.begin(), grass.meshes.end(),
                [](const auto& m) { return m.vertexCount <= (1u << 22); })) {
            // Different NIFs frequently share a complete triangle stream. Group only byte-for-byte matches,
            // retaining each variant's own positions, UVs and material data. No vertex welding or LOD change.
            std::vector<UINT> indices, reps;
            for (UINT i = 0; i < meshes.size(); ++i) {
                auto& m = meshes[i];
                const auto count = m.triangleCount * 3u;
                const auto begin = grass.indices.begin() + m.indexOffset;
                const auto it = std::find_if(reps.begin(), reps.end(), [&](UINT j) {
                    return m.triangleCount == meshes[j].triangleCount && thin[i] == thin[j] &&
                        std::equal(begin, begin + count, grass.indices.begin() + meshes[j].indexOffset);
                });
                m.topology = static_cast<UINT>(it - reps.begin());
                if (it == reps.end()) {
                    reps.push_back(i);
                    gs.topologies.push_back({ static_cast<UINT>(indices.size()), count, 0u });
                    for (UINT k = 0; k < count; ++k) {
                        indices.push_back((m.topology << 23u) | begin[k]);
                    }
                }
            }
            std::vector<UINT> thinTopology(reps.size());
            for (UINT t = 0; t < reps.size(); ++t) {
                const auto& list = thin[reps[t]];
                if (list.empty() || gs.topologies.size() >= 500u) continue;
                thinTopology[t] = static_cast<UINT>(gs.topologies.size());
                gs.topologies.push_back({ static_cast<UINT>(indices.size()), static_cast<UINT>(list.size()), 0u, t });
                for (const auto index : list) indices.push_back((thinTopology[t] << 23u) | index);
            }
            // A single additional draw for all selected meshes. The source geometry remains
            // intact. Every placement is still culled once, even inside the transition band.
            if (lod && !lod->entries.empty() && meshDiffuseSlices.size() == meshes.size() && lod->valid(meshDiffuseSlices) &&
                UploadLodTexture(m_device.Get(), *lod, gs.lodTexture.GetAddressOf())) {
                const auto topology = UINT(gs.topologies.size());
                gs.topologies.push_back({ UINT(indices.size()), lod->layerCount * 6u, 0u });
                for (UINT layer = 0; layer < lod->layerCount; ++layer) {
                    for (UINT corner : { 0u, 1u, 2u, 0u, 2u, 3u })
                        indices.push_back((topology << 23) | (layer * 4u + corner));
                }
                // SampleLevel honors sampler LOD bias and clamps. A replacement
                // sampler could select a finer mip than the alpha bound assumes.
                D3D11_SAMPLER_DESC sampler{};
                if (m_samplerLinearWrap) m_samplerLinearWrap->GetDesc(&sampler);
                const bool boundAlpha = sampler.Filter == D3D11_FILTER_MIN_MAG_MIP_LINEAR &&
                    sampler.AddressU == D3D11_TEXTURE_ADDRESS_WRAP && sampler.AddressV == D3D11_TEXTURE_ADDRESS_WRAP &&
                    sampler.MipLODBias >= 0.0f && sampler.MaxLOD >= float(pipeline::GrassLod::mipCount - 1u);
                for (UINT i = 0; i < lod->entries.size(); ++i) {
                    const auto& e = lod->entries[i];
                    auto& m = meshes[e.mesh];
                    m.lodSlice = (i + 1u) | (boundAlpha ? LodAlphaDrops(*lod, i) : 0u);
                    m.lodRadius = e.radius;
                    m.lodZCenter = e.zCenter;
                    m.lodHalfHeight = e.halfHeight;
                }
            }
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = static_cast<UINT>(indices.size() * sizeof(UINT));
            desc.Usage = D3D11_USAGE_IMMUTABLE;
            desc.BindFlags = D3D11_BIND_INDEX_BUFFER;
            const D3D11_SUBRESOURCE_DATA initial{ indices.data(), 0, 0 };
            if (indices.empty() || FAILED(m_device->CreateBuffer(&desc, &initial, m_grassIndexBuffer.ReleaseAndGetAddressOf()))) {
                gs.topologies.clear();
                gs.lodTexture.Reset();
            } else {
                // Build this histogram once, so crossing into a new cell doesn't rescan a million grass records.
                gs.cellTopologyCounts.resize(gs.topologies.size() * grass.cells.size(), 0u);
                for (std::size_t ci = 0; ci < grass.cells.size(); ++ci) {
                    const auto& cell = grass.cells[ci];
                    for (std::size_t k = 0; k < cell.instanceCount; ++k) {
                        const auto mi = grass.instances[cell.instanceOffset + k].packed & 255u;
                        if (mi < meshes.size()) {
                            ++gs.cellTopologyCounts[ci * gs.topologies.size() + meshes[mi].topology];
                            if (meshes[mi].lodSlice)
                                ++gs.cellTopologyCounts[(ci + 1) * gs.topologies.size() - 1];
                        }
                    }
                }
            }
        }
        if (!gs.topologies.empty())
            for (auto& m : meshes)
                for (UINT t = 0; t < gs.topologies.size(); ++t)
                    if (gs.topologies[t].source == (m.topology & 0xffffu)) m.topology |= t << 16;
        std::string err;
        const UINT chunkCapacity = std::max(m_config.grassChunkCapacity, 1024u);
        // Both object cull phases are done before grass. Their uint2 candidates
        // can hold 256 card records per tile without a second allocation.
        // The argument tail holds one count per tile plus the end offset.
        gs.cardTileCapacity = gs.lodTexture ? std::min(16384u, m_config.candidateCapacity / 128u) : 0u;
        gs.argsBytes = std::max(16u, static_cast<UINT>(gs.topologies.size()) * 20u) +
            (gs.cardTileCapacity ? 4u * (gs.cardTileCapacity + 1u) : 0u);
        bool ok = CreateStructuredBuffer(m_grassVertices, sizeof(SgrsGrassVertex), static_cast<std::uint32_t>(vertices.size()), vertices.data(), false, &err) &&
                  CreateStructuredBuffer(m_grassIndices, 4u, static_cast<std::uint32_t>(grass.indices.size()), grass.indices.data(), false, &err) &&
                  CreateStructuredBuffer(m_grassMeshes, sizeof(GrassMeshGpu), static_cast<std::uint32_t>(meshes.size()), meshes.data(), false, &err) &&
                  CreateStructuredBuffer(m_grassVisible, 4u, chunkCapacity, nullptr, true, &err) &&
                  CreateRawBuffer(m_grassArgs, gs.argsBytes, true, false, true, &err) &&
                  CreateRawBuffer(m_grassStats, kGrassStatCount * 4u, true, false, false, &err);
        if (ok) {
            D3D11_BUFFER_DESC sd{};
            sd.ByteWidth = kGrassStatCount * 4u;
            sd.Usage = D3D11_USAGE_STAGING;
            sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            ok = SUCCEEDED(m_device->CreateBuffer(&sd, nullptr, m_grassStatsStaging.ReleaseAndGetAddressOf()));
            if (!ok) {
                err = "Failed to create grass stats staging buffer.";
            }
        }
        if (ok && !m_cellMask.buffer) {
            // Grass without a committed Nanite scene still honours the live ActiveCellMask.
            if (m_cellBits.size() < kCellMaskWords) {
                m_cellBits.assign(kCellMaskWords, 0xFFFFFFFFu);
                m_cellWords = kCellMaskWords;
            }
            ok = CreateStructuredBuffer(m_cellMask, 4u, static_cast<std::uint32_t>(m_cellBits.size()), m_cellBits.data(), false, &err);
            m_cellMaskDirty = false;
        }
        if (!ok) {
            // The optional texture may have left too little VRAM for a mandatory
            // buffer. Release it and retry the original path at most once.
            if (gs.lodTexture) return UploadGrassCache(std::move(grass), meshDiffuseSlices, outError);
            ClearGrass();
            SetError(outError, "Grass upload failed: " + err);
            return false;
        }

        // Optional optimization. Keep the original sphere test if the cache is unsuitable or the allocation fails.
        std::vector<GrassYawBounds> bounds;
        if (MakeGrassBounds(meshes, packedCounts, vertices, bounds) &&
            !CreateStructuredBuffer(m_grassYawBounds, sizeof(GrassYawBounds), static_cast<UINT>(bounds.size()), bounds.data(), false, nullptr)) {
            m_grassYawBounds = {};
        }
        gs.visibleCapacity = chunkCapacity;
        gs.cellGrid.resize(grass.cells.size());
        gs.cellRootBounds.resize(grass.cells.size());
        gs.cellCullSpheres.resize(grass.cells.size());
        // Upper bound on the radius used by CSGrassCull. Account for the
        // widest card stack and the full range of encoded instance scales.
        // Pad for float projection and frustum plane normalization error.
        float tuftRadius = 0.0f;
        for (const auto& m : meshes)
            tuftRadius = std::max({tuftRadius, m.boundingRadius * (m.topology >> 16 ? kThinGrassSpread : 1.f),
                std::hypot(1.08f * m.lodRadius, std::abs(m.lodZCenter) + m.lodHalfHeight)});
        tuftRadius = tuftRadius * 2.25f + 8.0f;
        for (std::uint32_t i = 0; i < grass.cells.size(); ++i) {
            const SgrsCellRecord& c = grass.cells[i];
            gs.cellGrid[i] = CellGridIndex(c.cellX, c.cellY);
            // Some NGIO placements fall outside their owning cell. Keep the
            // source cell for handoff, but measure where the roots actually are.
            auto& box = gs.cellRootBounds[i];
            box = { FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX };
            float lowZ = FLT_MAX, highZ = -FLT_MAX;
            for (std::size_t k = 0; k < c.instanceCount; ++k) {
                const auto& p = grass.instances[c.instanceOffset + k].pos;
                box.x = std::min(box.x, p[0]);
                box.y = std::min(box.y, p[1]);
                box.z = std::max(box.z, p[0]);
                box.w = std::max(box.w, p[1]);
                lowZ = std::min(lowZ, p[2]);
                highZ = std::max(highZ, p[2]);
            }
            // XY is implicit in the owner index. Measure from that center to
            // the actual placement box, even for roots outside their cell.
            // Pack Z in four-unit steps, rounding the radius outward *after*
            // quantizing the center. Unencodable cells keep per-root tests.
            if (c.instanceCount && gs.cellGrid[i] != kInvalidCell && lowZ >= -65536.0f && highZ <= 65532.0f) {
                const float cx = c.cellX * 4096.f + 2048.f, cy = c.cellY * 4096.f + 2048.f;
                const float dx = std::max(cx - box.x, box.z - cx);
                const float dy = std::max(cy - box.y, box.w - cy);
                const float mid = std::round((lowZ + highZ) * 0.125f) * 4.0f;
                const float dz = std::max(mid - lowZ, highZ - mid);
                const float rad = std::ceil(std::sqrt(dx * dx + dy * dy + dz * dz) + tuftRadius);
                if (rad > 0.f && rad <= 65535.f)
                    gs.cellCullSpheres[i] = UINT(rad) | (UINT(mid * 0.25f + 16384.0f) << 16);
            }
        }
        GrassSummary& sum = m_grassSummary;
        sum = GrassSummary{};
        sum.loaded = true;
        sum.enabled = gs.enabled;
        sum.maxDistance = gs.maxDistance;
        sum.meshCount = static_cast<std::uint32_t>(grass.meshes.size());
        sum.lodMeshes = gs.lodTexture ? UINT(lod->entries.size()) : 0u;
        sum.vertexCount = static_cast<std::uint32_t>(vertices.size());
        sum.indexCount = static_cast<std::uint32_t>(grass.indices.size());
        sum.cellCount = static_cast<std::uint32_t>(grass.cells.size());
        sum.instanceCount = grass.instances.size();
        sum.cpuMB = (static_cast<double>(grass.instances.capacity()) * sizeof(SgrsGrassInstance) +
                     static_cast<double>(grass.vertices.capacity()) * sizeof(SgrsGrassVertex) + static_cast<double>(grass.indices.capacity()) * 4.0 +
                     static_cast<double>(grass.cells.capacity()) * sizeof(SgrsCellRecord) +
                     static_cast<double>(gs.cellRootBounds.size()) * sizeof(XMFLOAT4) + static_cast<double>(gs.cellGrid.size() + gs.cellTopologyCounts.size() + gs.cellCullSpheres.size()) * 4.0) / 1048576.0;
        sum.gpuBytes = static_cast<std::uint64_t>(vertices.size()) * sizeof(SgrsGrassVertex) + grass.indices.size() * 4u +
                       meshes.size() * sizeof(GrassMeshGpu) + (m_grassYawBounds.srv ? bounds.size() * sizeof(GrassYawBounds) : 0u) +
                       static_cast<std::uint64_t>(chunkCapacity) * 4u + gs.argsBytes + kGrassStatCount * 4u;
        sum.gpuBytes += sum.lodMeshes * pipeline::GrassLod::sliceBytes;
        for (const auto& topo : gs.topologies) {
            sum.gpuBytes += topo.indexCount * 4u;
        }
        gs.cpu = std::move(grass);
        gs.loaded = true;
        gs.windowValid = false;
        return true;
    }

    void D3D11NaniteRenderer::ClearGrass()
    {
        const bool enabled = m_grass.enabled;
        const float distance = m_grass.maxDistance;
        m_grass = GrassState{};
        m_grass.enabled = enabled;
        m_grass.maxDistance = distance;
        for (GpuBuffer* b : { &m_grassVertices, &m_grassIndices, &m_grassMeshes, &m_grassYawBounds, &m_grassInstances, &m_grassDescriptors, &m_grassVisible,
                              &m_grassArgs, &m_grassStats, &m_grassCellMask }) {
            *b = GpuBuffer{};
        }
        m_grassStatsStaging.Reset();
        m_grassIndexBuffer.Reset();
        m_grassSummary = GrassSummary{};
        m_grassSummary.enabled = enabled;
        m_grassSummary.maxDistance = distance;
    }

    void D3D11NaniteRenderer::SetDistantGrass(bool enabled, float maxDistance, float nativeLimit, float fullDistance)
    {
        m_grass.enabled = enabled;
        const float d = std::isfinite(maxDistance) ? std::clamp(maxDistance, 1024.0f, 200000.0f) : 24000.0f;
        m_grass.nativeLimit = std::isfinite(nativeLimit) && nativeLimit >= 1024.0f && nativeLimit < d ? nativeLimit : 0.0f;
        m_grass.fullDistance = std::isfinite(fullDistance) && fullDistance >= 1024.0f ? fullDistance : 0.0f;
        if (d != m_grass.maxDistance) {
            m_grass.maxDistance = d;
            m_grass.windowValid = false;
        }
        m_grassSummary.enabled = enabled;
        m_grassSummary.maxDistance = m_grass.maxDistance;
    }

    void D3D11NaniteRenderer::SetGrassBrightness(float scale) noexcept
    {
        if (!(scale >= 0.25f && scale <= 2.f)) scale = 1.f;
        // Reused sections contain lit pixels. Refresh them together on the first frame of each change.
        if (scale != m_grassBrightness) m_reuseStale = true;
        m_grassBrightness = scale;
    }

    void D3D11NaniteRenderer::SetFoliageColorAdjust(float grassBrightness, float grassSaturation,
                                                     float treeBrightness, float treeSaturation) noexcept
    {
        if (!(grassBrightness >= 0.25f && grassBrightness <= 2.f)) grassBrightness = 1.f;
        if (!(grassSaturation >= 0.f && grassSaturation <= 2.f)) grassSaturation = 1.f;
        if (!(treeBrightness >= 0.25f && treeBrightness <= 2.f)) treeBrightness = 1.f;
        if (!(treeSaturation >= 0.f && treeSaturation <= 2.f)) treeSaturation = 1.f;
        if (grassBrightness != m_grassBrightness || grassSaturation != m_grassSaturation)
            m_reuseStale = true;
        m_grassBrightness = grassBrightness;
        m_grassSaturation = grassSaturation;
        m_treeBrightness = treeBrightness;
        m_treeSaturation = treeSaturation;
    }

    void D3D11NaniteRenderer::SetObjectColorAdjust(float objectBrightness, float objectSaturation) noexcept
    {
        if (!(objectBrightness >= 0.25f && objectBrightness <= 2.f)) objectBrightness = 1.f;
        if (!(objectSaturation >= 0.f && objectSaturation <= 2.f)) objectSaturation = 1.f;
        m_objectBrightness = objectBrightness;
        m_objectSaturation = objectSaturation;
    }

    bool D3D11NaniteRenderer::GrassActive(const RenderSettings& settings) const noexcept
    {
        return m_grass.loaded && m_grass.enabled && settings.enableGrass && settings.debugMode != DebugMode::Overdraw &&
               m_csGrassCull && m_grassVisible.buffer;
    }

    namespace
    {
        // Both the indexed and chunk records in NaniteGrass.hlsl use 24 bits for the physical index.
        constexpr UINT kGrassAddressLimit = 1u << 24;
        constexpr UINT kGrassBlock = 64; // exactly one culling workgroup
        constexpr UINT kGrassBatch = 1u << 17; // at most 2 MiB of transient gather memory

        struct GrassSpan
        {
            UINT first;
            UINT end;
        };

        // The order of the selected cells may change independently of their physical slots.
        // firstByCell is indexed by source record, not by cell coordinates or the active-cell bit.
        // An empty map denotes a dense, non-reusable window. Publish only after all writes succeed.
        template<class Upload>
        bool StageGrassWindow(const SgrsGrassCache& cache, std::span<const UINT> grid, std::span<const UINT> spheres,
            std::span<const std::size_t> selected, UINT groups, UINT capacity, UINT reusableGroups,
            std::vector<UINT>& firstByCell, std::vector<UINT>& descriptors, Upload upload)
        {
            if (capacity > kGrassAddressLimit || groups >= kGrassAddressLimit ||
                grid.size() != cache.cells.size() || spheres.size() != grid.size())
                return false;
            const bool blocked = groups <= capacity / kGrassBlock;
            const bool reuse = blocked && reusableGroups && firstByCell.size() == cache.cells.size();
            if (reuse && reusableGroups > descriptors.size() / 4u)
                return false;

            // Identify all retained slots before recycling any of the departed cells.
            std::vector<std::uint8_t> used(blocked ? capacity / kGrassBlock : 0u);
            std::vector<UINT> next(blocked ? cache.cells.size() : 0u, UINT_MAX);
            std::vector<UINT> rows;
            rows.reserve((static_cast<std::size_t>(groups) + kMaxSgrsMeshes + 1u) * 4u);
            rows.resize(static_cast<std::size_t>(groups) * 4u);
            UINT group = 0, dirty = 0;
            for (const auto i : selected) {
                if (i >= cache.cells.size()) return false;
                const auto& c = cache.cells[i];
                if (!c.instanceCount || c.instanceCount >= kGrassAddressLimit ||
                    c.instanceOffset > cache.instances.size() ||
                    c.instanceCount > cache.instances.size() - c.instanceOffset) return false;
                const UINT n = 1u + (c.instanceCount - 1u) / kGrassBlock;
                if (n > groups - group) return false;
                if (blocked) {
                    if (next[i] != UINT_MAX) return false;
                    next[i] = group;
                }
                const UINT previous = reuse ? firstByCell[i] : UINT_MAX;
                if (previous == UINT_MAX) {
                    dirty += n;
                } else {
                    if (previous > reusableGroups || n > reusableGroups - previous) return false;
                    for (UINT j = 0; j < n; ++j) {
                        const auto* row = descriptors.data() + (previous + j) * 4u;
                        const UINT slot = row[0] / kGrassBlock;
                        if (row[0] % kGrassBlock || slot >= used.size() || used[slot] ||
                            row[1] != std::min(kGrassBlock, c.instanceCount - j * kGrassBlock) ||
                            row[2] != grid[i]) return false;
                        used[slot] = 1;
                    }
                    std::copy_n(descriptors.data() + previous * 4u, n * 4u, rows.data() + group * 4u);
                }
                group += n;
            }
            if (group != groups) return false;

            // Largest holes first minimizes boxed uploads. Tiny cells or a window too close to
            // the address limit for tail padding use exactly the old dense addressing.
            if (dirty) {
                std::vector<GrassSpan> free;
                if (!blocked) {
                    free.push_back({0u, capacity});
                } else {
                    for (UINT i = 0; i < used.size();) {
                        if (used[i]) { ++i; continue; }
                        const UINT start = i;
                        while (i < used.size() && !used[i]) ++i;
                        free.push_back({start * kGrassBlock, i * kGrassBlock});
                    }
                    std::sort(free.begin(), free.end(), [](GrassSpan a, GrassSpan b) {
                        const UINT sa = a.end - a.first, sb = b.end - b.first;
                        return sa != sb ? sa > sb : a.first < b.first;
                    });
                }
                const UINT batch = std::min(kGrassBatch, dirty * kGrassBlock);
                auto scratch = std::make_unique_for_overwrite<SgrsGrassInstance[]>(batch);
                std::size_t span = 0;
                UINT cursor = 0, end = 0, pending = 0;
                auto flush = [&]() {
                    if (pending && !upload(cursor - pending, pending, scratch.get())) return false;
                    pending = 0;
                    return true;
                };
                group = 0;
                for (const auto i : selected) {
                    if (reuse && firstByCell[i] != UINT_MAX) continue;
                    const auto& c = cache.cells[i];
                    if (blocked) group = next[i];
                    for (UINT k = 0; k < c.instanceCount; k += kGrassBlock) {
                        const UINT count = std::min(kGrassBlock, c.instanceCount - k);
                        const UINT step = blocked ? kGrassBlock : count;
                        if (cursor == end) {
                            if (!flush() || span == free.size()) return false;
                            cursor = free[span].first;
                            end = free[span++].end;
                        }
                        if (step > end - cursor) return false;
                        if (pending + step > batch && !flush()) return false;
                        auto* row = rows.data() + 4u * group++;
                        row[0] = cursor;
                        row[1] = count;
                        row[2] = grid[i];
                        row[3] = spheres[i];
                        // Never read padding from the next source cell, especially at end of file.
                        std::memcpy(scratch.get() + pending, cache.instances.data() + c.instanceOffset + k,
                            count * sizeof(SgrsGrassInstance));
                        if (step > count)
                            std::memset(scratch.get() + pending + count, 0, (step - count) * sizeof(SgrsGrassInstance));
                        pending += step;
                        cursor += step;
                    }
                }
                if (!flush()) return false;
            }
            descriptors.swap(rows);
            firstByCell.swap(next);
            return true;
        }
    }

    void D3D11NaniteRenderer::UpdateGrassWindow(const XMFLOAT3& cam)
    {
        GrassState& gs = m_grass;
        constexpr float kCell = 4096.0f;
        const auto cx = static_cast<std::int32_t>(std::floor(cam.x / kCell));
        const auto cy = static_cast<std::int32_t>(std::floor(cam.y / kCell));
        if (gs.windowValid && cx == gs.windowCellX && cy == gs.windowCellY && gs.windowDistance == gs.maxDistance) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        // The window is reused until the camera changes cells. Use the
        // distance between the entire camera cell and each placement box.
        const float x0 = static_cast<float>(cx) * kCell;
        const float y0 = static_cast<float>(cy) * kCell;
        const float reach = gs.maxDistance + 1.0f; // conservative rounding margin
        // Clear draw validity first. An incomplete update (including a failed SRV allocation)
        // must never let the next camera frame address partially replaced slots.
        UINT reusable = gs.windowValid ? gs.workgroupCount : 0u;
        gs.windowValid = false;
        gs.windowInstanceCount = 0;
        gs.workgroupCount = 0;
        UINT cells = 0, instances = 0, groups = 0, written = 0, calls = 0, descriptorBytes = 0;
        auto update = [&]() -> bool {
            std::vector<std::size_t> selected;
            for (auto& topology : gs.topologies) topology.windowCount = 0;
            for (std::size_t i = 0; i < gs.cpu.cells.size(); ++i) {
                const auto& c = gs.cpu.cells[i];
                // Preserve the dense renderer's admission order and 24-bit logical window bound.
                if (!c.instanceCount || c.instanceCount >= kGrassAddressLimit - instances) continue;
                const auto& box = gs.cellRootBounds[i];
                const float dx = std::max(0.f, std::max(x0 - box.z, box.x - (x0 + kCell)));
                const float dy = std::max(0.f, std::max(y0 - box.w, box.y - (y0 + kCell)));
                if (dx * dx + dy * dy > reach * reach) continue;
                selected.push_back(i);
                instances += c.instanceCount;
                groups += 1u + (c.instanceCount - 1u) / kGrassBlock;
                for (std::size_t j = 0; j < gs.topologies.size(); ++j)
                    gs.topologies[j].windowCount += gs.cellTopologyCounts[i * gs.topologies.size() + j];
            }
            for (auto& topology : gs.topologies)
                if (topology.source != UINT32_MAX) topology.windowCount = gs.topologies[topology.source].windowCount;
            cells = static_cast<UINT>(selected.size());
            // A full-density bake can hold more plants in range than the default list. The chunk
            // fallback costs far more than the few megabytes of a list that fits every plant.
            const UINT cards = gs.lodTexture ? gs.topologies.back().windowCount : 0u;
            if (!gs.topologies.empty() && instances + cards > gs.visibleCapacity) {
                GpuBuffer larger;
                const UINT want = instances + cards + (instances + cards) / 8u;
                if (CreateStructuredBuffer(larger, 4u, want, nullptr, true, nullptr)) {
                    m_grassVisible = std::move(larger);
                    gs.visibleCapacity = want;
                }
            }
            const UINT chunks = gs.visibleCapacity;
            // Physical padding is never visible to the topology or chunk-capacity checks.
            gs.indexedWindow = !gs.topologies.empty() && instances <= chunks;
            gs.lodWindow = gs.indexedWindow && gs.lodTexture && gs.topologies.back().windowCount != 0 &&
                gs.topologies.back().windowCount <= chunks - instances;
            if (!instances) {
                gs.cellFirstGroup.clear();
                gs.descriptors.clear();
                return true;
            }

            // Present near cells to the indexed draws first to reduce pixel
            // overdraw. Sort only on window rebuild, after all budget checks.
            // Chunk fallback and diagnostic runs retain their original order.
            if (gs.indexedWindow && !m_config.collectGrassStats) {
                auto distanceSq = [&](std::size_t i) {
                    const auto& b = gs.cellRootBounds[i];
                    const float dx = (b.x + b.z) - (2.f * x0 + kCell);
                    const float dy = (b.y + b.w) - (2.f * y0 + kCell);
                    const float d = dx * dx + dy * dy;
                    return std::isfinite(d) ? d : FLT_MAX;
                };
                std::sort(selected.begin(), selected.end(), [&](std::size_t a, std::size_t b) {
                    const float da = distanceSq(a), db = distanceSq(b);
                    return da == db ? a < b : da < db;
                });
            }

            // Keep the old growth budget. If headroom does not fit, retry the exact dense size.
            auto ensure = [&](GpuBuffer& b, UINT& capacity, UINT stride, UINT needed, UINT preferred, UINT compact) {
                if (b.buffer && b.srv && capacity >= needed) return true;
                reusable = 0;
                capacity = 0;
                if (CreateStructuredBuffer(b, stride, preferred, nullptr, false, nullptr)) {
                    capacity = preferred;
                    return true;
                }
                if (preferred != compact && CreateStructuredBuffer(b, stride, compact, nullptr, false, nullptr)) {
                    capacity = compact;
                    return true;
                }
                b = GpuBuffer{};
                return false;
            };
            const UINT budget = std::min(kGrassAddressLimit, std::max(instances + instances / 4u, 4096u));
            const UINT needed = groups <= budget / kGrassBlock ? groups * kGrassBlock : instances;
            const UINT rows = groups + (gs.indexedWindow ? static_cast<UINT>(gs.topologies.size()) : 0u);
            constexpr UINT stride = sizeof(SgrsGrassInstance);
            if (!ensure(m_grassInstances, gs.windowCapacity, stride, needed, budget, instances) ||
                !ensure(m_grassDescriptors, gs.descriptorCapacity, 16u, rows, std::max(rows * 2u, 256u), rows))
                return false;

            // DEFAULT buffers and ordered boxed updates are safe with earlier draws still in flight.
            // NO_OVERWRITE would need proof that no outstanding draw reads the reclaimed slots.
            auto upload = [&](UINT first, UINT count, const SgrsGrassInstance* data) {
                if (!count || first >= gs.windowCapacity || count > gs.windowCapacity - first) return false;
                const D3D11_BOX box{ first * stride, 0u, 0u, (first + count) * stride, 1u, 1u };
                m_context->UpdateSubresource(m_grassInstances.buffer.Get(), 0, &box, data, 0, 0);
                written += count;
                ++calls;
                return true;
            };
            if (!StageGrassWindow(gs.cpu, gs.cellGrid, gs.cellCullSpheres, selected, groups, gs.windowCapacity, reusable,
                                  gs.cellFirstGroup, gs.descriptors, upload)) return false;
            if (gs.indexedWindow) {
                // Every plant is in one of its two draws. The source draw fills their shared range
                // upward from the start, the thinned one downward from the end.
                UINT firstInstance = 0;
                std::vector<UINT> ends;
                for (const auto& topology : gs.topologies) {
                    const bool thinned = topology.source != UINT32_MAX;
                    gs.descriptors.insert(gs.descriptors.end(),
                        { thinned ? ends[topology.source] - 1u : firstInstance, thinned ? UINT32_MAX : 1u,
                          topology.indexCount, topology.firstIndex });
                    if (!thinned) firstInstance += topology.windowCount;
                    ends.push_back(firstInstance);
                }
            }
            if (gs.descriptors.size() != rows * 4ull) return false;
            descriptorBytes = rows * 16u;
            const D3D11_BOX box{ 0u, 0u, 0u, descriptorBytes, 1u, 1u };
            m_context->UpdateSubresource(m_grassDescriptors.buffer.Get(), 0, &box, gs.descriptors.data(), 0, 0);
            // UpdateSubresource has no HRESULT. Never retain a placement map after device removal.
            return SUCCEEDED(m_device->GetDeviceRemovedReason());
        };
        try {
            gs.windowValid = update();
        } catch (const std::bad_alloc&) {
            gs.windowValid = false;
        }
        if (gs.windowValid) {
            gs.windowInstanceCount = instances;
            gs.workgroupCount = groups;
        } else {
            gs.cellFirstGroup.clear();
            gs.descriptors.clear();
            gs.indexedWindow = gs.lodWindow = false;
        }
        gs.windowCellX = cx;
        gs.windowCellY = cy;
        gs.windowDistance = gs.maxDistance;
        GrassSummary& sum = m_grassSummary;
        sum.windowCells = gs.workgroupCount ? cells : 0u;
        sum.windowInstances = gs.windowInstanceCount;
        sum.windowCapacity = gs.windowCapacity;
        ++sum.windowUpdates;
        sum.windowMB = static_cast<double>(written) * sizeof(SgrsGrassInstance) / 1048576.0;
        sum.windowUploadCalls = calls;
        sum.windowDescriptorBytes = descriptorBytes;
        sum.lastWindowUpdateMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        sum.gpuBytes = static_cast<std::uint64_t>(m_grassSummary.vertexCount) * sizeof(SgrsGrassVertex) + m_grassSummary.indexCount * 4ull +
                       m_grassSummary.meshCount * (sizeof(GrassMeshGpu) + (m_grassYawBounds.srv ? 256u * sizeof(GrassYawBounds) : 0u)) +
                       static_cast<std::uint64_t>(gs.visibleCapacity) * 4u +
                       static_cast<std::uint64_t>(gs.windowCapacity) * sizeof(SgrsGrassInstance) + gs.descriptorCapacity * 16ull +
                       gs.argsBytes + kGrassStatCount * 4u;
        sum.gpuBytes += sum.lodMeshes * pipeline::GrassLod::sliceBytes;
        for (const auto& topology : gs.topologies) {
            sum.gpuBytes += topology.indexCount * 4u;
        }
    }

    ID3D11ShaderResourceView* D3D11NaniteRenderer::GrassCellMask(std::span<const std::uint32_t> words)
    {
        // The object buffer can also contain enable-parent words. Grass only uses the grid.
        words = words.first(std::min<std::size_t>(words.size(), kCellMaskWords));
        if (words.empty() || std::equal(words.begin(), words.end(), m_cellBits.begin()))
            return m_cellMask.srv.Get();

        const auto tail = std::span(m_cellBits).first(kCellMaskWords).subspan(words.size());
        const auto split = m_grassCellBits.begin() + words.size();
        if (!m_grassCellMask.srv || !std::equal(words.begin(), words.end(), m_grassCellBits.begin()) ||
            !std::equal(tail.begin(), tail.end(), split)) {
            std::copy(words.begin(), words.end(), m_grassCellBits.begin());
            std::copy(tail.begin(), tail.end(), split);
            if (!m_grassCellMask.srv) {
                if (!CreateStructuredBuffer(m_grassCellMask, 4u, kCellMaskWords, m_grassCellBits.data(), false, nullptr))
                    return nullptr; // Omit distant grass instead of duplicating native grass.
            } else {
                m_context->UpdateSubresource(m_grassCellMask.buffer.Get(), 0, nullptr, m_grassCellBits.data(), 0, 0);
            }
        }
        return m_grassCellMask.srv.Get();
    }

    void D3D11NaniteRenderer::DrawGrassPass(const PassTargets& t, bool hizValid)
    {
        GrassState& gs = m_grass;
        const UINT zeros[4] = { 0, 0, 0, 0 };
        // The chunk fallback allocates its draw range from GRASS_STAT_CHUNKS
        // even when detailed statistics are compiled out.
        const bool collectStats = m_config.collectGrassStats || !gs.indexedWindow;
        gs.statsPending = false;
        if (collectStats)
            m_context->ClearUnorderedAccessViewUint(m_grassStats.uav.Get(), zeros);
        if (!gs.windowValid || !gs.windowInstanceCount || !gs.workgroupCount ||
            !m_grassInstances.srv || !m_grassDescriptors.srv || !m_cellMask.srv) {
            if (collectStats) {
                m_context->CopyResource(m_grassStatsStaging.Get(), m_grassStats.buffer.Get());
                gs.statsPending = true;
            }
            return;
        }
        auto* cellMask = t.composite ? GrassCellMask(t.composite->grassCellVisibleBitmask) : m_cellMask.srv.Get();
        if (!cellMask) return;
        GrassConstants gc{};
        gc.mipBiasIndex = m_native.mipBiasIndex;
        gc.brightnessScale = m_grassBrightness;
        gc.saturationScale = m_grassSaturation;
        gc.maxDistance = gs.maxDistance;
        gc.fadeStart = gs.maxDistance * 0.7f;
        // An explicit split must exclude every loaded cell, even beyond a calibrated fill distance.
        gc.nativeLimit = cellMask == m_cellMask.srv.Get() ? gs.nativeLimit : 0.f;
        gc.fullDistance = gs.fullDistance;
        gc.thinPixels = m_grassThinPixels;
        if (t.composite)
            for (const auto& c : t.composite->grassLeaving.first(std::min(t.composite->grassLeaving.size(), kMaxGrassLeaving)))
                gc.leaving[gc.leavingCount++] = c.cell << 16 | static_cast<std::uint32_t>(std::clamp(c.keep, 0.f, 1.f) * 65535.f);
        gc.workgroupCount = gs.workgroupCount;
        gc.chunkCapacity = std::max(m_config.grassChunkCapacity, 1024u);
        // Only the private single-sample target with an exact pixel mapping can use center-sample bounds.
        const bool centers = t.depthSrv == m_depthSrv.Get() && t.viewport.TopLeftX == std::floor(t.viewport.TopLeftX) &&
            t.viewport.TopLeftY == std::floor(t.viewport.TopLeftY) &&
            t.viewport.Width == float(m_viewW) && t.viewport.Height == float(m_viewH);
        gc.hizValid = hizValid ? (1u | (m_grassYawBounds.srv ? 2u : 0u) | (centers ? 4u : 0u)) : 0u;
        // t13 belongs to the grass pass here. A missing field or optional allocation
        // failure leaves grass in its slope-independent lighting path.
        auto* heights = m_terrain && m_terrainBinding.current ? m_terrain->GrassHeights(m_device.Get()) : nullptr;
        if (heights) gc.hizValid |= 16u;
        gc.meshCount = m_grassSummary.meshCount;
        const float sx = 2.0f / t.viewport.Width, sy = -2.0f / t.viewport.Height;
        gc.pixelToNdc = { sx, sy, -1.0f - sx * t.viewport.TopLeftX, 1.0f - sy * t.viewport.TopLeftY };
        const bool useLod = gs.lodWindow && m_useGrassLod;
        const UINT cardTiles = (gs.workgroupCount + 3u) / 4u;
        const bool stableCards = useLod && cardTiles <= gs.cardTileCapacity;
        if (stableCards) gc.hizValid |= 32u;
        if (gs.indexedWindow) {
            gc.topologyCount = static_cast<UINT>(gs.topologies.size());
            if (useLod) gc.hizValid |= 8u;
            else if (gs.lodTexture) --gc.topologyCount;
            m_context->ClearUnorderedAccessViewUint(m_grassArgs.uav.Get(), zeros);
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(m_context->Map(m_grassCb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
            return; // Don't run a new descriptor layout with stale workgroup/topology counts.
        std::memcpy(mapped.pData, &gc, sizeof(gc));
        m_context->Unmap(m_grassCb.Get(), 0);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);   // depth SRV (Hi-Z source) & targets unbound for compute

        // 1. Cull + chunk compaction.
        ID3D11Buffer* cbs[4] = { m_frameCb.Get(), nullptr, nullptr, m_grassCb.Get() };
        m_context->CSSetConstantBuffers(0, 4, cbs);
        ID3D11ShaderResourceView* srvs[9] = { m_grassInstances.srv.Get(), m_grassMeshes.srv.Get(), m_grassDescriptors.srv.Get(), m_grassYawBounds.srv.Get(), nullptr, nullptr,
                                              nullptr, cellMask, Hiz().srvAll.Get() };
        m_context->CSSetShaderResources(0, 9, srvs);
        ID3D11UnorderedAccessView* uavs[4] = { m_grassVisible.uav.Get(), m_grassStats.uav.Get(),
            m_grassArgs.uav.Get(), stableCards ? m_candidates.uav.Get() : nullptr };
        m_context->CSSetUnorderedAccessViews(0, 4, uavs, nullptr);
        m_context->CSSetShader(m_csGrassCull.Get(), nullptr, 0);
        Dispatch2D(gs.workgroupCount);
        // 2. Finalize draw arguments. For distant cards, also calculate a
        // stable output interval per tile, then scatter within each interval.
        if (stableCards) {
            m_context->CSSetShader(m_csGrassCardArgs.Get(), nullptr, 0);
            m_context->Dispatch(1, 1, 1);
            ++m_dispatchesLastFrame;
            m_context->CSSetShader(m_csGrassCardScatter.Get(), nullptr, 0);
            m_context->Dispatch(cardTiles, 1, 1);
        } else {
            m_context->CSSetShader(m_csGrassArgs.Get(), nullptr, 0);
            m_context->Dispatch(std::max(1u, (gc.topologyCount + 63u) / 64u), 1, 1);
        }
        ++m_dispatchesLastFrame;
        ID3D11ShaderResourceView* nullSrvs[9] = {};
        ID3D11UnorderedAccessView* nullUavs[4] = {};
        m_context->CSSetShaderResources(0, 9, nullSrvs);
        m_context->CSSetUnorderedAccessViews(0, 4, nullUavs, nullptr);
        m_context->CSSetShader(nullptr, nullptr, 0);
        if (collectStats)
            m_context->CopyResource(m_grassStatsStaging.Get(), m_grassStats.buffer.Get());

        // 3. Only submit topologies present in this window. No readback is needed.
        m_context->OMSetRenderTargets(t.rtvCount, t.rtvs, t.dsv);
        m_context->RSSetViewports(1, &t.viewport);
        m_context->OMSetDepthStencilState(t.depthState, 0);
        const float blendFactor[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        m_context->OMSetBlendState(m_bsOpaque.Get(), blendFactor, 0xFFFFFFFFu);
        // Double-sided grass cards. Only the material pass reads the facing.
        m_context->RSSetState(t.material && t.frontCCW ? m_rsCullNoneCCW.Get() : m_rsCullNone.Get());
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(t.material ? m_native.grassVs[gs.indexedWindow ? 1 : 0].Get() :
                               gs.indexedWindow ? m_vsIndexedGrass.Get() : m_vsGrass.Get(), nullptr, 0);
        m_context->PSSetShader(t.material ? m_native.grassMaterial.Get() : m_psGrass[t.gbuffer ? 1 : 0].Get(), nullptr, 0);
        ID3D11ShaderResourceView* vsSrvs[6] = { m_grassInstances.srv.Get(), m_grassMeshes.srv.Get(), m_grassDescriptors.srv.Get(), m_grassVertices.srv.Get(),
                                                m_grassIndices.srv.Get(), m_grassVisible.srv.Get() };
        m_context->VSSetShaderResources(0, 6, vsSrvs);
        ID3D11ShaderResourceView* atlas[] = {
            m_diffuseAtlasSrv ? m_diffuseAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            m_overflowAtlasSrv ? m_overflowAtlasSrv.Get() : m_fallbackAtlasSrv.Get(),
            useLod ? gs.lodTexture.Get() : nullptr, heights,
            m_terrainBinding.current, m_terrainBinding.previous
        };
        m_context->PSSetShaderResources(10, 6, atlas);
        ID3D11SamplerState* sampler = m_samplerLinearWrap.Get();
        m_context->PSSetSamplers(0, 1, &sampler);
        m_context->VSSetConstantBuffers(0, 4, cbs);
        m_context->PSSetConstantBuffers(0, 4, cbs);
        if (t.material) m_context->PSSetConstantBuffers(5, 1, t.composite->nativeLighting->constants[5].GetAddressOf());
        if (gs.indexedWindow) {
            m_context->IASetIndexBuffer(m_grassIndexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
            for (UINT i = 0; i < gc.topologyCount; ++i) {
                if (gs.topologies[i].windowCount && gs.topologies[i].indexCount) {
                    if (useLod && i + 1 == gc.topologyCount) {
                        m_grassSummary.cardOrder = stableCards ? GrassCardOrder::Ordered : GrassCardOrder::Append;
                        m_context->VSSetShader(m_vsGrassLod.Get(), nullptr, 0);
                        m_context->PSSetShader(t.material ? m_native.grassLodMaterial.Get() :
                                               m_psGrassLod[t.gbuffer ? 1 : 0].Get(), nullptr, 0);
                    }
                    m_context->DrawIndexedInstancedIndirect(m_grassArgs.buffer.Get(), i * 20u);
                    ++m_drawCallsLastFrame;
                }
            }
            m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_UNKNOWN, 0);
        } else {
            m_context->DrawInstancedIndirect(m_grassArgs.buffer.Get(), 0);
            ++m_drawCallsLastFrame;
        }
        ID3D11ShaderResourceView* nullVs[6] = {};
        m_context->VSSetShaderResources(0, 6, nullVs);
        m_context->PSSetShaderResources(10, 6, nullVs);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        gs.statsPending = collectStats;
    }

    GrassFrameStats D3D11NaniteRenderer::ReadbackGrassStats()
    {
        GrassFrameStats out;
        if (!m_grassStatsStaging || !m_grass.statsPending) {
            return out;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (SUCCEEDED(m_context->Map(m_grassStatsStaging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
            std::memcpy(out.raw.data(), mapped.pData, sizeof(std::uint32_t) * kGrassStatCount);
            m_context->Unmap(m_grassStatsStaging.Get(), 0);
            out.valid = true;
        }
        return out;
    }
}
