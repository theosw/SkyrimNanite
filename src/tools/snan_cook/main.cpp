#include "core/NifLoader.h"
#include "core/SnanV2Format.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cwctype>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

namespace fs = std::filesystem;
using namespace snan;
namespace
{
struct Job
{
    fs::path input, output;
};
struct Stats
{
    size_t files{}, failed{}, triangles{}, clusters{}, groups{}, levels{};
    uintmax_t inputBytes{}, outputBytes{};
};
std::wstring extension(fs::path path)
{
    auto ext = path.extension().wstring();
    for (auto &c : ext)
        c = static_cast<wchar_t>(std::towlower(c));
    return ext;
}
size_t positive(const fs::path &arg)
{
    auto str = arg.string();
    size_t value{};
    auto [end, err] = std::from_chars(str.data(), str.data() + str.size(), value);
    if (err != std::errc{} || end != str.data() + str.size() || !value)
        throw std::invalid_argument("Expected a positive integer, got " + str);
    return value;
}
Stats cook(const Job &job, bool emitV2)
{
    std::vector<RawSubmeshInput> meshes;
    SnanAsset asset;
    uint64_t hash;
    std::string error;
    if (!LoadNif(job.input, {}, meshes, hash, &error) || !BuildSnanAsset(meshes, {}, asset, &error))
        throw std::runtime_error(error);
    asset.sourceHash = hash;
    Stats result;
    for (const auto &m : meshes)
        result.triangles += m.indices.size() / 3;
    result.clusters = asset.clusters.size();
    result.groups = asset.groups.size();
    for (const auto &s : asset.submeshes)
        result.levels += s.levelCount;
    result.inputBytes = fs::file_size(job.input);
    // Publish a complete file even if an earlier cook exists at this destination.
    auto temp = job.output;
    temp += L"." + std::to_wstring(std::random_device{}()) + L".tmp";
    try
    {
        if (emitV2)
        {
            SnanV2EncodedAsset v2;
            if (!BuildSnanV2FromAsset(asset, v2, SnanV2CookOptions{}, nullptr, nullptr, &error) ||
                !SaveSnanV2File(temp, v2, &error))
                throw std::runtime_error(error);
        }
        else if (!SaveSnanFile(temp, asset, &error))
            throw std::runtime_error(error);
        result.outputBytes = fs::file_size(temp);
        fs::rename(temp, job.output);
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove(temp, ignored);
        throw;
    }
    return result;
}
int run(const std::vector<fs::path> &args)
{
    std::vector<Job> jobs;
    size_t threads = std::max(1u, std::thread::hardware_concurrency());
    bool emitV2 = false;
    std::vector<fs::path> filtered;
    filtered.reserve(args.size());
    for (const auto &a : args)
    {
        if (a == L"--v2")
            emitV2 = true;
        else
            filtered.push_back(a);
    }
    const std::wstring targetExt = emitV2 ? L".snan2" : L".snan";
    if (filtered.size() == 2 && filtered[0] != L"--dir")
    {
        const auto ext = extension(filtered[1]);
        if (ext != targetExt)
            throw std::invalid_argument(emitV2 ? "Output must have .snan2 extension when --v2 is specified"
                                               : "Output must have .snan extension");
        jobs.push_back({filtered[0], filtered[1]});
    }
    else if (filtered.size() >= 4 && filtered[0] == L"--dir" && filtered[2] == L"--out")
    {
        size_t limit = SIZE_MAX;
        for (size_t i = 4; i < filtered.size(); i += 2)
        {
            if (i + 1 == filtered.size())
                throw std::invalid_argument("Missing option value");
            if (filtered[i] == L"--limit")
                limit = positive(filtered[i + 1]);
            else if (filtered[i] == L"--threads")
                threads = positive(filtered[i + 1]);
            else
                throw std::invalid_argument("Unknown option " + filtered[i].string());
        }
        for (const auto &entry :
             fs::recursive_directory_iterator(filtered[1], fs::directory_options::skip_permission_denied))
        {
            if (!entry.is_regular_file() || extension(entry.path()) != L".nif")
                continue;
            auto output = filtered[3] / entry.path().lexically_relative(filtered[1]);
            jobs.push_back({entry.path(), output.replace_extension(targetExt)});
            if (jobs.size() == limit)
                break;
        }
    }
    else
    {
        std::cerr << "snan_cook <input.nif> <output.snan> [--v2]\nsnan_cook --dir <input_dir> --out <output_dir> "
                     "[--limit N] [--threads T] [--v2]\n";
        return 2;
    }
    if (jobs.empty())
        throw std::runtime_error("No NIF files found");
    std::atomic<size_t> next{};
    Stats total;
    std::mutex mutex;
    const auto start = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> workers;
        for (size_t w = 0; w < std::min(threads, jobs.size()); ++w)
        {
            workers.emplace_back([&] {
                for (;;)
                {
                    size_t i = next.fetch_add(1);
                    if (i >= jobs.size())
                        break;
                    try
                    {
                        auto s = cook(jobs[i], emitV2);
                        std::lock_guard lock(mutex);
                        ++total.files;
                        total.inputBytes += s.inputBytes;
                        total.outputBytes += s.outputBytes;
                        total.triangles += s.triangles;
                        total.clusters += s.clusters;
                        total.groups += s.groups;
                        total.levels += s.levels;
                    }
                    catch (const std::exception &e)
                    {
                        std::lock_guard lock(mutex);
                        ++total.failed;
                        std::cerr << jobs[i].input << " failed: " << e.what() << '\n';
                    }
                }
            });
        }
    }
    auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "Succeeded " << total.files << ", failed " << total.failed << ", input triangles "
              << total.triangles << ", clusters " << total.clusters << ", groups " << total.groups
              << ", submesh levels " << total.levels << ", compile ms " << elapsed << ", NIF bytes "
              << total.inputBytes << ", SNAN bytes " << total.outputBytes << ", SNAN/NIF "
              << (total.inputBytes ? double(total.outputBytes) / double(total.inputBytes) : 0) << '\n';
    return total.failed ? 1 : 0;
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
#else
int main(int argc, char **argv)
#endif
{
    try
    {
        return run({argv + 1, argv + argc});
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
