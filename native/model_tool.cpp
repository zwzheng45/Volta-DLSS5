// CPU-only builder for a known Small template. Never loads code from the source or the template.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Path = std::filesystem::path;
using Bytes = std::vector<BYTE>;
using View = std::span<const BYTE>;
constexpr size_t limit = 512u << 20;
constexpr float softmax = 0.044921875f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

Bytes read_file(const Path& path, size_t maximum)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot read " + path.string());
    const auto length = f.tellg();
    require(length > 0 && size_t(length) <= maximum, "File is empty or too large.");
    Bytes data(static_cast<size_t>(length));
    require(bool(f.seekg(0).read(reinterpret_cast<char*>(data.data()), length)), "Incomplete read.");
    return data;
}

void save(const Path& path, View data)
{
    // No replacement, even when another instance creates the file during conversion.
    const auto temp = path.wstring() + L".tmp";
    HANDLE file = CreateFileW(temp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(file != INVALID_HANDLE_VALUE, "Cannot create temporary output. Check the folder or use another file name.");
    DWORD n = 0;
    const bool ok = WriteFile(file, data.data(), DWORD(data.size()), &n, nullptr) && n == data.size() && FlushFileBuffers(file);
    CloseHandle(file);
    if (!ok || !MoveFileW(temp.c_str(), path.c_str())) {
        DeleteFileW(temp.c_str());
        throw std::runtime_error("Cannot write output. Existing files are never overwritten.");
    }
}

View slice(View data, size_t offset, size_t length)
{
    require(offset <= data.size() && length <= data.size() - offset, "Truncated or incompatible data.");
    return data.subspan(offset, length);
}

View take(View& data, size_t length)
{
    const View result = slice(data, 0, length);
    data = data.subspan(length);
    return result;
}

template <typename T> T load(View data, size_t offset)
{
    T value;
    std::memcpy(&value, slice(data, offset, sizeof(T)).data(), sizeof(T));
    return value;
}

std::string text(View data)
{
    return {reinterpret_cast<const char*>(data.data()), data.size()};
}

bool matches(View bytes, View expected)
{
    BYTE hash[32];
    return expected.size() == sizeof(hash) &&
           BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, const_cast<BYTE*>(bytes.data()), ULONG(bytes.size()), hash, sizeof(hash)) >= 0 &&
           !std::memcmp(hash, expected.data(), sizeof(hash));
}

// Restore the seven model-dependent scalars held in the original launch manifest.
struct Scalars {
    std::string blend;
    std::array<std::string, 6> q;

    void insert(std::string& manifest) const
    {
        auto replace = [&](const std::string& key, const std::string& value) {
            require(!value.empty() && value.size() < 40, "Missing model scale.");
            size_t pos = 0;
            while ((pos = manifest.find(key, pos)) != std::string::npos) {
                manifest.replace(pos, key.size(), value);
                pos += value.size();
            }
        };
        replace("@B", blend);
        for (size_t i = 0; i < q.size(); ++i) replace("@Q" + std::to_string(i), q[i]);
    }
};

using Weights = std::map<std::string, View>;

Weights from_pack(View data, Scalars& values)
{
    const auto n = load<UINT64>(data, 8);
    require(n < (16u << 20), "Invalid source pack manifest.");
    std::istringstream manifest(text(slice(data, 16, n)));
    const size_t base = (16 + n + 15) & ~size_t(15);
    Weights weights;
    std::string line;
    require(bool(std::getline(manifest, line)) && line == "model small", "Expected a Small pack.");
    size_t q = 0;
    while (std::getline(manifest, line)) {
        std::istringstream fields(line);
        std::string kind, name, tag;
        fields >> kind;
        if (kind == "weight") {
            size_t index, offset, size;
            require(bool(fields >> index >> offset >> size >> name) && offset <= data.size(), "Invalid weight record.");
            require(weights.emplace(name, slice(data, base + offset, size)).second, "Duplicate weight record.");
        } else if (kind == "param" && fields >> name >> tag && name == "blend_scale") {
            fields >> values.blend;
        } else if (kind == "launch" && q < values.q.size() && fields >> tag >> name && name == "win32") {
            while (fields >> tag)
                if (tag.size() == 9 && tag[0] == 'f') { values.q[q++] = tag; break; }
        }
    }
    require(!weights.empty() && q == values.q.size(), "Missing Small weights or scales.");
    return weights;
}

void read_scales(View data, std::istream& recipe, Scalars& values)
{
    size_t offset;
    require(bool(recipe >> offset), "Missing blend scale offset.");
    const double blend = std::bit_cast<_Float16>(load<uint16_t>(data, offset));
    char buf[64];
    const auto number = std::to_chars(buf, buf + sizeof(buf), blend);
    require(number.ec == std::errc{}, "Invalid blend scale.");
    values.blend.assign(buf, number.ptr);
    for (auto& q : values.q) {
        require(bool(recipe >> offset), "Missing attention scale offset.");
        const float value = load<float>(data, offset) * softmax;
        std::snprintf(buf, sizeof(buf), "f%08x", std::bit_cast<uint32_t>(value));
        q = buf;
    }
}

// vdlss/pack.py: B fragments are ordered by N chunk, K chunk, high half, lane, row group, element.
size_t fragment(size_t k, size_t row, size_t col)
{
    const size_t block = (col / 8) * (k / 16) + row / 16;
    return block * 128 + ((col >> 2) & 1) * 64 + (row & 3) * 16 + ((row >> 2) & 3) * 4 + (col & 3);
}

size_t swizzled(size_t index)
{
    // Destination bit 0..11 -> source coordinate bit, within one 64x64 attention bias.
    constexpr unsigned bits[] = {0, 10, 4, 1, 3, 6, 7, 9, 2, 5, 8, 11};
    size_t source = index & ~size_t(4095);
    for (unsigned i = 0; i < 12; ++i) source |= ((index >> bits[i]) & 1) << i;
    return source;
}

void convert(View data, std::istream& recipe, std::span<BYTE> dest)
{
    std::string op;
    size_t first, second, k, n;
    require(bool(recipe >> op >> first >> second >> k >> n), "Incomplete tensor recipe.");
    const size_t size = dest.size();
    require(size && !(size % 2), "Invalid tensor size.");
    if (op == "zero") return;
    if (op == "copy") {
        std::memcpy(dest.data(), slice(data, first, size).data(), size);
        return;
    }
    if (op == "scale" || op == "global") {
        View input = slice(data, first, size);
        require(size % 4 == 0, "Invalid scale shape.");
        for (size_t i = 0; i < size; i += 4) {
            float value = load<float>(input, i);
            if (op == "global") value *= std::sqrt(32.0f);
            value *= softmax;
            std::memcpy(dest.data() + i, &value, 4);
        }
        return;
    }
    auto put = [&](size_t i, uint16_t bits) {
        require(i < size / 2, "Invalid packed tensor index.");
        std::memcpy(dest.data() + 2 * i, &bits, 2);
    };
    if (op == "diag" || op == "merge") {
        const size_t groups = op == "merge" ? 2 : 1;
        require(size == groups * 1024, "Invalid diagonal shape.");
        for (size_t g = 0; g < groups; ++g) {
            View v = slice(data, g ? second : first, 64);
            for (size_t j = 0; j < 32; ++j)
                put(g * 512 + (j / 8) * 128 + fragment(16, j % 16, j % 8), load<uint16_t>(v, 2 * j));
        }
        return;
    }
    if (op == "head") {
        require(size == 512, "Invalid head shape.");
        for (size_t g = 0; g < 2; ++g) {
            View v = slice(data, g ? second : first, 128);
            for (size_t j = 0; j < 64; ++j) put(fragment(32, g * 16 + j / 4, j % 4), load<uint16_t>(v, 2 * j));
        }
        return;
    }
    View input = slice(data, first, size);
    if (op == "swizzle" || op == "affine") {
        const bool reorder = op == "swizzle";
        for (size_t i = 0; i < size / 2; ++i) {
            const float v = std::bit_cast<_Float16>(load<uint16_t>(input, 2 * (reorder ? swizzled(i) : i)));
            put(i, std::bit_cast<uint16_t>(static_cast<_Float16>(v * softmax + 1.30078125f)));
        }
        return;
    }
    const bool transpose = op == "transpose", expand = op == "expand";
    require((transpose || expand || op == "pack") && k && n && k <= 16384 && n <= 16384 && !(k % 16) && !(n % 8) &&
            !(size % (2 * k * n)) && (!expand || n == 128), "Invalid matrix shape or operation.");
    for (size_t base = 0; base < size / 2; base += k * n)
        for (size_t y = 0; y < k; ++y)
            for (size_t x = 0; x < n; ++x) {
                const size_t src = expand ? ((x / 32) * k + y) * 32 + x % 32 : y * n + x;
                const size_t out = transpose ? x * k + y : fragment(k, y, x);
                put(base + out, load<uint16_t>(input, 2 * (base + src)));
            }
}

Bytes generate(View layout, View input)
{
    require(text(take(layout, 8)) == "VDLSST01", "Expected a vdlss_small.vdt template.");
    const auto source_hash = take(layout, 32), target_hash = take(layout, 32);
    const auto header_size = load<UINT64>(layout, 0), recipe_size = load<UINT64>(layout, 8);
    take(layout, 16);
    std::string header = text(take(layout, header_size));
    std::istringstream instructions(text(take(layout, recipe_size)));
    Scalars values;
    Weights weights;
    const bool pack = text(slice(input, 0, 8)) == "VDLSSPK1";
    if (pack) {
        weights = from_pack(input, values);
    } else {
        // A template describes exactly one logical tensor data layout. Header metadata/order can
        // change, but the data section must match before using any tensor offsets from the template.
        const auto n = load<UINT64>(input, 0);
        require(n && n < (1u << 20) && n <= input.size() - 8 && input[8] == '{',
                "Supply Small logical safetensors or an older VDLSSPK1 pack. DLL input is not supported.");
        input = input.subspan(8 + n);
        require(matches(input, source_hash), "Incompatible logical weights or layout for this template.");
        read_scales(input, instructions, values);
    }
    values.insert(header);
    const UINT64 length = header.size();
    Bytes result((16 + length + 15) & ~size_t(15));
    std::memcpy(result.data(), "VDLSSPK1", 8);
    std::memcpy(result.data() + 8, &length, 8);
    std::memcpy(result.data() + 16, header.data(), header.size());
    const size_t base = result.size();
    std::istringstream manifest(header);
    std::string line;
    while (std::getline(manifest, line)) {
        const bool module = line.starts_with("module ");
        if (!module && !line.starts_with("weight ")) continue;
        size_t index, offset, size;
        std::string kind, name;
        std::istringstream fields(line);
        require(bool(fields >> kind >> index >> offset >> size >> name) && size && size <= limit - result.size() &&
                offset == result.size() - base, "Invalid template blob record.");
        const size_t start = result.size();
        result.resize((start + size + 15) & ~size_t(15));
        auto dest = std::span(result).subspan(start, size);
        if (module) {
            std::memcpy(dest.data(), take(layout, size).data(), size);
        } else if (pack) {
            const auto it = weights.find(name);
            require(it != weights.end() && it->second.size() == size, "Incompatible source pack. Use the logical safetensors instead.");
            std::memcpy(dest.data(), it->second.data(), size);
        } else {
            convert(input, instructions, dest);
        }
    }
    require(layout.empty() && matches(result, target_hash), "Pack verification failed. No file was written.");
    return result;
}
} // namespace

int wmain(int argc, wchar_t** argv)
{
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "Usage: model_tool.exe <Small-logical.safetensors|old.pack> [new.pack] [vdlss_small.vdt]\n");
        return 2;
    }
    try {
        wchar_t file[32768];
        const DWORD n = GetModuleFileNameW(nullptr, file, 32768);
        require(n && n < 32768, "Cannot locate program folder.");
        const Path home = Path(file).parent_path();
        const Path output = argc >= 3 ? Path(argv[2]) : home / L"vdlss_small.pack";
        const Path layout = argc >= 4 ? Path(argv[3]) : home / L"vdlss_small.vdt";
        require(!std::filesystem::exists(output), "Output already exists. Choose a new file name.");
        require(_wcsicmp(Path(argv[1]).extension().c_str(), L".dll") != 0,
                "DLL input is not supported. Supply Small logical safetensors or an older VDLSSPK1 pack.");
        save(output, generate(read_file(layout, 64u << 20), read_file(argv[1], limit)));
        std::wprintf(L"Verified and wrote %ls\n", output.c_str());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "model_tool: %s\n", error.what());
        return 1;
    }
}
