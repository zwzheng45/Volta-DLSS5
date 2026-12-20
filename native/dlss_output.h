#pragma once

#include <windows.h>
#include <cwchar>
#include <string>

// For a managed DLSS-only profile. OptiScaler reads its backend and sizing
// policy during startup, before ReShade has a device. Never rebuild a live
// upscaler context underneath the game.
namespace DlssOutput {
enum Choice { Native = 0, Fsr = 1, Xess = 2 };
inline std::wstring read(const std::wstring& path, const wchar_t* section, const wchar_t* key)
{
    wchar_t value[128]{};
    GetPrivateProfileStringW(section, key, L"", value, ARRAYSIZE(value), path.c_str());
    return value;
}

inline int selected(const std::wstring& root)
{
    const auto ini = root + L"\\OptiScaler.ini";
    const auto backend = read(ini, L"Upscalers", L"Dx12Upscaler");
    if (!_wcsicmp(backend.c_str(), L"VoltaFSR")) return Fsr;
    if (_wcsicmp(backend.c_str(), L"xess")) return -1;
    return read(root + L"\\OptiScaler\\volta_output.ini", L"Volta", L"Native") == L"1" ? Native : Xess;
}

inline bool save(const std::wstring& root, int choice)
{
    if (choice < Native || choice > Xess) return false;
    const auto ini = root + L"\\OptiScaler.ini";
    const auto provider = root + L"\\OptiScaler\\volta_output.ini";
    const auto exists = [&](const wchar_t* path) {
        const auto attributes = GetFileAttributesW((root + path).c_str());
        return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & FILE_ATTRIBUTE_DIRECTORY);
    };
    if (!exists(L"\\OptiScaler.ini")) return false;
    if (choice == Fsr) {
        if (!exists(L"\\OptiScaler\\custom\\VoltaFSR\\ffx\\volta_fsr.dll") ||
            !exists(L"\\OptiScaler\\custom\\VoltaFSR\\ffx\\backend\\volta_fsr_backend.dll")) return false;
    } else if (!exists(L"\\OptiScaler\\libxess.dll") ||
               !exists(L"\\OptiScaler\\backend\\volta_xess_backend.dll")) return false;

    struct Edit {
        const std::wstring& path;
        const wchar_t *section, *key, *value;
        std::wstring before;
    };
    Edit changes[] = {
        {provider, L"Volta", L"Native", choice == Native ? L"1" : L"0", {}},
        {ini, L"UpscaleRatio", L"UpscaleRatioOverrideValue", choice == Native ? L"1.0" : L"auto", {}},
        {ini, L"UpscaleRatio", L"UpscaleRatioOverrideEnabled", choice == Native ? L"true" : L"false", {}},
        {ini, L"Upscalers", L"Dx12Upscaler", choice == Fsr ? L"VoltaFSR" : L"xess", {}}
    };
    for (auto& entry : changes) {
        entry.before = read(entry.path, entry.section, entry.key);
        if (entry.before == entry.value) continue;
        if (!WritePrivateProfileStringW(entry.section, entry.key, entry.value, entry.path.c_str()) ||
            read(entry.path, entry.section, entry.key) != entry.value) {
            for (auto* p = &entry; ; --p) {
                if (p->before != p->value)
                    WritePrivateProfileStringW(p->section, p->key, p->before.empty() ? nullptr : p->before.c_str(), p->path.c_str());
                if (p == changes) break;
            }
            return false;
        }
    }
    return true;
}
}
