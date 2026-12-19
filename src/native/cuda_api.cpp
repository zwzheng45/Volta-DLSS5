#include "cuda_api.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

bool cuda_load(CudaApi& api, std::string& error)
{
    if (api.library) return true;
    HMODULE lib = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) {
        error = "nvcuda.dll (NVIDIA driver) could not be loaded";
        return false;
    }
#define X(name, ret, args)                                                         \
    api.name = reinterpret_cast<ret (*) args>(GetProcAddress(lib, #name));         \
    if (!api.name) { error = "nvcuda.dll lacks " #name; FreeLibrary(lib); return false; }
    VD_CUDA_FUNCTIONS(X)
#undef X
    api.library = lib;
    return true;
}
