// The ReShade add-on API (tools/reshade-sdk, ReShade 6.8.0 = API 20, Dear ImGui 1.92.5) as this project may use it.
//
// ReShade is built with MSVC, this project with llvm-mingw. The two agree on everything except functions that
// return a struct by value: MSVC hands those a hidden pointer to the result, MinGW returns it in a register.
// So only these may be called:
//   - ReShade interface methods that return a scalar, a pointer or nothing (get_native, get_api, get_device,
//     get_color_space, ...) - never get_back_buffer, get_resource_desc and the like. Resources are reached
//     through the native D3D12 / DXGI objects instead.
//   - ImGui functions that do not return ImVec2 / ImVec4 (GetWindowSize, GetCursorPos, CalcTextSize,
//     GetContentRegionAvail, GetItemRect*, GetMousePos, ... are out).
// Parameters are fine either way: callbacks and methods take pointers, integers and ReShade's handles (structs
// of one 64-bit integer, which both compilers pass like that integer).
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#define ImTextureID ImU64
#include <imgui.h>
#include <reshade.hpp>
