// Command-line harness for the runtime:
//   vdcli <pack> <width> <height> <input.bgra | -> <output.bin | -> [temporal 0|1|2] [out 0|1] [frames] [sched 0|1|2]
// Reads width*height BGRA8 pixels, processes the same frame `frames` times, writes the last result.
#include "vdlss.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now_ms()
{
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return double(t.QuadPart) * 1e3 / double(f.QuadPart);
}

int wmain(int argc, wchar_t** argv)
{
    if (argc < 6) {
        std::fprintf(stderr, "usage: vdcli <pack> <width> <height> <input.bgra|-> <output.bin|-> [temporal] [out] [frames] [sched]\n");
        return 2;
    }
    const int width = _wtoi(argv[2]), height = _wtoi(argv[3]);
    const int temporal = argc > 6 ? _wtoi(argv[6]) : 0;
    const int out_mode = argc > 7 ? _wtoi(argv[7]) : 1;
    const int frames = argc > 8 ? _wtoi(argv[8]) : 20;
    const int sched = argc > 9 ? _wtoi(argv[9]) : 0;

    VdEngine* engine = nullptr;
    double t0 = now_ms();
    if (vd_create(argv[1], -1, sched, &engine)) {
        std::fprintf(stderr, "vd_create: %s\n", vd_last_error());
        return 1;
    }
    std::printf("device: %s, pack loaded in %.0f ms, plans:", vd_device_name(engine), now_ms() - t0);
    for (int i = 0; i < vd_plan_count(engine); i++) {
        int w = 0, h = 0;
        vd_plan_size(engine, i, &w, &h);
        std::printf(" %dx%d", w, h);
    }
    std::printf("\n");
    t0 = now_ms();
    if (vd_select(engine, width, height)) {
        std::fprintf(stderr, "vd_select: %s\n", vd_last_error());
        return 1;
    }
    std::printf("plan %dx%d selected in %.0f ms\n", width, height, now_ms() - t0);

    const size_t bytes = size_t(width) * size_t(height) * 4;
    std::vector<unsigned char> frame(bytes);
    unsigned char* input = frame.data();
    if (std::wstring(argv[4]) != L"-") {
        FILE* f = _wfopen(argv[4], L"rb");
        if (!f || std::fread(input, 1, bytes, f) != bytes) {
            std::fprintf(stderr, "cannot read %zu bytes of input\n", bytes);
            return 1;
        }
        std::fclose(f);
    } else {
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                unsigned char* p = input + (size_t(y) * width + x) * 4;
                p[0] = (unsigned char)(x * 255 / width); p[1] = (unsigned char)(y * 255 / height); p[2] = (unsigned char)((x + y) & 255); p[3] = 255;
            }
    }

    std::vector<double> times;
    for (int i = 0; i < frames; i++) {
        const double start = now_ms();
        std::memcpy(vd_input(engine), frame.data(), bytes);     // the input is double-buffered: fill it for every frame
        if (vd_process(engine, temporal, out_mode, i == 0)) {
            std::fprintf(stderr, "vd_process: %s\n", vd_last_error());
            return 1;
        }
        times.push_back(now_ms() - start);
    }
    if (!times.empty()) {
        std::vector<double> sorted(times.begin() + (times.size() > 4 ? 2 : 0), times.end());
        std::sort(sorted.begin(), sorted.end());
        double sum = 0;
        for (double v : sorted) sum += v;
        std::printf("frames %d: first %.2f ms, median %.2f ms, mean %.2f ms, min %.2f ms, max %.2f ms\n", frames, times[0],
                    sorted[sorted.size() / 2], sum / double(sorted.size()), sorted.front(), sorted.back());
    }
    if (std::wstring(argv[5]) != L"-") {
        FILE* f = _wfopen(argv[5], L"wb");
        if (!f || std::fwrite(vd_output(engine), 1, bytes, f) != bytes) {
            std::fprintf(stderr, "cannot write the output\n");
            return 1;
        }
        std::fclose(f);
    }
    vd_destroy(engine);
    return 0;
}
