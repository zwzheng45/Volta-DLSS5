// test_temporal_stability <vdlss_small.pack> <1280x720 work.bgra>
// Repeat a preprocessed still image. This isolates network history and noise from
// presentation, HDR conversion, camera motion and any in-game temporal effects.
#include "vdlss.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {
constexpr int width = 1280, height = 720, frames = 32, warmup = 8;
constexpr size_t pixels = width * height, bytes = pixels * 4;
using Image = std::vector<unsigned char>;

struct Difference {
    double mae;
    int maximum;
    double mean_luma_change;
};

Difference compare(const unsigned char* now, const unsigned char* previous)
{
    // RGB code values, 0..255. Mean luma change is the absolute change in
    // frame-wide Rec.709 Y', useful for separating brightness pulses from grain.
    long long sum = 0, luma = 0;
    int maximum = 0;
    for (size_t i = 0; i < bytes; i += 4) {
        const int b = now[i] - previous[i], g = now[i + 1] - previous[i + 1], r = now[i + 2] - previous[i + 2];
        sum += std::abs(b) + std::abs(g) + std::abs(r);
        maximum = std::max({maximum, std::abs(b), std::abs(g), std::abs(r)});
        luma += 722 * b + 7152 * g + 2126 * r;
    }
    return {sum / (3.0 * pixels), maximum, std::abs(luma) / (10000.0 * pixels)};
}

struct Stats {
    int count = 0, maximum = 0;
    double sum = 0, peak_mae = 0, peak_luma = 0, last_mae = 0;
    void add(Difference d)
    {
        count++;
        sum += d.mae;
        maximum = std::max(maximum, d.maximum);
        peak_mae = std::max(peak_mae, d.mae);
        peak_luma = std::max(peak_luma, d.mean_luma_change);
        last_mae = d.mae;
    }
    void print(int fixed, int temporal, int first, int lag) const
    {
        std::printf("%d,%s,%d,%d,%d,%d,%.8f,%d,%.8f,%.8f,%.8f\n", fixed, temporal ? "zero" : "off",
                    first, frames, lag, count, sum / count, maximum, peak_mae, peak_luma, last_mae);
    }
};

bool measure(VdEngine* engine, const Image& input, int fixed, int temporal)
{
    if (vd_set_param(engine, "fixed_noise", float(fixed))) return false;
    Image previous[2] = {Image(bytes), Image(bytes)};
    Stats all[2], settled[2];
    for (int i = 0; i < frames; i++) {
        std::memcpy(vd_input(engine), input.data(), bytes);
        if (vd_process(engine, temporal, VD_OUT_BGRA8, i == 0)) return false;
        const auto* output = static_cast<const unsigned char*>(vd_output(engine));
        for (int lag = 1; lag <= 2 && lag <= i; lag++) {
            const auto d = compare(output, previous[(i - lag) % 2].data());
            all[lag - 1].add(d);
            if (i - lag >= warmup) settled[lag - 1].add(d);
        }
        std::memcpy(previous[i % 2].data(), output, bytes);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    for (int lag = 1; lag <= 2; lag++) {
        all[lag - 1].print(fixed, temporal, 1, lag);
        settled[lag - 1].print(fixed, temporal, warmup + 1, lag);
    }
    return true;
}

int failure()
{
    std::fprintf(stderr, "Temporal stability test failed: %s\n", vd_last_error());
    return 1;
}
} // namespace

int wmain(int argc, wchar_t** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: test_temporal_stability <model.pack> <1280x720 work.bgra>\n");
        return 2;
    }
    Image input(bytes);
    std::unique_ptr<FILE, decltype(&std::fclose)> file(_wfopen(argv[2], L"rb"), std::fclose);
    if (!file || std::fread(input.data(), 1, bytes, file.get()) != bytes || std::fgetc(file.get()) != EOF || std::ferror(file.get())) {
        std::fprintf(stderr, "Expected exactly %zu bytes of BGRA8 input\n", bytes);
        return 2;
    }
    VdEngine* engine = nullptr;
    if (vd_create(argv[1], -1, VD_SCHED_BLOCKING, &engine)) return failure();
    std::unique_ptr<VdEngine, decltype(&vd_destroy)> owner(engine, vd_destroy);
    std::fprintf(stderr, "%s, cinematic style, %dx%d BGRA8, %d frames per case\n", vd_device_name(engine), width, height, frames);
    if (vd_select(engine, width, height) || vd_set_param(engine, "style", 2.0f / 128.0f) ||
        vd_set_param(engine, "tone", 1.0f) || vd_set_param(engine, "structure", 1.0f) ||
        vd_set_param(engine, "intensity", 1.0f)) return failure();
    std::puts("fixed_noise,temporal,first,last,lag,pairs,mae,max_channel,peak_pair_mae,peak_mean_luma_change,last_pair_mae");
    for (int fixed : {0, 1})
        for (int temporal : {VD_TEMPORAL_OFF, VD_TEMPORAL_ZERO})
            if (!measure(engine, input, fixed, temporal)) return failure();
    return 0;
}
