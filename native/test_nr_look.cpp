// test_nr_look <model.pack> -- exercise the add-on's CUDA path without a game.
#include "vdlss.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Image = std::vector<uint32_t>;
struct Size { int w, h; };

void check(int result)
{
    if (result) throw std::runtime_error(vd_last_error());
}

Image pattern(Size size, int frame)
{
    Image image(size_t(size.w) * size.h);
    for (int y = 0; y < size.h; ++y) {
        for (int x = 0; x < size.w; ++x) {
            const int u = (x + frame * 7) % size.w, v = (y + frame * 3) % size.h;
            const unsigned light = ((u / 32 ^ v / 32) & 1) * 32;
            const unsigned r = 64 + u * 155 / size.w + light;
            const unsigned g = 25 + v * 184 / size.h + light;
            const unsigned b = (u + v) % 173 + light;
            image[size_t(y) * size.w + x] = 0xff000000u | (r << 16) | (g << 8) | b;
        }
    }
    return image;
}

Image run(VdEngine* engine, const Image& input, bool reset, int mode = VD_OUT_BGRA8)
{
    std::memcpy(vd_input(engine), input.data(), input.size() * sizeof(uint32_t));
    check(vd_process(engine, VD_TEMPORAL_ZERO, mode, reset));
    const auto* output = static_cast<const uint32_t*>(vd_output(engine));
    return Image(output, output + input.size());
}

void expect(bool ok, const char* message)
{
    if (!ok) throw std::runtime_error(message);
}

// The last pass is blended against the original, so changing the subtraction
// base can move the last bit at a rounding boundary. All channels must agree.
void compare(const Image& actual, const Image& expected, const char* message)
{
    size_t different = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == expected[i]) continue;
        ++different;
        for (int shift = 0; shift < 32; shift += 8)
            expect(std::abs(int((actual[i] >> shift) & 255) - int((expected[i] >> shift) & 255)) <= 1, message);
    }
    expect(different <= actual.size() / 1000, message);
    std::printf("%s: %zu/%zu pixels differ by one code\n", message, different, actual.size());
}

void test(VdEngine* e, Size size)
{
    check(vd_select(e, size.w, size.h));
    const Image frames[] = {pattern(size, 0), pattern(size, 1), pattern(size, 2)};
    const auto baseline = run(e, frames[0], true);
    VdLook look{1, 1, 0, {{0, 1, 1, 1}, {1.f / 128, .7f, .8f, .3f}, {2.f / 128, .6f, 1, 1}, {0, .9f, .5f, .7f}}};
    check(vd_set_look(e, &look));
    expect(run(e, frames[0], true) == baseline && baseline != frames[0], "default path mismatch or no effect");
    look.passes[0].skin = 0;
    check(vd_set_look(e, &look));
    const auto skin = run(e, frames[0], true);
    look.passes[0].skin = .75f;
    check(vd_set_look(e, &look));
    const auto other = run(e, frames[0], true);
    expect(skin != baseline && skin != other, "skin control had no effect");
    look.passes[0].skin = 1;
    std::puts("Default and skin controls passed");

    // Run each pass over the entire sequence in isolation. Noise advances
    // normally, so a stack advancing the frame index per pass also fails.
    Image serial[] = {frames[0], frames[1], frames[2]};
    Image first, two[3];
    for (int pass = 0; pass < 4; ++pass) {
        VdLook single{1, 1, 0, {look.passes[pass]}};
        check(vd_set_look(e, &single));
        for (int i = 0; i < (pass < 2 ? 3 : 1); ++i)
            serial[i] = run(e, serial[i], i == 0);
        if (pass == 0) first = serial[1];
        if (pass == 1) std::copy_n(serial, 3, two);
    }
    look.count = 4;
    check(vd_set_look(e, &look));
    compare(run(e, frames[0], false), serial[0], "Four passes vs serial");
    look.count = 2;
    check(vd_set_look(e, &look));
    Image pair[3];
    for (int i = 0; i < 3; ++i) {
        pair[i] = run(e, frames[i], false);
        compare(pair[i], two[i], "Two independent histories vs serial");
    }

    for (float extra : {.5f, 1.f, 3.f}) {
        run(e, frames[0], true);
        look.delta_passes = extra;
        check(vd_set_look(e, &look));
        const auto boosted = run(e, frames[1], false);
        expect(boosted != pair[1], "delta had no effect");
        for (size_t i = 0; i < boosted.size(); ++i) {
            for (int shift : {0, 8, 16}) {
                const int a = (first[i] >> shift) & 255, b = (pair[1][i] >> shift) & 255;
                const float target = std::clamp(b + extra * (b - a), 0.f, 255.f);
                // Account for rounding B before scaling, and rounding the final write.
                expect(std::abs(float((boosted[i] >> shift) & 255) - target) <= 1 + .5f * extra,
                       "delta must repeat only the last change");
            }
        }
        look.delta_passes = 0;
        check(vd_set_look(e, &look));
        expect(run(e, frames[2], false) == pair[2], "delta affected the next frame's history");
    }
    look.edit_strength = 0;
    check(vd_set_look(e, &look));
    expect(run(e, frames[0], false) == frames[0], "zero edit strength");
    look.edit_strength = 2;
    look.delta_passes = 3;
    check(vd_set_look(e, &look));
    check(vd_set_param(e, "intensity", 0));
    expect(run(e, frames[0], false) == frames[0], "zero final intensity");
    const auto neutral = run(e, frames[1], false, VD_OUT_DELTA10);
    expect(std::all_of(neutral.begin(), neutral.end(), [](uint32_t x) { return x == 0xe0080200u; }), "zero packed delta");
    check(vd_set_param(e, "intensity", 1));
    std::puts("Last-pass delta, history and zero strengths passed");

    for (const auto& [count, extra] : {std::pair{1, 0}, {1, 1}, {2, 0}, {4, 0}}) {
        VdLook timed{count, 1, float(extra), {}};
        for (auto& pass : timed.passes) pass = {0, 1, 1, 1};
        check(vd_set_look(e, &timed));
        double ms = 0;
        for (int i = 0; i < 7; ++i) {
            run(e, frames[0], i == 0);
            if (i >= 2) ms += vd_gpu_ms(e);
        }
        std::printf("%d pass(es), delta %d: %.3f ms GPU average including staging\n", count, extra, ms / 5);
    }
}
} // namespace

int wmain(int argc, wchar_t** argv) try
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_nr_look <model.pack>\n");
        return 2;
    }
    VdEngine* engine = nullptr;
    check(vd_create(argv[1], -1, VD_SCHED_BLOCKING, &engine));
    std::unique_ptr<VdEngine, decltype(&vd_destroy)> owner(engine, vd_destroy);
    std::vector<Size> plans(vd_plan_count(engine));
    expect(!plans.empty(), "no plans in the model pack");
    for (size_t i = 0; i < plans.size(); ++i) check(vd_plan_size(engine, int(i), &plans[i].w, &plans[i].h));
    std::sort(plans.begin(), plans.end(), [](Size a, Size b) { return size_t(a.w) * a.h < size_t(b.w) * b.h; });
    const auto size = plans.front();
    std::printf("%s %dx%d\n", vd_device_name(engine), size.w, size.h);
    test(engine, size);
    if (plans.size() > 1) {
        const auto input = pattern(size, 0), before = run(engine, input, true);
        check(vd_select(engine, plans[1].w, plans[1].h));
        run(engine, pattern(plans[1], 1), false);
        check(vd_select(engine, size.w, size.h));
        expect(run(engine, input, false) == before, "history survived a resolution change");
        std::puts("Resolution switch passed");
    }
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "NR look test failed: %s\n", error.what());
    return 1;
}
