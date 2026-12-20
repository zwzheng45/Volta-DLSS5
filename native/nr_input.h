#pragma once
#include "upscale_frame.h"

// Observation is for display only. Frame generation can present two images per
// upscaler call. Never carry resources or permission to use them across a gap.
struct NrInputTracker {
    int route = NR_AUTO, backend = NR_AUTO;
    ULONGLONG seen = 0;
    DXGI_FORMAT scene_format = DXGI_FORMAT_UNKNOWN;
    unsigned motion_width = 0, motion_height = 0;
    struct Stream {
        int route = NR_AUTO, backend = NR_AUTO;
        unsigned count = 0;
        bool update(int input, int provider, bool valid) {
            if (!valid || route != input || backend != provider) count = 0;
            route = input;
            backend = provider;
            if (valid && count < 3) ++count;
            return count == 3;
        }
    } calls, vectors, scenes;

    void select(int selection) {
        // A lock changes which calls are eligible, not what the game called.
        // Only forced Present disables detection altogether.
        calls = vectors = scenes = {};
        if (selection == NR_PRESENT) *this = {};
    }

    void observe(ULONGLONG now, int input, int provider, bool present, DXGI_FORMAT format,
                 unsigned width = 0, unsigned height = 0) {
        if (present) {
            route = input;
            backend = provider;
            scene_format = format;
            motion_width = width;
            motion_height = height;
            seen = now;
        } else if (now - seen >= 1000) {
            route = backend = NR_AUTO;
            scene_format = DXGI_FORMAT_UNKNOWN;
            motion_width = motion_height = 0;
        }
    }
};
