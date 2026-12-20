#pragma once
#include <cstdint>
struct IDXGISwapChain;
struct ID3D12CommandQueue;

namespace frame_probe {
struct Sample {
    uint64_t id = 0;
    int phase = 0;
    double ui_mean = 0, ui_change = 0, ui_lag2 = 0;
    double scene_mean = 0, scene_change = 0, scene_lag2 = 0;
    unsigned ui_bright = 0;
};
// Call on a PRESENT buffer. True means a previous sample of this phase was ready.
bool sample(IDXGISwapChain* chain, ID3D12CommandQueue* queue, uint64_t id, int phase, Sample& previous);
void reset();   // drain before resize or teardown
}
