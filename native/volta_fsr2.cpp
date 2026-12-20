// Standalone FSR2 v2.2.1 DX12 dynamic effect API (single source per DLL).
// https://github.com/GPUOpen-Effects/FidelityFX-FSR2/tree/v2.2.1/src/ffx-fsr2-api
#define VOLTA_UPSCALE_BACKEND L"volta_fsr2_backend.dll"
#define FSR_EXPORT(name) ffxFsr2##name
#include "legacy_fsr_adapter.h"
