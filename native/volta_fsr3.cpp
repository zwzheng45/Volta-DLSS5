// Standalone FSR 3.0.3 DX12 upscaler. The later 3.1 SDK has a different dispatch ABI.
// https://github.com/optiscaler/OptiScaler/tree/e7af17efdbce8ad987707efb8076b17437e53d9f/OptiScaler/include/fsr3
#define VOLTA_UPSCALE_BACKEND L"volta_fsr3_backend.dll"
#define FSR_EXPORT(name) ffxFsr3Upscaler##name
#define VOLTA_FSR303
#include "legacy_fsr_adapter.h"
