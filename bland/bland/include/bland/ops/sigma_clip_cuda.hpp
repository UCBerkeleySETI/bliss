#pragma once

#include <bland/ndarray.hpp>

namespace bland::cuda {
// Only for contiguous float32 spectra. The result is a uint8 mask.
ndarray sigma_clip(const ndarray& data, int iterations, float low, float high, uint8_t flag);
}
