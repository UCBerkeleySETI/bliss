#include "estimators/spectral_kurtosis.hpp"

#include <bland/ops/ops.hpp>

#include <algorithm>
#include <fmt/format.h>

using namespace bliss;

bland::ndarray bliss::estimate_spectral_kurtosis(const bland::ndarray &spectrum_grid, int32_t N, int32_t M, float d) {
    // fmt::print("INFO: spec kurtosis with M={}, N={}, d={}\n", M, N, d);
    if (spectrum_grid.device().device_type == kDLCPU && spectrum_grid.dtype() == bland::ndarray::datatype::float32 &&
        spectrum_grid.ndim() == 2 && spectrum_grid.strides() == std::vector<int64_t>{spectrum_grid.size(1), 1} &&
        spectrum_grid.offsets() == std::vector<int64_t>{0, 0}) {
        const auto width = spectrum_grid.size(1);
        const auto* src = spectrum_grid.data_ptr<float>();
        bland::ndarray sum({width}), squares({width});
        auto* total = sum.data_ptr<float>();
        auto* sq = squares.data_ptr<float>();
        std::fill_n(total, width, 0.f);
        std::fill_n(sq, width, 0.f);
        // Keep each channel's time order and round the square separately.
        for (int64_t i = 0; i < spectrum_grid.size(0); ++i) {
            for (int64_t j = 0; j < width; ++j) {
                const float x = src[i * width + j];
                total[j] += x;
                volatile float square = x * x;
                sq[j] += square;
            }
        }
        return ((M * N * d + 1) / (M - 1)) * (M * (squares / bland::square(sum)) - 1);
    }
    auto s1 = bland::square(bland::sum(spectrum_grid, {0}));
    auto s2 = bland::sum(bland::square(spectrum_grid), {0});
    auto sk = ((M * N * d + 1) / (M - 1)) * (M * (s2 / s1) - 1);
    return sk;
}

bland::ndarray bliss::estimate_spectral_kurtosis(coarse_channel &cc_data, float d) {
    const bland::ndarray spectrum_grid = cc_data.data();

    // 1. Compute spectral kurtosis along each channel
    auto M  = spectrum_grid.size(0);
    auto Fs = std::abs(1.0 / (1e6 * cc_data.foff()));
    auto N  = std::round(cc_data.tsamp() / Fs);

    auto sk = estimate_spectral_kurtosis(spectrum_grid, N, M, d);

    return sk;
}

