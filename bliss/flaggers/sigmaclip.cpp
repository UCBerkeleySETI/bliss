#include <flaggers/sigmaclip.hpp>

#include <core/flag_values.hpp>

#include <bland/ops/ops.hpp>

#include <algorithm>
#include <fmt/core.h>
#if BLISS_CUDA
#include <bland/ops/sigma_clip_cuda.hpp>
#endif

using namespace bliss;

bland::ndarray bliss::flag_sigmaclip(const bland::ndarray &data, int max_iter, float low, float high) {

#if BLISS_CUDA
    if (data.device().device_type == kDLCUDA && data.dtype() == bland::ndarray::datatype::float32 &&
        data.shape().size() == 2 && data.numel() >= 512 &&
        data.strides() == std::vector<int64_t>{data.size(1), 1} &&
        data.offsets() == std::vector<int64_t>{0, 0}) {
        return bland::cuda::sigma_clip(data, max_iter, low, high, flag_values::sigma_clip);
    }
#endif
    if (data.device().device_type == kDLCPU && data.dtype() == bland::ndarray::datatype::float32 &&
        data.ndim() == 2 && data.strides() == std::vector<int64_t>{data.size(1), 1} &&
        data.offsets() == std::vector<int64_t>{0, 0}) {
        bland::ndarray mask(data.shape(), bland::ndarray::datatype::uint8, data.device());
        auto* bits = mask.data_ptr<uint8_t>();
        const auto* x = data.data_ptr<float>();
        const auto n = data.numel();
        std::fill_n(bits, n, uint8_t(0));
        auto stats = bland::masked_mean_stddev(data, mask);
        float mean = stats.first.scalarize<float>(), sd = stats.second.scalarize<float>();
        for (int iter = 0; iter < max_iter; ++iter) {
            volatile float left = sd * low;
            volatile float right = sd * high;
            const float lower = mean - left, upper = mean + right;
            for (int64_t j = 0; j < n; ++j)
                bits[j] = ((x[j] < lower) + (x[j] > upper)) * flag_values::sigma_clip;
            stats = bland::masked_mean_stddev(data, mask);
            const auto m = stats.first.scalarize<float>(), s = stats.second.scalarize<float>();
            if (std::abs(m - mean) < 1e-6f && std::abs(s - sd) < 1e-6f) break;
            mean = m;
            sd = s;
        }
        return mask;
    }
    constexpr float eps = 1e-6;
    auto            rfi = bland::zeros(data.shape(), bland::ndarray::datatype::uint8, data.device());

    auto [mean, stddev] = bland::masked_mean_stddev(data, rfi);
    for (int iter = 0; iter < max_iter; ++iter) {
        // fmt::print("iter {}:  mean={}    std={}\n", iter, mean.scalarize<float>(), stddev.scalarize<float>());
        rfi = (data < (mean - stddev * low)) + (data > (mean + stddev * high));

        auto [new_mean, new_std] = bland::masked_mean_stddev(data, rfi);
        if (std::abs((new_mean - mean).scalarize<float>()) < eps &&
            std::abs((new_std - stddev).scalarize<float>()) < eps) {
            break;
        } else {
            mean   = new_mean;
            stddev = new_std;
        }
    }

    return rfi * static_cast<uint8_t>(flag_values::sigma_clip);
}

coarse_channel bliss::flag_sigmaclip(coarse_channel cc_data, int max_iter, float low, float high) {

    bland::ndarray spectrum_grid = cc_data.data();
    bland::ndarray rfi_flags     = cc_data.mask();

    // 2. Generate SK flag
    auto rfi = flag_sigmaclip(spectrum_grid, max_iter, low, high);

    auto accumulated_rfi = rfi_flags + rfi; // a | operator would be more appropriate

    // 3. Store back accumulated rfi
    cc_data.set_mask(accumulated_rfi);

    return cc_data;
}

scan bliss::flag_sigmaclip(scan fil_data, int max_iter, float low, float high) {
    fil_data.add_coarse_channel_transform([max_iter, low, high](coarse_channel cc) {
        return flag_sigmaclip(cc, max_iter, low, high);
    });
    return fil_data;
}

observation_target bliss::flag_sigmaclip(observation_target observations, int max_iter, float low, float high) {
    for (auto &filterbank : observations._scans) {
        filterbank = flag_sigmaclip(filterbank, max_iter, low, high);
    }
    return observations;
}

cadence bliss::flag_sigmaclip(cadence observations, int max_iter, float low, float high) {
    for (auto &observation : observations._observations) {
        observation = flag_sigmaclip(observation, max_iter, low, high);
    }
    return observations;
}
