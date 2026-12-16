
#include <preprocess/normalize.hpp>

#include <bland/ndarray.hpp>
#include <bland/ndarray_slice.hpp>
#include <bland/ops/ops.hpp>

#include <fmt/core.h>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include <limits>
#include <cmath>

using namespace bliss;

coarse_channel bliss::normalize(coarse_channel cc) {
    auto data = cc.data();
    if (data.device().device_type == kDLCPU && data.dtype() == bland::ndarray::datatype::float32 &&
        data.ndim() == 2 && data.strides() == std::vector<int64_t>{data.size(1), 1} &&
        data.offsets() == std::vector<int64_t>{0, 0}) {
        const auto* src = data.data_ptr<float>();
        const auto n = data.numel();
        float peak = std::numeric_limits<float>::lowest();
        for (int64_t j = 0; j < n; ++j)
            if (src[j] > peak) peak = src[j];
        bland::ndarray result(data.shape(), data.dtype(), data.device());
        auto* dst = result.data_ptr<float>();
        for (int64_t j = 0; j < n; ++j) dst[j] = src[j] / peak;
        cc.set_data(result);
        return cc;
    }
    auto norm_value = bland::max(data);
    auto normalized = bland::divide(data, norm_value);
    cc.set_data(normalized);
    return cc;
}

scan bliss::normalize(scan sc) {
    sc.add_coarse_channel_transform([](coarse_channel cc) { return normalize(cc); }, "normalize");
    return sc;
}

observation_target bliss::normalize(observation_target ot) {
    for (auto &scan_data : ot._scans) {
        scan_data = normalize(scan_data);
    }
    return ot;
}

cadence bliss::normalize(cadence ca) {
    for (auto &target : ca._observations) {
        target = normalize(target);
    }
    return ca;
}
