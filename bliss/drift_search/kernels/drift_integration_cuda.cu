#include "drift_integration_cuda.cuh"

#include "core/frequency_drift_plane.hpp"

#include <algorithm>

#include <fmt/core.h>
#include <fmt/format.h>

#include <thrust/device_vector.h>
#include <cmath> // std::round, std::abs

using namespace bliss;

// Each lane keeps a short window of adjacent tracks in registers.
constexpr int tracks_per_lane = 12;

// Three 10-bit fields are independent for tracks of at most 1023 samples.
// Unpack each field explicitly into a full uint32_t output.
__device__ inline unsigned pack_flags(unsigned mask) {
    return ((mask & flag_values::low_spectral_kurtosis) != 0) |
           (((mask & flag_values::high_spectral_kurtosis) != 0) << 10) |
           (((mask & flag_values::sigma_clip) != 0) << 20);
}

__global__ void integrate_drifts(float* drift_plane_data,
                                 uint32_t* sigmaclip_data,
                                 uint32_t* low_sk_rfi_data,
                                 uint32_t* high_sk_rfi_data,
                                 const float* spectrum_grid_data,
                                 const uint8_t* rfi_mask_data,
                                 int time_steps, int number_channels,
                                 const frequency_drift_plane::drift_rate* drifts) {
    // Issue neighboring drift trials over the same frequency tile together
    // so their input rows can be reused from the GPU cache.
    const int d = blockIdx.x;
    const int width = drifts[d].desmeared_bins;
    const auto m = drifts[d].drift_rate_slope;
    const int step = m >= 0 ? 1 : -1;
    // Narrow tracks share few samples. Use consecutive lanes for consecutive
    // frequencies, keeping reads and writes coalesced across each warp.
    if ((width == 1 || width == 2) && int64_t(width) * time_steps <= 1023) {
        for (int64_t f = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
             f < number_channels; f += int64_t(gridDim.y) * blockDim.x) {
            float sum = 0;
            unsigned counts = 0;
            int bins = 0;
            #pragma unroll 4
            for (int t = 0; t < time_steps; ++t) {
                const int64_t start = f + lroundf(m * t);
                if (start < 0 || start >= number_channels) break;
                const int64_t first = int64_t(t) * number_channels + start;
                sum += spectrum_grid_data[first];
                counts += pack_flags(rfi_mask_data[first]);
                ++bins;
                if (width == 2 && start + step >= 0 && start + step < number_channels) {
                    sum += spectrum_grid_data[first + step];
                    counts += pack_flags(rfi_mask_data[first + step]);
                    ++bins;
                }
            }
            const auto idx = int64_t(d) * number_channels + f;
            drift_plane_data[idx] = bins ? sum / bins : 0;
            low_sk_rfi_data[idx] = counts & 1023u;
            high_sk_rfi_data[idx] = (counts >> 10) & 1023u;
            sigmaclip_data[idx] = counts >> 20;
        }
        return;
    }
    for (int64_t channel = int64_t(tracks_per_lane) * (blockIdx.y * blockDim.x + threadIdx.x);
         channel < number_channels; channel += int64_t(tracks_per_lane) * gridDim.y * blockDim.x) {
        // Adjacent drift tracks overlap in all but one bin per row. Interior
        // groups can reuse those samples while summing each track in order.
        const int last = lroundf(m * (time_steps - 1));
        const int reach = abs(last) + width - 1;
        const bool interior = channel + tracks_per_lane - 1 < number_channels &&
            (step > 0 ? channel + tracks_per_lane - 1 + reach < number_channels : channel >= reach);
        if (interior && width >= 3 && int64_t(width) * time_steps <= 1023) {
            float sums[tracks_per_lane] = {};
            unsigned counts[tracks_per_lane] = {};
            const int origin = channel + (step < 0 ? tracks_per_lane - 1 : 0);
            for (int t = 0; t < time_steps; ++t) {
                const int64_t first = int64_t(t) * number_channels + origin + lroundf(m * t);
                float values[tracks_per_lane];
                unsigned flags[tracks_per_lane];
                #pragma unroll
                for (int j = 0; j < tracks_per_lane - 1; ++j) {
                    values[j] = spectrum_grid_data[first + j * step];
                    flags[j] = pack_flags(rfi_mask_data[first + j * step]);
                }
                #pragma unroll 4
                for (int j = 0; j < width; ++j) {
                    values[tracks_per_lane - 1] = spectrum_grid_data[first + (j + tracks_per_lane - 1) * step];
                    flags[tracks_per_lane - 1] = pack_flags(rfi_mask_data[first + (j + tracks_per_lane - 1) * step]);
                    #pragma unroll
                    for (int k = 0; k < tracks_per_lane; ++k) {
                        sums[k] += values[k];
                        counts[k] += flags[k];
                    }
                    #pragma unroll
                    for (int k = 0; k < tracks_per_lane - 1; ++k) {
                        values[k] = values[k + 1];
                        flags[k] = flags[k + 1];
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < tracks_per_lane; ++k) {
                const auto idx = int64_t(d) * number_channels + origin + k * step;
                drift_plane_data[idx] = sums[k] / (width * time_steps);
                low_sk_rfi_data[idx] = counts[k] & 1023u;
                high_sk_rfi_data[idx] = (counts[k] >> 10) & 1023u;
                sigmaclip_data[idx] = counts[k] >> 20;
            }
            continue;
        }
        for (int64_t f = channel; f < min(channel + tracks_per_lane, int64_t(number_channels)); ++f) {
            float sum = 0;
            int count = 0;
            unsigned low = 0, high = 0, clipped = 0;

            for (int t = 0; t < time_steps; ++t) {
                const int start = f + lroundf(m * t);
                // Offsets and desmearing always move in the same direction.
                // Once a row starts outside this band no later row can contribute.
                if (start < 0 || start >= number_channels) break;
                const int bins = min(width, step > 0 ? number_channels - start : start + 1);
                const int64_t first = int64_t(t) * number_channels + start;
                count += bins;
                #pragma unroll 4
                for (int j = 0; j < bins; ++j) {
                    const auto k = first + step * j;
                    sum += spectrum_grid_data[k];
                    const auto flags = rfi_mask_data[k];
                    low += (flags & flag_values::low_spectral_kurtosis) != 0;
                    high += (flags & flag_values::high_spectral_kurtosis) != 0;
                    clipped += (flags & flag_values::sigma_clip) != 0;
                }
            }
            const auto i = int64_t(d) * number_channels + f;
            drift_plane_data[i] = count ? sum / count : 0;
            low_sk_rfi_data[i] = low;
            high_sk_rfi_data[i] = high;
            sigmaclip_data[i] = clipped;
        }
    }
}

template <typename T, typename It>
thrust::device_vector<T> safe_device_vector(It begin_alloc, It end_alloc) {
    try {
        return thrust::device_vector<T>(begin_alloc, end_alloc);
    }
    catch (std::exception &e) {
        fmt::print("Error: {}\n", e.what());
        throw std::runtime_error("Memory allocation failed for thrust::device_vector");
    }
}

#include <thread>

[[nodiscard]] frequency_drift_plane
bliss::integrate_linear_rounded_bins_cuda(bland::ndarray    spectrum_grid,
                                         bland::ndarray    rfi_mask,
                                         std::vector<frequency_drift_plane::drift_rate> drift_rates,
                                         integrate_drifts_options options) {
    auto spectrum_ptr = spectrum_grid.data_ptr<float>();
    auto rfi_ptr      = rfi_mask.data_ptr<uint8_t>();

    auto time_steps      = spectrum_grid.size(0);
    auto number_channels = spectrum_grid.size(1);

    auto number_drifts = static_cast<int64_t>(drift_rates.size());

    bland::ndarray drift_plane({number_drifts, number_channels}, spectrum_grid.dtype(), spectrum_grid.device());

    auto rfi_in_drift    = integrated_flags(integrated_flags::overwrite_all{}, number_drifts, number_channels, rfi_mask.device());
    auto sigmaclip_rfi_ptr = rfi_in_drift.sigma_clip.data_ptr<uint32_t>();
    auto lowsk_rfi_ptr   = rfi_in_drift.low_spectral_kurtosis.data_ptr<uint32_t>();
    auto highsk_rfi_ptr  = rfi_in_drift.high_spectral_kurtosis.data_ptr<uint32_t>();

    auto drift_plane_ptr = drift_plane.data_ptr<float>();
    // All output cells are assigned by the kernel, including band edges.
    if (number_drifts == 0 || number_channels == 0) {
        return frequency_drift_plane(drift_plane, rfi_in_drift, time_steps, drift_rates);
    }
    auto dev_drift_slopes = safe_device_vector<frequency_drift_plane::drift_rate>(drift_rates.begin(), drift_rates.end());
    dim3 block(256);
    const auto tile = tracks_per_lane * block.x;
    dim3 grid(number_drifts, std::min<int64_t>((number_channels + tile - 1) / tile, 65535));
    integrate_drifts<<<grid, block>>>(
        drift_plane_ptr, sigmaclip_rfi_ptr, lowsk_rfi_ptr, highsk_rfi_ptr,
        spectrum_ptr, rfi_ptr, time_steps, number_channels,
        thrust::raw_pointer_cast(dev_drift_slopes.data()));

    const auto launch = cudaGetLastError();
    const auto status = launch == cudaSuccess ? cudaDeviceSynchronize() : launch;
    if (status != cudaSuccess) {
        throw std::runtime_error(fmt::format("Drift integration failed: {}", cudaGetErrorString(status)));
    }

    // normalize back by integration length
    frequency_drift_plane freq_drift(drift_plane, rfi_in_drift, time_steps, drift_rates);
    return freq_drift;
}
