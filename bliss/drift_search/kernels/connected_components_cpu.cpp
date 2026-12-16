#include "connected_components_cpu.hpp"

#include <drift_search/hit_search.hpp> // component

#include <bland/stride_helper.hpp>

#include <fmt/core.h>
#include <fmt/format.h>

#include <queue>
#include <atomic>
#include <cstdlib>
#include <future>
#include <thread>
#include <cmath>
#include <algorithm>

using namespace bliss;

std::vector<protohit> bliss::find_components_in_binary_mask_cpu(const bland::ndarray         &mask,
                                                                 std::vector<bland::nd_coords> neighborhood) {
    // We're going to change values, so get a copy
    auto threshold_mask = bland::copy(mask);
    // Thresholded_mask holds binary information on which bins passed a threshold. Group adjacent
    // bins that passed the threshold together (connected components)
    std::vector<protohit> components;

    auto                 thresholded_data    = threshold_mask.data_ptr<uint8_t>();
    auto                 thresholded_shape   = threshold_mask.shape();
    auto                 thresholded_strides = threshold_mask.strides();

    auto curr_coord = freq_drift_coord{.drift_index=0, .frequency_channel=0};

    auto numel = threshold_mask.numel();

    std::queue<freq_drift_coord> coord_queue;

    for (int64_t n = 0; n < numel; ++n) {
        // dereference threshold_mask w/ linear offset computed from current nd_index
        // auto curr_linear = strider.to_linear_offset(curr_coord);
        auto curr_linear = curr_coord.drift_index * thresholded_strides[0] + curr_coord.frequency_channel * thresholded_strides[1];
        if (thresholded_data[curr_linear] > 0) {
            coord_queue.push(curr_coord);
            protohit this_component;

            while (!coord_queue.empty()) {
                auto idx = coord_queue.front();
                coord_queue.pop();

                auto linear_index = idx.drift_index * thresholded_strides[0] + idx.frequency_channel * thresholded_strides[1];

                // Assume in bounds and if above threshold, add it to the protohit
                if (thresholded_data[linear_index] > 0) {
                    this_component.locations.push_back(idx);
                    thresholded_data[linear_index] = 0;

                    // Then add all of the neighbors as candidates
                    for (auto &neighbor_offset : neighborhood) {
                        auto neighbor_coord = idx;
                        neighbor_coord.drift_index += neighbor_offset[0];
                        neighbor_coord.frequency_channel += neighbor_offset[1];

                        // If this is in bounds, above threshold, not visited add it
                        if (neighbor_coord.drift_index >= 0 && neighbor_coord.drift_index < thresholded_shape[0] &&
                                neighbor_coord.frequency_channel >= 0 && neighbor_coord.frequency_channel < thresholded_shape[1]) {
                            // TODO: add back in that we have not visited this
                            coord_queue.push(neighbor_coord);
                        }
                    }
                } else {
                    // Otherwise, toss it away
                    continue;
                }
            }

            components.push_back(this_component); // Assuming 's' is some statistic you compute for each protohit
        }

        if (++curr_coord.frequency_channel == thresholded_shape[1]) {
            ++curr_coord.drift_index;
            curr_coord.frequency_channel = 0;
        }
    }
    return components;
}

constexpr int64_t tile = 2048;

static std::vector<protohit>
components_cpu(bland::ndarray doppler_spectrum, integrated_flags* dedrifted_rfi, float noise_floor,
               const std::vector<protohit_drift_info>& noise_per_drift, float snr_threshold, int neighbor_l1_dist,
               const uint8_t* seed_tiles = nullptr) {
    std::vector<protohit> components;

    if (doppler_spectrum.dtype() != bland::ndarray::datatype::float32) {
        throw std::runtime_error("find_components_above_threshold: dedrifted doppler spectrum was not float. Only cpu "
                                 "float is supported right now");
    }
    auto doppler_spectrum_data    = doppler_spectrum.data_ptr<float>();
    auto doppler_spectrum_strides = doppler_spectrum.strides();
    auto doppler_spectrum_shape = doppler_spectrum.shape();

    const auto& visited_shape = doppler_spectrum_shape;
    const int64_t visited_strides[] = {visited_shape[1], 1};
    std::vector<uint8_t> visited_data(doppler_spectrum.numel());
    std::queue<freq_drift_coord> coord_queue;
    const int64_t tiles = (visited_shape[1] + tile - 1) / tile;
    auto visit_seed = [&](freq_drift_coord curr_coord) {
        // Compute linear offsets for current location to search
        auto visited_linear = curr_coord.drift_index * visited_strides[0] + curr_coord.frequency_channel * visited_strides[1];
        auto doppler_spectrum_linear = curr_coord.drift_index * doppler_spectrum_strides[0] + curr_coord.frequency_channel * doppler_spectrum_strides[1];

        // If not visited and signal is above threshold...
        auto this_drift_noise = noise_per_drift[curr_coord.drift_index].integration_adjusted_noise;
        auto candidate_snr = (doppler_spectrum_data[doppler_spectrum_linear] - noise_floor) / this_drift_noise;
        if (visited_data[visited_linear] == 0 && candidate_snr > snr_threshold) {
            coord_queue.push(curr_coord);
            protohit this_component;
            this_component.max_integration = 0;
            this_component.snr = std::numeric_limits<float>::min();

            while (!coord_queue.empty()) {
                auto idx = coord_queue.front();
                coord_queue.pop();

                auto this_coord_visited_linear = idx.drift_index * visited_strides[0] + idx.frequency_channel * visited_strides[1];
                auto this_coord_doppler_spectrum_linear = idx.drift_index * doppler_spectrum_strides[0] + idx.frequency_channel * doppler_spectrum_strides[1];

                // Test if this drift is part of the current cluster:
                // * we have not visited this yet
                // * it passes the hard threshold
                // TODO, add some more to greedily merge clusters split by noise / minor signal power drops at off
                // integrations by testing a distance metric We might even want to pass a callable if we can define this
                // well (and expose to python as callable!)
                // Assume in bounds and if above threshold, add it to the protohit
                if (visited_data[this_coord_visited_linear] == 0) {
                    ++visited_data[this_coord_visited_linear]; // Mark as visited

                    auto this_coord_val = doppler_spectrum_data[this_coord_doppler_spectrum_linear];
                    auto this_drift_noise = noise_per_drift[idx.drift_index].integration_adjusted_noise;
                    auto this_coord_snr = (this_coord_val - noise_floor) / this_drift_noise;

                    if (this_coord_snr > snr_threshold/2) {
                        // Track some stats for this cluster like the maximum value and where it is
                        if (this_coord_snr > this_component.snr) {
                            this_component.index_max = idx;
                            this_component.max_integration = this_coord_val;
                            this_component.desmeared_noise = this_drift_noise;
                            this_component.snr = this_coord_snr;
                        }

                        this_component.locations.push_back(idx);

                        // Then add all of the neighbors as candidates
                        for (int freq_neighbor_offset=-neighbor_l1_dist; freq_neighbor_offset < neighbor_l1_dist; ++freq_neighbor_offset) {
                            for (int drift_neighbor_offset=-neighbor_l1_dist + abs(freq_neighbor_offset); drift_neighbor_offset < neighbor_l1_dist-abs(freq_neighbor_offset); ++drift_neighbor_offset) {
                                auto neighbor_coord = idx;

                                neighbor_coord.drift_index += drift_neighbor_offset;
                                neighbor_coord.frequency_channel += freq_neighbor_offset;

                                // If this is in bounds, not visited add it
                                if (neighbor_coord.drift_index >= 0 && neighbor_coord.drift_index < visited_shape[0]
                                        && neighbor_coord.frequency_channel >= 0 && neighbor_coord.frequency_channel < visited_shape[1]) {
                                    auto neighbor_visited_linear = neighbor_coord.drift_index * visited_strides[0] + neighbor_coord.frequency_channel * visited_strides[1];
                                    if (visited_data[neighbor_visited_linear] == 0) {
                                        coord_queue.push(neighbor_coord);
                                    }
                                }
                            }
                        }
                    } else {
                        // Otherwise, toss it away
                        continue;
                    }
                }
            }

            // We have the index_max and max. Use that to come up with binwidth and index_center
            auto max_drift_index = this_component.index_max.drift_index;
            int64_t lower_freq_index_at_rate = this_component.index_max.frequency_channel;
            int64_t upper_freq_index_at_rate = this_component.index_max.frequency_channel;
            for (const auto &l : this_component.locations) {
                if (l.drift_index == max_drift_index) {
                    if (l.frequency_channel > upper_freq_index_at_rate) {
                        upper_freq_index_at_rate = l.frequency_channel;
                    } else if (l.frequency_channel < lower_freq_index_at_rate) {
                        lower_freq_index_at_rate = l.frequency_channel;
                    }
                }
            }
            this_component.binwidth = (upper_freq_index_at_rate - lower_freq_index_at_rate);
            this_component.index_center = {.drift_index=max_drift_index, .frequency_channel=(upper_freq_index_at_rate + lower_freq_index_at_rate)/2};

            if (dedrifted_rfi) {
                const auto peak = this_component.index_max;
                this_component.rfi_counts[flag_values::low_spectral_kurtosis] =
                    dedrifted_rfi->low_spectral_kurtosis.scalarize<uint32_t>({peak.drift_index, peak.frequency_channel});
                this_component.rfi_counts[flag_values::high_spectral_kurtosis] =
                    dedrifted_rfi->high_spectral_kurtosis.scalarize<uint32_t>({peak.drift_index, peak.frequency_channel});
                this_component.rfi_counts[flag_values::sigma_clip] =
                    dedrifted_rfi->sigma_clip.scalarize<uint32_t>({peak.drift_index, peak.frequency_channel});
            }
            components.push_back(std::move(this_component));
        }
    };
    for (int64_t d = 0; d < visited_shape[0]; ++d) {
        for (int64_t start = 0; start < visited_shape[1]; start += tile) {
            // Skip only the seed scan. The flood fill can still cross into
            // adjacent tiles with power between half and full threshold.
            if (seed_tiles && !seed_tiles[d * tiles + start / tile]) continue;
            for (int64_t f = start; f < std::min(start + tile, visited_shape[1]); ++f)
                visit_seed({d, f});
        }
    }
    return components;
}

std::vector<protohit>
bliss::find_components_above_threshold_cpu(bland::ndarray                    doppler_spectrum,
                                            integrated_flags                 dedrifted_rfi,
                                            float                            noise_floor,
                                            std::vector<protohit_drift_info> noise_per_drift,
                                            float                            snr_threshold,
                                            int                              neighbor_l1_dist) {

    return components_cpu(doppler_spectrum, &dedrifted_rfi, noise_floor, noise_per_drift, snr_threshold, neighbor_l1_dist);
}

// The CPU reference rounds in double, divides each input by the smear
// width *before* accumulation, and divides by the full duration at edges.
// For negative slopes it also excludes start bins below -drift_channels_span.
using track_rate = frequency_drift_plane::drift_rate;

template<class Fn>
static void for_track(const track_rate& rate, int64_t steps, int64_t channels, Fn visit) {
    const bool reverse = rate.drift_rate_slope < 0;
    for (int64_t t = 0; t < steps; ++t) {
        const int64_t start = std::llround(rate.drift_rate_slope * t);
        for (int j = 0; j < rate.desmeared_bins; ++j) {
            const auto shift = start + (reverse ? -j : j);
            const int64_t first = reverse ? std::max<int64_t>(-int64_t(rate.drift_channels_span), -shift) : 0;
            const int64_t end = reverse ? channels : channels - shift;
            if (first < end) visit(t * channels + shift, first, end);
        }
    }
}

static void integrate_tiles(float* powers, const float* samples, int64_t steps, int64_t channels,
                            const std::vector<track_rate>& rates, uint8_t* seed_tiles,
                            const std::vector<protohit_drift_info>& noise, float floor, float threshold) {
    // One writer per output tile. Scale samples once for all tracks with
    // the same width instead of repeating the division at every position.

    int64_t reach = 0;
    for (const auto& rate : rates)
        reach = std::max<int64_t>(reach, std::abs(std::llround(rate.drift_rate_slope * (steps - 1))) +
                                         rate.desmeared_bins - 1);
    // Bound temporary storage even for very long scans and wide drift ranges.
    // Beyond 2 MiB per worker, divide at use sites like the reference.
    const bool cache = steps <= (512 * 1024) / std::min(channels, tile + 2 * reach);
    std::atomic<int64_t> next{0};
    auto run = [&]() {
        alignas(64) float sums[tile];
        for (;;) {
            const auto left = next.fetch_add(tile, std::memory_order_relaxed);
            if (left >= channels) return;
            const auto right = std::min(channels, left + tile);
            int width = 0;
            int64_t origin = 0, stride = 0;
            std::vector<float> scaled;
            for (size_t d = 0; d < rates.size(); ++d) {
                const auto& rate = rates[d];
                if (cache && rate.desmeared_bins != width) {
                    width = rate.desmeared_bins;
                    origin = std::max<int64_t>(0, left - reach);
                    stride = std::min(channels, right + reach) - origin;
                    scaled.resize(steps * stride);
                    for (int64_t t = 0; t < steps; ++t) {
                        auto* row = scaled.data() + t * stride;
                        auto* raw = samples + t * channels + origin;
                        for (int64_t j = 0; j < stride; ++j) row[j] = raw[j] / width;
                    }
                }
                std::fill_n(sums, right - left, 0.f);
                for_track(rate, steps, channels, [&](int64_t offset, int64_t first, int64_t end) {
                    const auto lo = std::max(first, left);
                    const auto hi = std::min(end, right);
                    if (lo >= hi) return;
                    const auto index = offset + lo;
                    auto* dst = sums + (lo - left);
                    if (cache) {
                        const auto* src = scaled.data() + (index / channels) * stride + (index % channels - origin);
                        for (int64_t j = 0; j < hi - lo; ++j) dst[j] += src[j];
                    } else {
                        for (int64_t j = 0; j < hi - lo; ++j)
                            dst[j] += samples[index + j] / rate.desmeared_bins;
                    }
                });
                auto* out = powers + d * channels + left;
                const float level = noise[d].integration_adjusted_noise;
                int above = 0;
                for (int64_t j = 0; j < right - left; ++j) {
                    out[j] = sums[j] / steps;
                    above |= (out[j] - floor) / level > threshold;
                }
                const int64_t tiles = (channels + tile - 1) / tile;
                seed_tiles[d * tiles + left / tile] = above;
            }
        }
    };
    auto workers = std::max(1u, std::thread::hardware_concurrency());
    if (const char* value = std::getenv("BLISS_CPU_THREADS")) {
        const long limit = std::strtol(value, nullptr, 10);
        if (limit > 0 && limit < workers) workers = limit;
    }
    std::vector<std::future<void>> pool;
    for (unsigned i = 1; i < workers && i * tile < channels; ++i)
        pool.emplace_back(std::async(std::launch::async, run));
    run();
    for (auto& task : pool) task.get();
}

std::vector<protohit>
bliss::search_components_cpu(bland::ndarray samples, bland::ndarray mask, const std::vector<track_rate>& rates,
                             float noise_floor, float noise_power, hit_search_options options) {
    const int64_t steps = samples.size(0), channels = samples.size(1);
    if (rates.empty() || !channels) return {};
    bland::ndarray powers({int64_t(rates.size()), channels}, samples.dtype(), samples.device());
    std::vector<protohit_drift_info> noise;
    noise.reserve(rates.size());
    for (const auto& rate : rates) {
        const float level = noise_power / std::sqrt(steps * rate.desmeared_bins);
        noise.push_back({level});
    }
    std::vector<uint8_t> seeds(rates.size() * ((channels + tile - 1) / tile));
    integrate_tiles(powers.data_ptr<float>(), samples.data_ptr<float>(), steps, channels, rates,
                    seeds.data(), noise, noise_floor, options.snr_threshold);
    if (std::find(seeds.begin(), seeds.end(), 1) == seeds.end()) return {};
    auto peaks = components_cpu(powers, nullptr, noise_floor, noise, options.snr_threshold,
                                options.neighbor_l1_dist, seeds.data());
    const auto* bits = mask.data_ptr<uint8_t>();
    for (auto& h : peaks) {
        const auto f = h.index_max.frequency_channel;
        uint32_t low = 0, high = 0, clipped = 0;
        for_track(rates[h.index_max.drift_index], steps, channels, [&](int64_t offset, int64_t first, int64_t end) {
            if (f < first || f >= end) return;
            const auto b = bits[offset + f];
            low += (b & flag_values::low_spectral_kurtosis) != 0;
            high += (b & flag_values::high_spectral_kurtosis) != 0;
            clipped += (b & flag_values::sigma_clip) != 0;
        });
        h.rfi_counts[flag_values::low_spectral_kurtosis] = low;
        h.rfi_counts[flag_values::high_spectral_kurtosis] = high;
        h.rfi_counts[flag_values::sigma_clip] = clipped;
    }
    return peaks;
}
