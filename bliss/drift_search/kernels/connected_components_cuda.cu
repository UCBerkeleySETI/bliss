#include "connected_components_cuda.cuh"

#include <algorithm>
#include <memory>
#include <cmath>
#include <climits>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <fmt/format.h>
#include <fmt/core.h>
#include <fmt/ranges.h>

using namespace bliss;

// Reserve labels 0..7 for non-peak states throughout the device pipeline.
constexpr int first_peak = 8;


__global__ void initialize_components_kernel(float* doppler_spectrum_data,
    uint32_t *g_labels,
    protohit_drift_info* noise_per_drift,
    int32_t number_drifts, int32_t number_channels,
    float noise_floor,
    float snr_threshold,
    int neighbor_l1_dist,
    device_protohit* protohits,
    int* number_protohits,
    int n_max_protohits, int peak_capacity, int* active, int active_capacity) {

    // Strategy:
    // 1) grid-strided loop to visit each pixel. For each pixel:
    //   1a) if below threshold: leave 0
    //   1b) if above threshold: look at neighborhood SNRs
    //   If this is the neighborhood max, then grab a new unique id and fill in protohit details
    //   If this is not the neighborhood max, set to a fake label id that is based on the linear index of neighborhood max


    // g_visited possible values after this routine:
    // 0: below threshold
    // >=8 && < n_max_protohits: local maxima
    // > n_max_protohits: non-maximum but points to index of the max of this neighborhood

    auto work_id = blockDim.x * blockIdx.x + threadIdx.x;
    auto increment_size = blockDim.x * gridDim.x;
    auto numel = number_drifts * number_channels;
    for (int n = work_id; n < numel; n += increment_size) {
        auto candidate_frequency_channel = n % number_channels;
        auto candidate_drift_index = n / number_channels;

        auto candidate_linear_index = candidate_drift_index * number_channels + candidate_frequency_channel;
        auto candidate_val = doppler_spectrum_data[candidate_linear_index];
        auto noise_at_candidate_drift = noise_per_drift[candidate_drift_index].integration_adjusted_noise;
        auto candidate_snr = (candidate_val - noise_floor) / noise_at_candidate_drift;
        auto neighborhood_max_snr = candidate_snr;
        auto neighborhood_max_index = candidate_linear_index;
        if (candidate_snr > snr_threshold/2) {
            // The original traversal discards a candidate as soon as any
            // neighbor falls out of band. Its innermost loop is half-open,
            // so the drift bounds are asymmetric. At +/-radius in frequency
            // there are no drift offsets to check.
            if (candidate_frequency_channel < neighbor_l1_dist - 1 ||
                candidate_frequency_channel > number_channels - neighbor_l1_dist ||
                candidate_drift_index < neighbor_l1_dist ||
                candidate_drift_index > number_drifts - neighbor_l1_dist) continue;

            // Keep a compact work list, falling back to the full plane if it fills.
            const int slot = atomicAdd(number_protohits + 1, 1);
            if (slot < active_capacity) active[slot] = n;
            bool is_neighborhood_max = true;
            for (int df = 1 - neighbor_l1_dist; df < neighbor_l1_dist; ++df) {
                const int radius = neighbor_l1_dist - abs(df);
                for (int dd = -radius; dd < radius; ++dd) {
                    const int row = candidate_drift_index + dd;
                    const int index = row * number_channels + candidate_frequency_channel + df;
                    const auto neighbor_snr = (doppler_spectrum_data[index] - noise_floor) /
                                              noise_per_drift[row].integration_adjusted_noise;
                    if (neighbor_snr > neighborhood_max_snr) {
                        is_neighborhood_max = false;
                        neighborhood_max_snr = neighbor_snr;
                        neighborhood_max_index = index;
                    }
                }
            }
            if (is_neighborhood_max) {
                if (candidate_snr > snr_threshold) {
                    // Get a unique label id and fill in details

                    auto protohit_index = atomicAdd(number_protohits, 1);
                    if (protohit_index >= peak_capacity) continue;
                    protohits[protohit_index].index_max = {.drift_index=candidate_drift_index, .frequency_channel=candidate_frequency_channel};
                    protohits[protohit_index].snr = candidate_snr;
                    protohits[protohit_index].max_integration = candidate_val;
                    protohits[protohit_index].desmeared_noise = noise_at_candidate_drift;
                    protohits[protohit_index].invalidated_by = 0;

                    g_labels[candidate_linear_index] = protohit_index;
                } else {
                    // Nothing needs to happen here, but this could happen because
                    // this pixel is the center and above snr_threshold/2
                }
            } else {
                // Assign to a unique label id that doesn't get metadata, but is based on neighborhood max value
                g_labels[candidate_linear_index] = n_max_protohits + neighborhood_max_index;
            }
        }

    }
}

__device__ int find_root(uint32_t *g_labels,
    int linear_index,
    int first_nonroot_label) {

    auto component = g_labels[linear_index];
    // Keep climbing to subsequently higher maxima until reaching a local maxima which is the root of this graph
    while (component > first_nonroot_label) {
        auto node_address = component - first_nonroot_label;
        component = g_labels[node_address];
    }
    return component;
}


__global__ void resolve_labels(uint32_t *g_labels,
    int32_t number_drifts, int32_t number_channels,
    int neighbor_l1_dist,
    device_protohit* protohits,
    int* number_protohits,
    int first_nonroot_label, const int* active, int work_items) {

    auto work_id = blockDim.x * blockIdx.x + threadIdx.x;
    auto increment_size = blockDim.x * gridDim.x;
    for (int i = work_id; i < work_items; i += increment_size) {
        const int n = active ? active[i] : i;

        // For each pixel, hill climb to find the root node (which is a legitimate local_maxima)
        auto candidate_frequency_channel = n % number_channels;
        auto candidate_drift_index = n / number_channels;

        auto linear_index = candidate_drift_index * number_channels + candidate_frequency_channel;
        auto protohit_id = g_labels[linear_index];

        if (protohit_id >= 8) {
            if (protohit_id > first_nonroot_label) {
                auto root = find_root(g_labels, linear_index, first_nonroot_label);
                if (root < first_nonroot_label) {
                    g_labels[linear_index] = root;
                } else {
                    // If our snr was above snr_threshold/2 but below snr and we couldn't connect
                    // to a valid protohit, womp womp-- not part of a hit
                    g_labels[linear_index] = 0;
                }
            }
        }
    }
}

__global__ void merge_labels(
    uint32_t *g_labels,
    int32_t number_drifts, int32_t number_channels,
    int neighbor_l1_dist,
    device_protohit* protohits,
    int* number_protohits, const int* active, int work_items) {
    // Every node points to a valid protohit, now make every node that is not a component max point
    // towards component max

    // Grid-stride loop to invalidate our neighbor in favor of a component in our neighborhood with higher SNR
    auto work_id = blockDim.x * blockIdx.x + threadIdx.x;
    auto increment_size = blockDim.x * gridDim.x;
    for (int i = work_id; i < work_items; i += increment_size) {
        const int n = active ? active[i] : i;
        auto candidate_frequency_channel = n % number_channels;
        auto candidate_drift_index = n / number_channels;

        auto center_linear_index = candidate_drift_index * number_channels + candidate_frequency_channel;
        auto protohit_id = g_labels[center_linear_index];

        if (protohit_id >= 8) {
            auto pixel_root = protohit_id;
            // Chase to the current root
            while (protohits[pixel_root].invalidated_by != 0) {
                pixel_root = protohits[pixel_root].invalidated_by;
            }

            auto central_coord = freq_drift_coord{.drift_index=candidate_drift_index, .frequency_channel=candidate_frequency_channel};
            // Look in our neighborhood for the protohit_id with the highest snr, and track its id
            for (int freq_neighbor_offset=-neighbor_l1_dist; freq_neighbor_offset < neighbor_l1_dist; ++freq_neighbor_offset) {
                auto neighbor_coord_freq = central_coord;
                neighbor_coord_freq.frequency_channel += freq_neighbor_offset;
                if (neighbor_coord_freq.frequency_channel < 0 || neighbor_coord_freq.frequency_channel >= number_channels) {
                    // a neighbor is out of bounds, don't pay attention to this (shouldn't even get here)
                    break;
                }
                for (int drift_neighbor_offset=-neighbor_l1_dist + abs(freq_neighbor_offset); drift_neighbor_offset < neighbor_l1_dist-abs(freq_neighbor_offset); ++drift_neighbor_offset) {
                    auto neighbor_coord_drift = neighbor_coord_freq;
                    neighbor_coord_drift.drift_index += drift_neighbor_offset;

                    if (neighbor_coord_drift.drift_index < 0 || neighbor_coord_drift.drift_index >= number_drifts) {
                        // a neighbor is out of bounds, don't pay attention to this (shouldn't even get here)
                        break;
                    }

                    auto neighbor_linear_index = neighbor_coord_drift.drift_index * number_channels + neighbor_coord_drift.frequency_channel;
                    auto neighbor_id = g_labels[neighbor_linear_index];

                    if (neighbor_id >= 8) {
                        // Go to the neighbor's root
                        auto neighbor_root = neighbor_id;

                        int old = 0;
                        int merged_root = pixel_root;

                        do {
                            // Find the root of our pixel and the neighbor
                            while (protohits[pixel_root].invalidated_by != 0) {
                                pixel_root = protohits[pixel_root].invalidated_by;
                            }
                            while (protohits[neighbor_root].invalidated_by != 0) {
                                neighbor_root = protohits[neighbor_root].invalidated_by;
                            }
                            if (pixel_root == neighbor_root) {
                                break;
                            }

                            // Between the two roots, find the one with better SNR and merge the other to this graph
                            int to_invalidate = pixel_root;
                            if (protohits[pixel_root].snr > protohits[neighbor_root].snr) {
                                to_invalidate = neighbor_root;
                                merged_root = pixel_root;
                            } else if (protohits[neighbor_root].snr > protohits[pixel_root].snr) {
                                to_invalidate = pixel_root;
                                merged_root = neighbor_root;
                            } else {
                                // the equality condition very rarely can hit. This is known to be possible only at coarse channel
                                // boundaries with a DC tone right on the edge that crosses above SNR threshold. In this case,
                                // they should both eventually be invalidated by a closer to DC tone that captures more of the
                                // signal energy, just merge with a consistent rule: prefer lower linear index
                                auto neighbor_root_index = protohits[neighbor_root].index_max;
                                auto pixel_root_index = protohits[pixel_root].index_max;
                                if (neighbor_root_index.drift_index * number_channels + neighbor_root_index.frequency_channel < pixel_root_index.drift_index * number_channels + pixel_root_index.frequency_channel) {
                                    to_invalidate = pixel_root;
                                    merged_root = neighbor_root;
                                } else {
                                    to_invalidate = neighbor_root;
                                    merged_root = pixel_root;
                                }
                            }

                            // Try the (atomic) swap. The current invalidated_field must be 0
                            old = atomicCAS(
                                &(protohits[to_invalidate].invalidated_by),
                                0,
                                merged_root
                            );

                            // TODO: path compression

                        } while (old != 0);

                    }
                }
            }

        }
    }
}

using track_rate = frequency_drift_plane::drift_rate;

// Only the winning peaks need mask counts in the hit-only pipeline. This
// descriptor refers either to full count planes or to the original mask.
struct peak_flags {
    const uint32_t *low, *high, *clip;
    const uint8_t *mask;
    const track_rate *rates;
    int steps;

    __device__ void read(device_protohit& peak, int row, int channel, int channels) const {
        if (!mask) {
            const int64_t index = int64_t(row) * channels + channel;
            peak.low_sk_count = low[index];
            peak.high_sk_count = high[index];
            peak.sigma_clip_count = clip[index];
            return;
        }
        const auto slope = rates[row].drift_rate_slope;
        const int step = slope >= 0 ? 1 : -1;
        uint32_t lo = 0, hi = 0, clipped = 0;
        for (int t = 0; t < steps; ++t) {
            const int64_t start = channel + lroundf(slope * t);
            if (start < 0 || start >= channels) break;
            const int n = min(rates[row].desmeared_bins, int(step > 0 ? channels - start : start + 1));
            for (int j = 0; j < n; ++j) {
                auto bits = mask[int64_t(t) * channels + start + j * step];
                lo += (bits & flag_values::low_spectral_kurtosis) != 0;
                hi += (bits & flag_values::high_spectral_kurtosis) != 0;
                clipped += (bits & flag_values::sigma_clip) != 0;
            }
        }
        peak.low_sk_count = lo;
        peak.high_sk_count = hi;
        peak.sigma_clip_count = clipped;
    }
};

__global__ void collect_protohit_md_kernel(
    peak_flags flags,
    uint32_t *g_labels,
    int32_t number_drifts, int32_t number_channels,
    device_protohit* protohits,
    int* number_protohits) {

    auto work_id = blockDim.x * blockIdx.x + threadIdx.x;
    auto increment_size = blockDim.x * gridDim.x;

    for (int protohit_index = first_peak + work_id; protohit_index < *number_protohits; protohit_index += increment_size) {
        auto this_protohit = protohits[protohit_index];
        if (this_protohit.invalidated_by == 0) {
            auto index_max = this_protohit.index_max;

            auto drift_index = index_max.drift_index;
            auto frequency_channel = index_max.frequency_channel;


            int lower_freq_edge_index = frequency_channel;
            bool still_above_snr_2 = true;
            while (still_above_snr_2 && lower_freq_edge_index > 0) {
                lower_freq_edge_index -= 1;
                auto linear_index = drift_index * number_channels + lower_freq_edge_index;
                still_above_snr_2 = g_labels[linear_index] > 1;
            }

            int upper_freq_edge_index = frequency_channel;
            still_above_snr_2 = true;
            while (still_above_snr_2 && upper_freq_edge_index < number_channels - 1) {
                upper_freq_edge_index += 1;
                auto linear_index = drift_index * number_channels + upper_freq_edge_index;
                still_above_snr_2 = g_labels[linear_index] > 1;
            }

            flags.read(this_protohit, drift_index, frequency_channel, number_channels);
            this_protohit.binwidth = upper_freq_edge_index - lower_freq_edge_index;
            this_protohit.index_center = {.drift_index=drift_index, .frequency_channel=(lower_freq_edge_index + upper_freq_edge_index)/2};

            protohits[protohit_index] = this_protohit;
        }
    }
}


template <typename T>
thrust::device_vector<T> safe_device_vector(int64_t size) {
    try {
        return thrust::device_vector<T>(size);
    }
    catch (thrust::system::detail::bad_alloc &e) {
        fmt::print("ERROR: while allocating safe vector: {}\n", e.what());
        throw std::runtime_error("GPU Memory allocation failed while running find_components");
    }
}
template <typename T, typename It>
thrust::device_vector<T> safe_device_vector(It begin_alloc, It end_alloc) {
    try {
        return thrust::device_vector<T>(begin_alloc, end_alloc);
    }
    catch (thrust::system::detail::bad_alloc &e) {
        fmt::print("ERROR: while allocating safe vector: {}\n", e.what());
        throw std::runtime_error("GPU Memory allocation failed while running find_components");
    }
}

static std::vector<protohit> components(bland::ndarray doppler_spectrum, peak_flags flags,
                                        float noise_floor, const std::vector<protohit_drift_info>& noise_per_drift,
                                        float snr_threshold, int neighbor_l1_dist) {
    auto doppler_spectrum_data    = doppler_spectrum.data_ptr<float>();
    auto doppler_spectrum_shape  = doppler_spectrum.shape();

    int32_t number_drifts = doppler_spectrum_shape[0];
    int32_t number_channels = doppler_spectrum_shape[1];

    auto numel = doppler_spectrum.numel();
    if (numel == 0) return {};
    if (numel > INT_MAX - 4096 * 64 || neighbor_l1_dist < 1 || neighbor_l1_dist > 46340)
        throw std::invalid_argument("Unsupported component grid size or neighbor distance");

    auto dev_noise_per_drift = safe_device_vector<protohit_drift_info>(noise_per_drift.begin(), noise_per_drift.end());
    // Label IDs must be independent of the size of the speculative buffer.
    const int first_noncore_label = std::max(first_peak + 1, int(numel / (neighbor_l1_dist * neighbor_l1_dist)));
    auto dev_protohits = safe_device_vector<device_protohit>(std::min(first_noncore_label, 4096));
    const int active_capacity = std::min<int64_t>(numel, 262144);
    auto indices = safe_device_vector<int>(active_capacity);
    auto counters = safe_device_vector<int>(2);
    auto m_num_maxima = thrust::raw_pointer_cast(counters.data());
    auto active = thrust::raw_pointer_cast(indices.data());
    auto checked = [](cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    uint32_t* g_labels;
    const size_t label_bytes = sizeof(uint32_t) * numel;
    checked(cudaMalloc(&g_labels, label_bytes));
    std::unique_ptr<uint32_t, decltype(&cudaFree)> labels(g_labels, cudaFree);

    int number_blocks = 4096;
    int block_size = 64;
    int counts[2];
    for (;;) {
        counts[0] = first_peak;
        counts[1] = 0;
        checked(cudaMemcpy(m_num_maxima, counts, sizeof(counts), cudaMemcpyHostToDevice));
        checked(cudaMemset(g_labels, 0, label_bytes));
        initialize_components_kernel<<<number_blocks, block_size>>>(
            doppler_spectrum_data, g_labels,
            thrust::raw_pointer_cast(dev_noise_per_drift.data()),
            number_drifts, number_channels, noise_floor, snr_threshold,
            neighbor_l1_dist, thrust::raw_pointer_cast(dev_protohits.data()),
            m_num_maxima, first_noncore_label, int(dev_protohits.size()), active, active_capacity);
        checked(cudaGetLastError());
        checked(cudaMemcpy(counts, m_num_maxima, sizeof(counts), cudaMemcpyDeviceToHost));
        if (counts[0] <= int(dev_protohits.size())) break;
        if (counts[0] > first_noncore_label)
            throw std::runtime_error("Peak count exceeds available label IDs");
        // The first pass counted all peaks even if they did not fit. Retry
        // with sufficient space before any labels are resolved or exported.
        dev_protohits.resize(counts[0]);
    }
    if (counts[0] == first_peak) return {};
    if (counts[1] > active_capacity) active = nullptr;
    const int work_items = active ? counts[1] : int(numel);
    number_blocks = std::min(number_blocks, (work_items - 1) / block_size + 1);

    // Step 2: Resolve
    // Each pixel with a protohit id looks at its neighborhood to see if a better protohit (higher SNR) is neighboring it, which invalidates
    // this protohit by the neighboring protohit with better SNR. Use AtomicCAS to swap invalidated_by if our SNR is higher than the current
    // invalidated_by SNR-- that might also require us to invalidate the old node by us as well
    // At the end of this, there should be a fixed number of "valid" protohits that is deterministic but with non-deterministic ids
    resolve_labels<<<number_blocks, block_size>>>(
        g_labels,
        number_drifts, number_channels,
        neighbor_l1_dist,
        thrust::raw_pointer_cast(dev_protohits.data()),
        m_num_maxima,
        first_noncore_label, active, work_items
    );
    checked(cudaGetLastError());

    // Step 3: Analysis
    // For each pixel, follow the chain of "invalidated by" kernels to update all labels
    merge_labels<<<number_blocks, block_size>>>(
        g_labels,
        number_drifts, number_channels,
        neighbor_l1_dist,
        thrust::raw_pointer_cast(dev_protohits.data()),
        m_num_maxima, active, work_items
    );
    checked(cudaGetLastError());

    // Leave the reserved prefix in place. Erasing it moves the whole
    // worst-case allocation even when only a few candidates survived.
    collect_protohit_md_kernel<<<1, 512>>>(
        flags,
        g_labels,
        number_drifts, number_channels,
        thrust::raw_pointer_cast(dev_protohits.data()),
        m_num_maxima
    );
    checked(cudaGetLastError());
    checked(cudaDeviceSynchronize());

    thrust::host_vector<device_protohit> host_protohits(dev_protohits.begin() + first_peak,
                                                      dev_protohits.begin() + counts[0]);


    std::vector<protohit> export_protohits;
    export_protohits.reserve(host_protohits.size());
    for (auto &simple_hit : host_protohits) {
        if (simple_hit.invalidated_by == 0) {
            auto new_protohit = protohit();
            new_protohit.index_max = simple_hit.index_max;
            new_protohit.index_center = simple_hit.index_center;
            new_protohit.snr = simple_hit.snr;
            new_protohit.max_integration = simple_hit.max_integration;
            new_protohit.desmeared_noise = simple_hit.desmeared_noise;
            new_protohit.binwidth = simple_hit.binwidth;
            new_protohit.rfi_counts = {{
                {flag_values::low_spectral_kurtosis, simple_hit.low_sk_count},
                {flag_values::high_spectral_kurtosis, simple_hit.high_sk_count},
                {flag_values::sigma_clip, simple_hit.sigma_clip_count},
                {flag_values::filter_rolloff, 0}
            }};

            export_protohits.push_back(new_protohit);
        }
    }

    return export_protohits;
}

std::vector<protohit>
bliss::find_components_above_threshold_cuda(bland::ndarray                   doppler_spectrum,
                                            integrated_flags                 dedrifted_rfi,
                                            float                            noise_floor,
                                            std::vector<protohit_drift_info> noise_per_drift,
                                            float                            snr_threshold,
                                            int                              neighbor_l1_dist) {

    peak_flags flags{dedrifted_rfi.low_spectral_kurtosis.data_ptr<uint32_t>(),
                     dedrifted_rfi.high_spectral_kurtosis.data_ptr<uint32_t>(),
                     dedrifted_rfi.sigma_clip.data_ptr<uint32_t>(), nullptr, nullptr, 0};
    return components(doppler_spectrum, flags, noise_floor, noise_per_drift, snr_threshold, neighbor_l1_dist);
}

// Compute each power in exactly the original temporal and desmearing
// order. Adjacent tracks shift a shared window by one sample per bin.
constexpr int power_tracks = 12;
__global__ void integrate_power(float* output, const float* samples, int steps,
                                int channels, const track_rate* rates) {
    const int d = blockIdx.x;
    const auto slope = rates[d].drift_rate_slope;
    const int width = rates[d].desmeared_bins;
    const int step = slope >= 0 ? 1 : -1;
    const int64_t reach = llabs(lroundf(slope * (steps - 1))) + width - 1;
    const int group = width <= 2 ? 1 : power_tracks;
    for (int64_t f = int64_t(group) * (blockIdx.y * blockDim.x + threadIdx.x);
         f < channels; f += int64_t(group) * gridDim.y * blockDim.x) {
        if (group == power_tracks && f + group <= channels &&
            (step > 0 ? f + group + reach <= channels : f >= reach)) {
            const int origin = f + (step < 0 ? power_tracks - 1 : 0);
            float sum[power_tracks] = {};
            for (int t = 0; t < steps; ++t) {
                const int64_t offset = int64_t(t) * channels + origin + lroundf(slope * t);
                float values[power_tracks];
                #pragma unroll
                for (int k = 0; k < power_tracks - 1; ++k)
                    values[k] = samples[offset + k * step];
                #pragma unroll 4
                for (int j = 0; j < width; ++j) {
                    values[power_tracks - 1] = samples[offset + (j + power_tracks - 1) * step];
                    #pragma unroll
                    for (int k = 0; k < power_tracks; ++k) sum[k] += values[k];
                    #pragma unroll
                    for (int k = 0; k < power_tracks - 1; ++k) values[k] = values[k + 1];
                }
            }
            #pragma unroll
            for (int k = 0; k < power_tracks; ++k)
                output[int64_t(d) * channels + origin + k * step] = sum[k] / (width * steps);
        } else {
            for (int64_t c = f; c < min(f + group, int64_t(channels)); ++c) {
                float sum = 0;
                int count = 0;
                for (int t = 0; t < steps; ++t) {
                    const int64_t start = c + lroundf(slope * t);
                    if (start < 0 || start >= channels) break;
                    const int n = min(width, int(step > 0 ? channels - start : start + 1));
                    count += n;
                    for (int j = 0; j < n; ++j)
                        sum += samples[int64_t(t) * channels + start + j * step];
                }
                output[int64_t(d) * channels + c] = count ? sum / count : 0;
            }
        }
    }
}

std::vector<protohit>
bliss::search_components_cuda(bland::ndarray samples, bland::ndarray mask,
                              const std::vector<track_rate>& rates, float noise_floor,
                              float noise_power, hit_search_options options) {
    const int64_t steps = samples.size(0);
    const int64_t channels = samples.size(1);
    const int64_t drifts = rates.size();
    if (!channels || !drifts) return {};
    if (steps < 1 || steps > INT_MAX || drifts > (INT_MAX - 4096 * 64) / channels ||
        samples.dtype() != bland::ndarray::datatype::float32 ||
        mask.dtype() != bland::ndarray::datatype::uint8 || samples.shape() != mask.shape())
        throw std::invalid_argument("Unsupported CUDA search dimensions or data types");

    std::vector<protohit_drift_info> noise;
    noise.reserve(drifts);
    for (const auto& rate : rates) {
        float level = noise_power / std::sqrt(steps * rate.desmeared_bins);
        noise.push_back({level});
    }
    auto tracks = safe_device_vector<track_rate>(rates.begin(), rates.end());
    const auto ptr = thrust::raw_pointer_cast(tracks.data());
    bland::ndarray powers({drifts, channels}, samples.dtype(), samples.device());
    const int tile = 256 * power_tracks;
    dim3 grid(drifts, std::min<int64_t>((channels + tile - 1) / tile, 65535));
    integrate_power<<<grid, 256>>>(powers.data_ptr<float>(), samples.data_ptr<float>(), steps, channels, ptr);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    peak_flags flags{nullptr, nullptr, nullptr, mask.data_ptr<uint8_t>(), ptr, int(steps)};
    return components(powers, flags, noise_floor, noise, options.snr_threshold, options.neighbor_l1_dist);
}
