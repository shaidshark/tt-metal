// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tt-metalium/distributed.hpp>
#include <utility>
#include <vector>

#include "autograd/auto_context.hpp"
#include "autograd/tensor.hpp"
#include "core/tt_tensor_utils.hpp"
#include "models/llama.hpp"
#include "ops/losses.hpp"
#include "optimizers/adamw.hpp"
#include "utils/memory_utils.hpp"

namespace {

struct SweepConfig {
    std::vector<uint32_t> batch_sizes = {4, 16, 32, 64};
    uint32_t num_warmup = 2;
    uint32_t num_measure = 5;
    uint32_t sequence_length = 256;
    // 0 means: use model.num_blocks from selected preset.
    uint32_t stacked_blocks = 0;
    std::vector<std::string> model_filter;
};

struct ModelShape {
    std::string name;
    uint32_t num_blocks;
    uint32_t embedding_dim;
    uint32_t hidden_dim;
    uint32_t num_heads;
    uint32_t num_groups;
    ttml::models::llama::WeightTyingType weight_tying;
};

struct RunResult {
    std::vector<double> step_times;
    double dram_peak_mb = 0.0;
};

class ScopedPolyNormBackwardModeEnv {
public:
    explicit ScopedPolyNormBackwardModeEnv(const char* mode) {
        constexpr const char* kEnvName = "TTML_POLYNORM_BW_MODE";
        const char* previous = std::getenv(kEnvName);
        if (previous != nullptr) {
            previous_value_ = std::string(previous);
        }
        if (mode == nullptr) {
            unsetenv(kEnvName);
        } else {
            setenv(kEnvName, mode, /*overwrite=*/1);
        }
    }

    ~ScopedPolyNormBackwardModeEnv() {
        constexpr const char* kEnvName = "TTML_POLYNORM_BW_MODE";
        if (previous_value_.empty()) {
            unsetenv(kEnvName);
        } else {
            setenv(kEnvName, previous_value_.c_str(), /*overwrite=*/1);
        }
    }

private:
    std::string previous_value_;
};

class ScopedPolyNormForwardModeEnv {
public:
    explicit ScopedPolyNormForwardModeEnv(const char* mode) {
        constexpr const char* kEnvName = "TTML_POLYNORM_FW_MODE";
        const char* previous = std::getenv(kEnvName);
        if (previous != nullptr) {
            previous_value_ = std::string(previous);
        }
        if (mode == nullptr) {
            unsetenv(kEnvName);
        } else {
            setenv(kEnvName, mode, /*overwrite=*/1);
        }
    }

    ~ScopedPolyNormForwardModeEnv() {
        constexpr const char* kEnvName = "TTML_POLYNORM_FW_MODE";
        if (previous_value_.empty()) {
            unsetenv(kEnvName);
        } else {
            setenv(kEnvName, previous_value_.c_str(), /*overwrite=*/1);
        }
    }

private:
    std::string previous_value_;
};

const std::vector<ModelShape>& all_models() {
    static const std::vector<ModelShape> models = {
        // Match reduced block counts as used in the SwiGLU benchmark.
        {"nanollama3", 6, 384, 1024, 6, 3, ttml::models::llama::WeightTyingType::Enabled},
        {"tinyllama", 4, 2048, 5632, 32, 4, ttml::models::llama::WeightTyingType::Disabled},
        {"llama1b", 4, 2048, 8192, 32, 8, ttml::models::llama::WeightTyingType::Enabled},
    };
    return models;
}

double avg(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

double pct(double fused, double baseline) {
    if (baseline == 0.0) {
        return 0.0;
    }
    return (fused - baseline) / baseline * 100.0;
}

std::vector<uint32_t> parse_u32_csv(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            continue;
        }
        out.push_back(static_cast<uint32_t>(std::stoul(token)));
    }
    return out;
}

std::vector<std::string> parse_string_csv(const std::string& csv) {
    std::vector<std::string> out;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            continue;
        }
        out.push_back(token);
    }
    return out;
}

bool model_is_enabled(const SweepConfig& cfg, const std::string& name) {
    if (cfg.model_filter.empty()) {
        return true;
    }
    return std::find(cfg.model_filter.begin(), cfg.model_filter.end(), name) != cfg.model_filter.end();
}

std::vector<uint32_t> make_random_tokens(size_t count, uint32_t vocab_size, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> dist(0U, vocab_size - 1U);
    std::vector<uint32_t> values(count);
    std::generate(values.begin(), values.end(), [&]() { return dist(gen); });
    return values;
}

RunResult run_single_mode(
    const ModelShape& shape,
    const SweepConfig& cfg,
    uint32_t batch_size,
    const char* fw_mode,
    const char* bw_mode,
    const tt::tt_metal::distributed::MeshShape& mesh) {
    ttml::autograd::ctx().open_device(mesh);
    auto* const device = &ttml::autograd::ctx().get_device();
    device->clear_program_cache();
    ScopedPolyNormForwardModeEnv fw_mode_guard(fw_mode);
    ScopedPolyNormBackwardModeEnv bw_mode_guard(bw_mode);

    const uint32_t num_blocks = (cfg.stacked_blocks == 0U) ? shape.num_blocks : cfg.stacked_blocks;
    constexpr uint32_t kSyntheticVocabSize = 96U;
    ttml::models::llama::LlamaConfig model_cfg{
        .num_heads = shape.num_heads,
        .num_groups = shape.num_groups,
        .embedding_dim = shape.embedding_dim,
        .intermediate_dim = shape.hidden_dim,
        .dropout_prob = 0.0F,
        .theta = 10000.0F,
        .num_blocks = num_blocks,
        .vocab_size = kSyntheticVocabSize,
        .max_sequence_length = cfg.sequence_length,
        .runner_type = ttml::models::llama::RunnerType::Default,
        .weight_tying = shape.weight_tying,
    };

    auto optimizer_cfg = ttml::optimizers::AdamWConfig{};
    optimizer_cfg.lr = 3e-4F;
    optimizer_cfg.weight_decay = 1e-2F;

    constexpr uint32_t kFeaturesSeedBase = 2026U;
    constexpr uint32_t kTargetsSeedBase = 3039U;
    const size_t token_count = static_cast<size_t>(batch_size) * cfg.sequence_length;
    const auto features_host =
        make_random_tokens(token_count, model_cfg.vocab_size, kFeaturesSeedBase + batch_size + num_blocks);
    const auto targets_host =
        make_random_tokens(token_count, model_cfg.vocab_size, kTargetsSeedBase + batch_size + num_blocks);
    const ttnn::Shape features_shape({batch_size, 1, 1, cfg.sequence_length});
    const ttnn::Shape targets_shape({batch_size, cfg.sequence_length});

    auto model = ttml::models::llama::create(model_cfg);
    auto optimizer = std::make_shared<ttml::optimizers::AdamW>(model->parameters(), optimizer_cfg);

    const auto make_batch = [&]() {
        auto* const dev = &ttml::autograd::ctx().get_device();
        const auto features = ttml::autograd::create_tensor(ttml::core::from_vector<uint32_t, ttnn::DataType::UINT32>(
            features_host, features_shape, dev, ttnn::Layout::ROW_MAJOR));
        const auto targets = ttml::autograd::create_tensor(ttml::core::from_vector<uint32_t, ttnn::DataType::UINT32>(
            targets_host, targets_shape, dev, ttnn::Layout::ROW_MAJOR));
        return std::pair{features, targets};
    };

    const auto run_step = [&]() -> double {
        auto [features, targets] = make_batch();
        auto* const dev = &ttml::autograd::ctx().get_device();
        const auto t0 = std::chrono::high_resolution_clock::now();
        optimizer->zero_grad();
        auto logits = (*model)(features, std::nullopt);
        auto loss = ttml::ops::cross_entropy_loss(logits, targets);
        loss->backward();
        optimizer->step();
        tt::tt_metal::distributed::Synchronize(dev, std::nullopt);
        const auto t1 = std::chrono::high_resolution_clock::now();
        ttml::autograd::ctx().reset_graph();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    RunResult result{};
    const uint32_t max_steps = cfg.num_warmup + cfg.num_measure;
    for (uint32_t step = 0; step < max_steps; ++step) {
        const bool is_measured = step >= cfg.num_warmup;
        const double step_ms = run_step();
        if (is_measured) {
            result.step_times.push_back(step_ms);
        }
    }

    {
        auto memory_guard = ttml::utils::MemoryUsageTracker::begin_capture();
        (void)run_step();
        ttml::utils::MemoryUsageTracker::snapshot("STEP_CAPTURE");
        const auto dram_usage = ttml::utils::MemoryUsageTracker::get_dram_usage("STEP_CAPTURE");
        constexpr double kBytesPerMb = 1024.0 * 1024.0;
        result.dram_peak_mb = static_cast<double>(dram_usage.peak) / kBytesPerMb;
    }

    optimizer.reset();
    model.reset();
    ttml::autograd::ctx().reset_graph();
    tt::tt_metal::distributed::Synchronize(device, std::nullopt);
    ttml::autograd::ctx().close_device();

    return result;
}

struct RowSummary {
    std::string model;
    uint32_t batch = 0;
    double fw_on_bw_off_time_pct = 0.0;
    double fw_on_bw_off_dram_pct = 0.0;
    double fw_off_bw_on_time_pct = 0.0;
    double fw_off_bw_on_dram_pct = 0.0;
    double fw_on_bw_on_time_pct = 0.0;
    double fw_on_bw_on_dram_pct = 0.0;
};

void print_table(const std::vector<RowSummary>& rows) {
    fmt::print("\n");
    fmt::print(
        "| Model      | Batch | Time Δ (FWD ON, BW OFF) | DRAM Δ (FWD ON, BW OFF) | Time Δ (FWD OFF, BW ON) | "
        "DRAM Δ (FWD OFF, BW ON) | Time Δ (FWD ON, BW ON) | DRAM Δ (FWD ON, BW ON) |\n");
    fmt::print(
        "|------------|-------|-------------------------|-------------------------|-------------------------|"
        "-------------------------|------------------------|------------------------|\n");
    for (const auto& row : rows) {
        fmt::print(
            "| {:<10} | {:>5} | {:>+23.2f}% | {:>+23.2f}% | {:>+23.2f}% | {:>+23.2f}% | {:>+22.2f}% | {:>+22.2f}% |\n",
            row.model,
            row.batch,
            row.fw_on_bw_off_time_pct,
            row.fw_on_bw_off_dram_pct,
            row.fw_off_bw_on_time_pct,
            row.fw_off_bw_on_dram_pct,
            row.fw_on_bw_on_time_pct,
            row.fw_on_bw_on_dram_pct);
    }
}

}  // namespace

int main() {
    try {
        SweepConfig sweep_cfg{};
        if (const char* env_blocks = std::getenv("TTML_POLYNORM_BENCH_STACKED_BLOCKS")) {
            const int parsed = std::atoi(env_blocks);
            if (parsed > 0) {
                sweep_cfg.stacked_blocks = static_cast<uint32_t>(parsed);
            }
        }
        if (const char* env_warmup = std::getenv("TTML_POLYNORM_BENCH_WARMUP")) {
            sweep_cfg.num_warmup = static_cast<uint32_t>(std::stoul(env_warmup));
        }
        if (const char* env_measure = std::getenv("TTML_POLYNORM_BENCH_MEASURE")) {
            sweep_cfg.num_measure = static_cast<uint32_t>(std::stoul(env_measure));
        }
        if (const char* env_batches = std::getenv("TTML_POLYNORM_BENCH_BATCHES")) {
            auto parsed = parse_u32_csv(env_batches);
            if (!parsed.empty()) {
                sweep_cfg.batch_sizes = std::move(parsed);
            }
        }
        if (const char* env_models = std::getenv("TTML_POLYNORM_BENCH_MODELS")) {
            sweep_cfg.model_filter = parse_string_csv(env_models);
        }
        const auto& models = all_models();

        const tt::tt_metal::distributed::MeshShape mesh(1, 1);

        fmt::print("PolyNorm model-level benchmark (forward/backward fused ON/OFF vs composite)\n");
        fmt::print(
            "preset models=nanollama3,tinyllama,llama1b batches=4,16,32,64 warmup={} measure={} seq_len={} "
            "stacked_blocks={} runner=Default\n",
            sweep_cfg.num_warmup,
            sweep_cfg.num_measure,
            sweep_cfg.sequence_length,
            (sweep_cfg.stacked_blocks == 0U) ? std::string("model.num_blocks")
                                             : std::to_string(sweep_cfg.stacked_blocks));
        fmt::print(
            "Runs full training-like step: Llama forward + CE loss + backward + AdamW step.\n"
            "Baseline sets TTML_POLYNORM_FW_MODE=composite and TTML_POLYNORM_BW_MODE unset.\n");

        std::vector<RowSummary> all_rows;
        for (const auto& model : models) {
            if (!model_is_enabled(sweep_cfg, model.name)) {
                continue;
            }

            for (const auto batch_size : sweep_cfg.batch_sizes) {
                const auto baseline =
                    run_single_mode(model, sweep_cfg, batch_size, /*fw_mode=*/"composite", /*bw_mode=*/nullptr, mesh);
                const auto fw_on_bw_off =
                    run_single_mode(model, sweep_cfg, batch_size, /*fw_mode=*/"fused", /*bw_mode=*/nullptr, mesh);
                const auto fw_off_bw_on = run_single_mode(
                    model, sweep_cfg, batch_size, /*fw_mode=*/"composite", /*bw_mode=*/"fused_partials", mesh);
                const auto fw_on_bw_on = run_single_mode(
                    model, sweep_cfg, batch_size, /*fw_mode=*/"fused", /*bw_mode=*/"fused_partials", mesh);

                const double baseline_time = avg(baseline.step_times);
                all_rows.push_back(RowSummary{
                    .model = model.name,
                    .batch = batch_size,
                    .fw_on_bw_off_time_pct = pct(avg(fw_on_bw_off.step_times), baseline_time),
                    .fw_on_bw_off_dram_pct = pct(fw_on_bw_off.dram_peak_mb, baseline.dram_peak_mb),
                    .fw_off_bw_on_time_pct = pct(avg(fw_off_bw_on.step_times), baseline_time),
                    .fw_off_bw_on_dram_pct = pct(fw_off_bw_on.dram_peak_mb, baseline.dram_peak_mb),
                    .fw_on_bw_on_time_pct = pct(avg(fw_on_bw_on.step_times), baseline_time),
                    .fw_on_bw_on_dram_pct = pct(fw_on_bw_on.dram_peak_mb, baseline.dram_peak_mb),
                });
            }
        }
        print_table(all_rows);
        return 0;
    } catch (const std::exception& e) {
        fmt::print(stderr, "polynorm_fusion_benchmark failed: {}\n", e.what());
        return 1;
    }
}
