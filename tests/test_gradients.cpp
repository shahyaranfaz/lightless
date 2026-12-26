#include "check.h"
#include "integer_eval.h"
#include "reference.h"

#include <cmath>
#include <random>

using namespace lightless;

namespace {

std::vector<Sample> make_batch(size_t size) {
    std::mt19937 rng(3);
    const std::vector<Position> positions = load_test_positions();
    std::vector<Sample> batch;
    for (size_t i = 0; i < size; ++i) {
        const float score = static_cast<float>(static_cast<int>(rng() % 2001) - 1000);
        const float outcome = static_cast<float>(rng() % 3) / 2;
        batch.push_back(make_sample(positions[i * 7 % positions.size()], score, outcome));
    }
    return batch;
}

void loss_slope_matches_its_own_difference() {
    const LossConfig config;
    for (const double net : {-900.0, -271.0, 0.0, 35.0, 400.0, 2500.0}) {
        for (const double score : {-31990.0, -300.0, 0.0, 150.0, 31999.0}) {
            for (const double outcome : {0.0, 0.5, 1.0}) {
                constexpr double NUDGE = 1e-3;
                const double measured = (position_loss(net + NUDGE, score, outcome, config).loss -
                                         position_loss(net - NUDGE, score, outcome, config).loss) /
                                        (2 * NUDGE);
                const double computed = position_loss(net, score, outcome, config).slope;
                CHECK(std::abs(measured - computed) < 1e-9, "net " << net << " score " << score << " outcome "
                                                                   << outcome << ": " << measured << " vs "
                                                                   << computed);
            }
        }
    }
}

// Expected values came from running the fork's own calculate_sf_loss in double precision.
void loss_matches_the_fork() {
    const struct {
        double net, score, outcome, loss;
    } cases[] = {
        {0.0, 0.0, 0.5, 0.0},
        {120.0, -45.0, 0.0, 0.02389689334910518},
        {-800.0, 310.0, 1.0, 0.34215096247951715},
        {35.5, 31995.0, 1.0, 0.1576603572133361},
        {-2500.0, -31900.0, 0.0, 2.122044671234578e-08},
        {410.0, 90.0, 0.5, 0.018464619938598506},
    };
    for (const auto &c : cases) {
        const double loss = position_loss(c.net, c.score, c.outcome, LossConfig{}).loss;
        CHECK(std::abs(loss - c.loss) < 1e-15, "net " << c.net << ": " << loss << " vs " << c.loss);
    }
}

void mate_scores_are_remapped() {
    CHECK(remap_mate_score(31754.0) == 31754.0, "just below the threshold");
    CHECK(remap_mate_score(32000.0) == 27000.0, "mate now");
    CHECK(remap_mate_score(-31999.0) == -23000.0, "mated in one ply");
}

// The real test of the backward pass. Nudge one parameter each way, measure how much
// the loss moves, and compare with what the gradient said would happen.
void gradient_predicts_the_loss(const Params<double> &start) {
    const std::vector<Sample> batch = make_batch(8);
    const LossConfig config;
    Params<double> params = start;

    // Give the factoriser values of its own, or half of its code path goes unused.
    std::mt19937 rng(5);
    for (double &value : params.factoriser())
        value = (static_cast<double>(rng() % 2001) - 1000) * 2e-5;

    Params<double> gradient;
    Params<double> unused;
    loss_and_gradient(params, batch, config, Forward::Smooth, gradient);

    const struct {
        const char *name;
        size_t begin, end;
    } sections[] = {{"weight", 0, FACTORISER_START},
                    {"factoriser", FACTORISER_START, FEATURE_BIAS_START},
                    {"feature bias", FEATURE_BIAS_START, OUTPUT_WEIGHTS_START},
                    {"output weight", OUTPUT_WEIGHTS_START, OUTPUT_BIAS_START},
                    {"output bias", OUTPUT_BIAS_START, PARAM_COUNT}};

    double worst = 0;
    double smallest = 1;
    for (const auto &section : sections) {
        // Most weights belong to features that are not on the board, so pick from
        // those that did get a gradient.
        std::vector<size_t> candidates;
        for (size_t i = section.begin; i < section.end; ++i)
            if (gradient.values[i] != 0) candidates.push_back(i);
        CHECK(!candidates.empty(), section.name << " got no gradient at all");
        if (candidates.empty()) continue;

        const size_t tries = std::min<size_t>(candidates.size(), 12);
        for (size_t n = 0; n < tries; ++n) {
            const size_t i = candidates[rng() % candidates.size()];
            constexpr double NUDGE = 1e-6;
            const double original = params.values[i];
            params.values[i] = original + NUDGE;
            const double above = loss_and_gradient(params, batch, config, Forward::Smooth, unused);
            params.values[i] = original - NUDGE;
            const double below = loss_and_gradient(params, batch, config, Forward::Smooth, unused);
            params.values[i] = original;

            const double measured = (above - below) / (2 * NUDGE);
            const double error = std::abs(measured - gradient.values[i]);
            worst = std::max(worst, error);
            smallest = std::min(smallest, std::abs(measured));
            CHECK(error < 1e-10 + 1e-5 * std::abs(measured), section.name << " " << i - section.begin << ": measured "
                                                                          << measured << ", computed "
                                                                          << gradient.values[i]);
        }
    }
    std::cout << "largest gradient error against nudging: " << worst << ", smallest gradient tried: " << smallest
              << "\n";
}

double relative_difference(const std::vector<double> &a, const std::vector<double> &b) {
    double difference = 0;
    double size = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        difference += (a[i] - b[i]) * (a[i] - b[i]);
        size += b[i] * b[i];
    }
    return std::sqrt(difference / size);
}

void engine_forward_is_the_integer_eval(const QuantisedNet &net) {
    const std::vector<Sample> batch = make_batch(32);
    const LossConfig config;
    double expected = 0;
    for (const Sample &sample : batch) {
        const double score = static_cast<double>(raw_output(net, sample)) * SCORE_SCALE / UNIT_SQUARED;
        expected += position_loss<double>(score, sample.score, sample.outcome, config).loss;
    }
    Params<double> gradient;
    const double loss = loss_and_gradient(Params<double>(net), batch, config, Forward::Engine, gradient);
    CHECK(std::abs(loss - expected / 32) < 1e-15, loss << " vs " << expected / 32);

    // The net's weights are already whole steps, so rounding only touches the
    // activations. The two gradients must be close but cannot be equal.
    Params<double> smooth;
    loss_and_gradient(Params<double>(net), batch, config, Forward::Smooth, smooth);
    const double gap = relative_difference(gradient.values, smooth.values);
    std::cout << "rounding changes the gradient by " << 100 * gap << "%\n";
    CHECK(gap > 0 && gap < 0.05, gap);

    // float is what the GPU will use, so it must not be far from double.
    Params<float> single;
    loss_and_gradient(Params<float>(net), batch, config, Forward::Engine, single);
    const double rounding = relative_difference(std::vector<double>(single.values.begin(), single.values.end()),
                                                gradient.values);
    std::cout << "float gradient is within " << rounding << " of double\n";
    CHECK(rounding < 1e-5, rounding);
}

// The backward pass has to use the rounded values the forward pass really had. With all
// feature weights at zero the accumulator is just the bias, so the answer fits on paper.
void backward_pass_uses_the_rounded_values() {
    Params<double> params;
    params.feature_bias()[0] = 1.0;         // exactly at the top of the clamp: still open
    params.feature_bias()[1] = 256.0 / 255; // one step above it: closed
    params.feature_bias()[2] = 0.3;         // 76.5 steps, rounds to 76
    for (size_t c = 0; c < HIDDEN; ++c) {
        params.output_weights()[c] = 0.1003;          // 25.6 steps, rounds to 26
        params.output_weights()[HIDDEN + c] = 0.2003; // 51.1 steps, rounds to 51
    }

    Params<double> gradient;
    loss_and_gradient<double>(params, make_batch(1), LossConfig{}, Forward::Engine, gradient);
    const double output = gradient.output_bias();
    CHECK(output != 0, "the output got no gradient");

    const double weights = (26.0 + 51.0) / 255;
    const double slopes[] = {2.0, 0.0, 2 * 76.0 / 255};
    const double activations[] = {1.0, 1.0, 22.0 / 255}; // 76 * 76 / 255 = 22.65, rounded down
    for (size_t c = 0; c < std::size(slopes); ++c) {
        CHECK(std::abs(gradient.feature_bias()[c] - output * weights * slopes[c]) < 1e-15,
              "bias " << c << ": " << gradient.feature_bias()[c]);
        CHECK(std::abs(gradient.output_weights()[c] - output * activations[c]) < 1e-15,
              "output weight " << c << ": " << gradient.output_weights()[c]);
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) return check::SKIPPED;
    const QuantisedNet net = load_net(argv[1]);

    loss_matches_the_fork();
    loss_slope_matches_its_own_difference();
    mate_scores_are_remapped();
    gradient_predicts_the_loss(Params<double>(net));
    engine_forward_is_the_integer_eval(net);
    backward_pass_uses_the_rounded_values();
    return check::result();
}
