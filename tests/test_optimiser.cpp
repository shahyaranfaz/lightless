#include "check.h"
#include "optimiser.h"
#include "reference.h"

#include <array>
#include <cmath>

using namespace lightless;

namespace {

bool close(double a, double b, double tolerance = 1e-13) {
    return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b));
}

// Expected values came from running the fork's own ranger_lite.py in double precision.
// The learning rate at step t is 0.01 * t. The last parameter only has a gradient on the
// first step, like a feature that shows up once: momentum must keep moving it.
void ranger_lite_matches_the_fork() {
    using Row = std::array<double, 4>;
    constexpr Row START = {0.03419276725318417, 1.3597475403099617, 1.2247210785859324, -0.5103070767876675};
    constexpr Row GRADIENTS[] = {
        {-0.2979695111064471, -0.0005273841930334252, 0.5697263575719601, -0.056064439045617594},
        {0.7468856162565439, -0.0018473247989741095, 1.5665487746995206, 0.0},
        {0.6803784532741461, -0.00013656633397682774, -0.3790985670748533, 0.0},
        {0.824513527530113, -0.0002025298706934515, -0.15278617857019708, 0.0},
        {-0.8703406419471712, -0.0015143835037313956, 0.39498186274953, 0.0},
        {-1.9203405901180286, -0.0008140536639453595, -0.467597558892747, 0.0},
        {-1.4924638840630338, 3.663782694480509e-05, 0.8972492567277476, 0.0},
        {-0.7435960295088448, 0.0003849938087479083, 0.7172358071943838, 0.0},
        {0.5446678079208929, 0.0010428754765829538, -0.20695643620832396, 0.0},
        {0.3476505985155095, 0.00024754574096284756, 1.0988127684144084, 0.0},
        {-0.6616129303555477, -0.0008381669607156745, -1.7340148462328515, 0.0},
        {0.527804212495524, -0.0007387900314758065, 1.3856470744961586, 0.0},
    };
    const struct {
        int step;
        Row weights, slow;
    } expected[] = {
        {1,
         {0.043137036161443695, 1.3686901165725789, 1.215776808245857, -0.5013628208311963},
         {0.03419276725318417, 1.3597475403099617, 1.2247210785859324, -0.5103070767876675}},
        {2,
         {0.014957722749990847, 1.3895380661566419, 1.1963290177766328, -0.5140150645959939},
         {0.03419276725318417, 1.3597475403099617, 1.2247210785859324, -0.5103070767876675}},
        {7,
         {0.061299404039465044, 1.4306716584818393, 1.1698374436039396, -0.48454805959822617},
         {0.02151616347988599, 1.395957626401368, 1.2045156626834266, -0.4964523204765158}},
        {12,
         {0.06304741919907719, 1.4738497535075674, 1.1035602198542243, -0.48020130985734766},
         {0.053093801905755675, 1.4264393297365776, 1.149240169484614, -0.49319257770490543}},
    };

    Params<double> params;
    Params<double> gradient;
    std::copy(START.begin(), START.end(), params.values.begin());
    RangerLite<double> optimiser(params);

    size_t next = 0;
    for (int step = 1; step <= 12; ++step) {
        const Row &g = GRADIENTS[static_cast<size_t>(step - 1)];
        std::copy(g.begin(), g.end(), gradient.values.begin());
        optimiser.step(params, gradient, 0.01 * step);
        if (expected[next].step != step) continue;
        for (size_t i = 0; i < START.size(); ++i) {
            CHECK(close(params.values[i], expected[next].weights[i]),
                  "weight " << i << " after step " << step << ": " << params.values[i]);
            CHECK(close(optimiser.slow_weights().values[i], expected[next].slow[i]),
                  "slow weight " << i << " after step " << step);
        }
        ++next;
    }
    CHECK(next == std::size(expected), "not every step was compared");
}

void learning_rate_follows_the_recipe() {
    const OneCycle schedule;
    CHECK(close(schedule.rate(0), 8e-7, 1e-18), schedule.rate(0));
    CHECK(close(schedule.rate(61'033), 2e-5, 1e-18), "peak after 20% of the steps");
    CHECK(close(schedule.rate(305'169), 1.6e-8, 1e-18), "last step");
    CHECK(schedule.rate(400'000) == schedule.rate(305'169), "stays at the final rate afterwards");
    // Halfway along a cosine is the average of its ends.
    CHECK(close(OneCycle{.total_steps = 105}.rate(10), (8e-7 + 2e-5) / 2, 1e-18), "middle of the warm-up");
    CHECK(close(OneCycle{.total_steps = 105}.rate(62), (1.6e-8 + 2e-5) / 2, 1e-18), "middle of the descent");
}

// A short run rounds the warm-up down to nothing, which must not divide by zero.
void short_runs_have_a_learning_rate() {
    for (int64_t total = 1; total <= 20; ++total) {
        const OneCycle schedule{.total_steps = total};
        for (int64_t step = 0; step < total; ++step) {
            const double rate = schedule.rate(step);
            CHECK(rate > 0 && rate <= schedule.max_rate, total << " steps, step " << step << ": " << rate);
        }
    }
}

void clipping_only_shrinks_long_gradients() {
    Params<double> gradient;
    gradient.values[0] = 3;
    gradient.values[OUTPUT_BIAS_START] = 4;
    CHECK(clip_gradient(gradient) == 5, "length before clipping");
    CHECK(close(gradient.values[0], 3 * 2 / (5 + 1e-6)), gradient.values[0]);

    gradient.values[0] = 0.3;
    gradient.values[OUTPUT_BIAS_START] = 0.4;
    clip_gradient(gradient);
    CHECK(gradient.values[0] == 0.3 && gradient.output_bias() == 0.4, "short gradients must not change");
}

// Everything together: from an empty net, on one small batch, the loss has to fall.
void training_learns_a_batch() {
    std::vector<Sample> batch;
    for (const Position &position : load_test_positions()) {
        if (batch.size() == 64) break;
        int balance = 0; // label positions by material, which the net can easily learn
        for (size_t i = 0; i < position.piece_count; ++i) {
            constexpr int VALUES[] = {100, 300, 300, 500, 900, 0};
            const Piece &piece = position.pieces[i];
            balance += piece.colour == position.side_to_move ? VALUES[piece.type] : -VALUES[piece.type];
        }
        batch.push_back(make_sample(position, static_cast<float>(balance),
                                    balance > 0   ? 1.0f
                                    : balance < 0 ? 0
                                                  : 0.5f));
    }

    Params<float> params;
    for (size_t i = 0; i < HIDDEN; ++i) {
        params.feature_bias()[i] = 0.5f;
        params.output_weights()[i] = i % 2 == 0 ? 0.1f : -0.1f;
        params.output_weights()[HIDDEN + i] = -params.output_weights()[i];
    }
    Params<float> gradient;
    RangerLite<float> optimiser(params);
    double first = 0;
    double last = 0;
    for (int step = 0; step < 25; ++step) {
        last = loss_and_gradient<float>(params, batch, LossConfig{}, Forward::Engine, gradient);
        if (step == 0) first = last;
        clip_gradient(gradient);
        optimiser.step(params, gradient, 2e-3);
    }
    std::cout << "loss on a fixed batch: " << first << " -> " << last << " in 25 steps\n";
    CHECK(last < first / 2, "training does not learn");
}

} // namespace

int main() {
    ranger_lite_matches_the_fork();
    learning_rate_follows_the_recipe();
    short_runs_have_a_learning_rate();
    clipping_only_shrinks_long_gradients();
    training_learns_a_batch();
    return check::result();
}
