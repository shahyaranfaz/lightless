#ifndef LIGHTLESS_LOSS_H
#define LIGHTLESS_LOSS_H

#include <algorithm>
#include <cmath>
#include <concepts>

namespace lightless {

// Net7's constants. Offsets and scales are in engine score units.
struct LossConfig {
    double score_share = 0.74; // the rest of the target is the game result
    double net_offset = 270;
    double net_scale = 340;
    double score_offset = 270;
    double score_scale = 380;
    double exponent = 2.5;
};

template <std::floating_point T> struct LossValue {
    T loss;
    T slope; // d loss / d net score
};

template <std::floating_point T> T sigmoid(T x) {
    return 1 / (1 + std::exp(-x));
}

// Expected game result, 0 to 1, for a score. It has a flat drawish region around zero.
template <std::floating_point T> T expected_result(T score, T offset, T scale) {
    return (1 + sigmoid((score - offset) / scale) - sigmoid((-score - offset) / scale)) / 2;
}

// Mate and tablebase scores sit near 32000. This pulls them down to 7000..27000,
// still ordered by distance to mate.
template <std::floating_point T> T remap_mate_score(T score) {
    constexpr T MATE = 32000;
    constexpr T MAX_PLIES = 245;
    const T size = std::abs(score);
    if (size < MATE - MAX_PLIES) return score;
    const T plies = std::max(MATE - size, T{0});
    return std::copysign(7000 + 20000 * std::pow(T(0.8), plies), score);
}

// Loss of one position. `score` and `outcome` are the labels, from the side to move.
template <std::floating_point T> LossValue<T> position_loss(T net_score, T score, T outcome, const LossConfig &config) {
    const T net_offset = T(config.net_offset);
    const T net_scale = T(config.net_scale);
    const T share = T(config.score_share);
    const T exponent = T(config.exponent);

    const T from_score = expected_result(remap_mate_score(score), T(config.score_offset), T(config.score_scale));
    const T target = share * from_score + (1 - share) * outcome;

    const T win = sigmoid((net_score - net_offset) / net_scale);
    const T loss = sigmoid((-net_score - net_offset) / net_scale);
    const T error = (1 + win - loss) / 2 - target;
    const T size = std::abs(error);

    const T result_slope = (win * (1 - win) + loss * (1 - loss)) / (2 * net_scale);
    return {std::pow(size, exponent), exponent * std::copysign(std::pow(size, exponent - 1), error) * result_slope};
}

} // namespace lightless

#endif // LIGHTLESS_LOSS_H
