#include "integer_eval.h"

#include <limits>
#include <stdexcept>

namespace lightless {

Accumulator accumulate(const QuantisedNet &net, const Sample &sample, size_t perspective) {
    Accumulator values;
    for (size_t c = 0; c < HIDDEN; ++c)
        values[c] = net.feature_bias[c];

    const auto &features = sample.features[perspective];
    for (size_t p = 0; p < sample.piece_count; ++p) {
        const int16_t *row = net.feature_row(features[p]);
        for (size_t c = 0; c < HIDDEN; ++c)
            values[c] += row[c];
    }

    using Int16 = std::numeric_limits<int16_t>;
    for (const int32_t value : values)
        if (value < Int16::min() || value > Int16::max())
            throw std::runtime_error("accumulator value " + std::to_string(value) + " overflows the engine's int16");
    return values;
}

int32_t raw_output(const QuantisedNet &net, const Accumulator &own, const Accumulator &other) {
    int64_t sum = net.output_bias;
    for (size_t c = 0; c < HIDDEN; ++c) {
        sum += int64_t{activate(own[c])} * net.output_weights[c];
        sum += int64_t{activate(other[c])} * net.output_weights[HIDDEN + c];
    }

    using Int32 = std::numeric_limits<int32_t>;
    if (sum < Int32::min() || sum > Int32::max())
        throw std::runtime_error("output sum " + std::to_string(sum) + " overflows int32");
    return static_cast<int32_t>(sum);
}

int32_t raw_output(const QuantisedNet &net, const Sample &sample) {
    const size_t own = sample.side_to_move;
    return raw_output(net, accumulate(net, sample, own), accumulate(net, sample, own ^ 1));
}

} // namespace lightless
