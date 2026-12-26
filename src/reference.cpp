#include "reference.h"

#include "integer_eval.h"

#include <algorithm>
#include <array>
#include <stdexcept>

using namespace lightless;

namespace {

// One side's accumulator after the activation, for one position.
template <std::floating_point T> struct Activation {
    std::array<T, HIDDEN> output; // clamp(x, 0, 1)^2
    std::array<T, HIDDEN> slope;  // its derivative: 2x where the clamp is open, else 0
};

// Rounding has no useful derivative, so the backward pass pretends it is not there
// (the "straight-through estimator"). That is why the slope is 2x, and why it uses the
// rounded x: that is the value the forward pass really had.
template <std::floating_point T> Activation<T> activate_engine(const Accumulator &x) {
    Activation<T> result;
    for (size_t c = 0; c < HIDDEN; ++c) {
        // Both ends count as open: x = 255 still gets a gradient.
        const bool open = x[c] >= 0 && x[c] <= UNIT;
        result.output[c] = T(activate(x[c])) / UNIT;
        result.slope[c] = open ? T(2 * x[c]) / UNIT : 0;
    }
    return result;
}

template <std::floating_point T>
Activation<T> activate_smooth(const Params<T> &params, const Sample &sample, size_t side) {
    std::array<T, HIDDEN> x;
    std::copy(params.feature_bias().begin(), params.feature_bias().end(), x.begin());
    for (size_t p = 0; p < sample.piece_count; ++p) {
        const size_t feature = sample.features[side][p];
        const T *row = &params.weight()[feature * HIDDEN];
        const T *shared = &params.factoriser()[feature % PLANES * HIDDEN];
        for (size_t c = 0; c < HIDDEN; ++c)
            x[c] += row[c] + shared[c];
    }

    Activation<T> result;
    for (size_t c = 0; c < HIDDEN; ++c) {
        const T clamped = std::clamp(x[c], T{0}, T{1});
        result.output[c] = clamped * clamped;
        result.slope[c] = x[c] == clamped ? 2 * clamped : 0;
    }
    return result;
}

} // namespace

namespace lightless {

template <std::floating_point T>
double loss_and_gradient(const Params<T> &params, std::span<const Sample> batch, const LossConfig &config,
                         Forward forward, Params<T> &gradient) {
    if (batch.empty()) throw std::runtime_error("empty batch");
    std::fill(gradient.values.begin(), gradient.values.end(), T{0});

    // The output layer the forward pass uses. The backward pass needs the same one.
    std::vector<T> output_weights(params.output_weights().begin(), params.output_weights().end());
    QuantisedNet net;
    if (forward == Forward::Engine) {
        net = quantise(params);
        std::transform(net.output_weights.begin(), net.output_weights.end(), output_weights.begin(),
                       [](int16_t w) { return T(w) / UNIT; });
    }

    double loss_sum = 0;
    for (const Sample &sample : batch) {
        const size_t sides[2] = {sample.side_to_move, sample.side_to_move ^ 1};
        Activation<T> hidden[2]; // side to move first, like the output weights
        T output;

        if (forward == Forward::Engine) {
            const Accumulator own = accumulate(net, sample, sides[0]);
            const Accumulator other = accumulate(net, sample, sides[1]);
            hidden[0] = activate_engine<T>(own);
            hidden[1] = activate_engine<T>(other);
            output = T(raw_output(net, own, other)) / UNIT_SQUARED;
        } else {
            output = params.output_bias();
            for (size_t half = 0; half < 2; ++half) {
                hidden[half] = activate_smooth(params, sample, sides[half]);
                for (size_t c = 0; c < HIDDEN; ++c)
                    output += hidden[half].output[c] * output_weights[half * HIDDEN + c];
            }
        }

        const LossValue<T> value = position_loss<T>(output * SCORE_SCALE, sample.score, sample.outcome, config);
        loss_sum += static_cast<double>(value.loss);

        // From here on, everything is the chain rule, last layer first.
        const T output_gradient = value.slope * SCORE_SCALE / T(batch.size());
        gradient.output_bias() += output_gradient;

        for (size_t half = 0; half < 2; ++half) {
            std::array<T, HIDDEN> accumulator_gradient;
            for (size_t c = 0; c < HIDDEN; ++c) {
                const size_t w = half * HIDDEN + c;
                gradient.output_weights()[w] += output_gradient * hidden[half].output[c];
                accumulator_gradient[c] = output_gradient * output_weights[w] * hidden[half].slope[c];
                gradient.feature_bias()[c] += accumulator_gradient[c];
            }

            // Every active feature was simply added in, so each one gets the whole
            // accumulator gradient, and so does its factoriser row.
            for (size_t p = 0; p < sample.piece_count; ++p) {
                const size_t feature = sample.features[sides[half]][p];
                T *row = &gradient.weight()[feature * HIDDEN];
                T *shared = &gradient.factoriser()[feature % PLANES * HIDDEN];
                for (size_t c = 0; c < HIDDEN; ++c) {
                    row[c] += accumulator_gradient[c];
                    shared[c] += accumulator_gradient[c];
                }
            }
        }
    }
    return loss_sum / static_cast<double>(batch.size());
}

template double loss_and_gradient(const Params<float> &, std::span<const Sample>, const LossConfig &, Forward,
                                  Params<float> &);
template double loss_and_gradient(const Params<double> &, std::span<const Sample>, const LossConfig &, Forward,
                                  Params<double> &);

} // namespace lightless
