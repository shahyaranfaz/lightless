#include "params.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// std::nearbyint follows the current rounding mode, which is half to even by default.
template <typename Int, std::floating_point T> Int round_to(T value, int scale, const char *what) {
    const T rounded = std::nearbyint(value * T(scale));
    using Limits = std::numeric_limits<Int>;
    // Written so that NaN fails too. The upper bound is exclusive because int32's
    // maximum is not representable as a float.
    if (!(rounded >= T(Limits::min()) && rounded < -T(Limits::min())))
        throw std::runtime_error(std::string(what) + " does not fit the net file: " + std::to_string(rounded));
    return static_cast<Int>(rounded);
}

} // namespace

namespace lightless {

template <std::floating_point T> Params<T>::Params(const QuantisedNet &net) : values(PARAM_COUNT) {
    const auto convert = [](const std::vector<int16_t> &from, std::span<T> to) {
        std::transform(from.begin(), from.end(), to.begin(), [](int16_t q) { return T(q) / UNIT; });
    };
    convert(net.feature_weights, weight());
    convert(net.feature_bias, feature_bias());
    convert(net.output_weights, output_weights());
    output_bias() = T(net.output_bias) / UNIT_SQUARED;
}

template <std::floating_point T> QuantisedNet quantise(const Params<T> &params) {
    QuantisedNet net;
    const auto weight = params.weight();
    const auto factoriser = params.factoriser();
    for (size_t i = 0; i < weight.size(); ++i)
        net.feature_weights[i] = round_to<int16_t>(weight[i] + factoriser[i % factoriser.size()], UNIT,
                                                   "feature weight");
    for (size_t i = 0; i < HIDDEN; ++i)
        net.feature_bias[i] = round_to<int16_t>(params.feature_bias()[i], UNIT, "feature bias");
    for (size_t i = 0; i < OUTPUT_WEIGHTS; ++i)
        net.output_weights[i] = round_to<int16_t>(params.output_weights()[i], UNIT, "output weight");
    net.output_bias = round_to<int32_t>(params.output_bias(), UNIT_SQUARED, "output bias");
    return net;
}

template <std::floating_point T> void clip_feature_weights(Params<T> &params) {
    constexpr T LIMIT = T(0.99);
    const auto weight = params.weight();
    const auto factoriser = params.factoriser();
    for (size_t i = 0; i < weight.size(); ++i) {
        const T shared = factoriser[i % factoriser.size()];
        weight[i] = std::clamp(weight[i], -LIMIT - shared, LIMIT - shared);
    }
}

template class Params<float>;
template class Params<double>;
template QuantisedNet quantise(const Params<float> &);
template QuantisedNet quantise(const Params<double> &);
template void clip_feature_weights(Params<float> &);
template void clip_feature_weights(Params<double> &);

} // namespace lightless
