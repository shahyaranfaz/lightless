#ifndef LIGHTLESS_INTEGER_EVAL_H
#define LIGHTLESS_INTEGER_EVAL_H

#include "net.h"
#include "position.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace lightless {

using Accumulator = std::array<int32_t, HIDDEN>;

// Sum of the bias and the rows of every active feature. The engine keeps this in
// int16, so this throws if a value would not fit there.
Accumulator accumulate(const QuantisedNet &net, const Sample &sample, size_t perspective);

// SCReLU in integers: floor(clamp(x, 0, 255)^2 / 255).
constexpr int32_t activate(int32_t x) {
    const int32_t clamped = std::clamp(x, 0, UNIT);
    return clamped * clamped / UNIT;
}

// The net's output before scaling. One unit is 1/255^2.
// Throws if it would not fit the int32 the GPU kernel uses.
int32_t raw_output(const QuantisedNet &net, const Accumulator &own, const Accumulator &other);
int32_t raw_output(const QuantisedNet &net, const Sample &sample);

// The score the engine reports: truncated towards zero, not rounded.
constexpr int engine_score(int32_t raw) {
    return static_cast<int>(int64_t{raw} * SCORE_SCALE / UNIT_SQUARED);
}

} // namespace lightless

#endif // LIGHTLESS_INTEGER_EVAL_H
