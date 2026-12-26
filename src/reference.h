#ifndef LIGHTLESS_REFERENCE_H
#define LIGHTLESS_REFERENCE_H

#include "loss.h"
#include "params.h"
#include "position.h"

#include <span>

namespace lightless {

enum class Forward {
    // What training uses: the engine's integer evaluation, on rounded weights.
    Engine,
    // No rounding anywhere. Rounding makes the loss a staircase whose true slope is
    // zero, so only this version can be checked by nudging a weight.
    Smooth,
};

// Runs a batch forwards and backwards. Overwrites `gradient` with the gradient of the
// mean loss, and returns that loss.
//
// This is the slow, plain version that the GPU kernels are tested against. It is
// written to be easy to check, not to be fast.
template <std::floating_point T>
double loss_and_gradient(const Params<T> &params, std::span<const Sample> batch, const LossConfig &config,
                         Forward forward, Params<T> &gradient);

} // namespace lightless

#endif // LIGHTLESS_REFERENCE_H
