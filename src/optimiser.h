#ifndef LIGHTLESS_OPTIMISER_H
#define LIGHTLESS_OPTIMISER_H

#include "params.h"

#include <cstdint>

namespace lightless {

// Learning rate: cosine up from max/start_divisor, then cosine down to
// max/start_divisor/final_divisor. Matches Torch's OneCycleLR.
class OneCycle {
  public:
    int64_t total_steps = 305'170;
    double max_rate = 2e-5;
    double warmup_share = 0.2;
    double start_divisor = 25;
    double final_divisor = 50;

    // Steps count from 0. Past the end it stays at the final rate.
    double rate(int64_t step) const;
};

// Scales the whole gradient down if its length is above max_norm.
// Returns the length it had before.
template <std::floating_point T> double clip_gradient(Params<T> &gradient, double max_norm = 2.0);

// The recipe's optimiser. It combines three ideas:
//
//   Adam                       - divide each step by the typical size of that
//                                parameter's gradient, so rare features still learn
//   Positive-negative momentum - keep two running averages, fed on alternate steps, and
//                                step along 2*(newer) - (older)
//   Lookahead                  - every 5 steps, pull the weights halfway back towards a
//                                slower copy. The slow copy is the one to export
//
// There is no weight decay, so an update depends only on gradients.
template <std::floating_point T> class RangerLite {
  public:
    explicit RangerLite(const Params<T> &start) : slow(start) {}

    void step(Params<T> &params, const Params<T> &gradient, double rate);

    const Params<T> &slow_weights() const {
        return slow;
    }

  private:
    int64_t steps = 0; // also fixes which momentum is active and when to merge
    Params<T> variance;
    Params<T> momentum[2];
    Params<T> slow;
};

} // namespace lightless

#endif // LIGHTLESS_OPTIMISER_H
