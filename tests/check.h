#ifndef LIGHTLESS_TESTS_CHECK_H
#define LIGHTLESS_TESTS_CHECK_H

#include "position.h"

#include <atomic>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Just enough to test with. CHECK keeps going after a failure so one run shows
// every problem, and result() is what main returns.
namespace check {

inline std::atomic<int> failures = 0;
inline constexpr int SKIPPED = 77;

inline std::ostream &fail(const char *file, int line) {
    ++failures;
    return std::cerr << file << ':' << line << ": ";
}

inline int result() {
    if (failures != 0) std::cerr << failures << " check(s) failed\n";
    return failures == 0 ? 0 : 1;
}

} // namespace check

#define CHECK(condition, message)                                                                                      \
    do {                                                                                                               \
        if (!(condition)) check::fail(__FILE__, __LINE__) << #condition << ": " << message << "\n";                    \
    } while (false)

#define CHECK_THROWS(expression)                                                                                       \
    do {                                                                                                               \
        bool threw = false;                                                                                            \
        try {                                                                                                          \
            (void)(expression);                                                                                        \
        } catch (const std::exception &) {                                                                             \
            threw = true;                                                                                              \
        }                                                                                                              \
        if (!threw) check::fail(__FILE__, __LINE__) << #expression << " did not throw\n";                              \
    } while (false)

inline std::vector<lightless::Position> load_test_positions() {
    std::ifstream in("tests/data/positions.fen"); // make runs tests from the repo root
    std::vector<lightless::Position> positions;
    for (std::string line; std::getline(in, line);)
        if (!line.empty()) positions.push_back(lightless::parse_fen(line));
    if (positions.empty()) throw std::runtime_error("tests/data/positions.fen is missing or empty");
    return positions;
}

#endif // LIGHTLESS_TESTS_CHECK_H
