// Runs the real SHAYVERI evaluator beside ours on thousands of positions.

#include "attacks.h"
#include "board.h"
#include "check.h"
#include "integer_eval.h"
#include "make.h"
#include "move_gen.h"
#include "net.h"
#include "nnue.h"
#include "zobrist.h"

#include <bit>
#include <filesystem>
#include <memory>
#include <random>
#include <set>

namespace engine = SHAYVERI;
namespace nnue = SHAYVERI::NNUE;

namespace {

const char *const STARTS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
    "8/5k2/3q4/8/8/3Q4/2K5/8 b - - 0 1",
};

// The engine only reports a truncated score, which hides small errors in the sum.
// Adding 1, 2, 3... to its output bias moves the points where the score changes, so
// agreeing at every shift across two whole score steps means the sums are equal.
bool raw_sum_matches(const nnue::Accumulator &acc, const engine::Board &board, int32_t raw) {
    constexpr int SHIFTS = 2 * lightless::UNIT_SQUARED / lightless::SCORE_SCALE + 2;
    const auto original = nnue::output_bias[0];
    bool same = true;
    for (int shift = 0; shift < SHIFTS && same; ++shift) {
        nnue::output_bias[0] = original + shift;
        const int score = nnue::evaluate(board.side_to_move, std::popcount(board.occupied), acc);
        same = score == lightless::engine_score(raw + shift);
    }
    nnue::output_bias[0] = original;
    return same;
}

} // namespace

int main(int, char **argv) {
    const lightless::QuantisedNet net = lightless::load_net(argv[1]);

    engine::Zobrist::init();
    engine::init_attacks();

    // The engine loads our copy, not the original, so this also tests the writer.
    const std::string copy = (std::filesystem::temp_directory_path() / "lightless_test_engine.nnue").string();
    lightless::save_net(net, copy);
    std::string error;
    const bool loaded = nnue::load(copy, error);
    std::filesystem::remove(copy);
    CHECK(loaded, error);
    if (!loaded) return check::result();

    std::mt19937 rng(1);
    const auto acc = std::make_unique<nnue::Accumulator>();
    std::set<int> king_buckets[2];
    int positions = 0;
    int exact_sums = 0;

    for (int game = 0; game < 300 && check::failures < 5; ++game) {
        engine::Board board;
        CHECK(engine::set_from_fen(board, STARTS[static_cast<size_t>(game) % std::size(STARTS)]), "start position");

        for (int ply = 0; ply < 120 && check::failures < 5; ++ply) {
            const std::string fen = engine::get_board_fen(board);
            const lightless::Sample sample = lightless::make_sample(lightless::parse_fen(fen));
            acc->refresh(board);

            const lightless::Accumulator ours[2] = {lightless::accumulate(net, sample, lightless::WHITE),
                                                    lightless::accumulate(net, sample, lightless::BLACK)};
            for (size_t side = 0; side < 2; ++side) {
                king_buckets[side].insert(sample.features[side][0] / lightless::PLANES);
                CHECK(std::equal(ours[side].begin(), ours[side].end(), acc->vals[side]),
                      "accumulator differs, side " << side << ", " << fen);
            }

            const size_t us = sample.side_to_move;
            const int32_t raw = lightless::raw_output(net, ours[us], ours[us ^ 1]);
            const int score = nnue::evaluate(board.side_to_move, std::popcount(board.occupied), *acc);
            CHECK(score == lightless::engine_score(raw),
                  "engine " << score << ", ours " << lightless::engine_score(raw) << ", " << fen);
            if (positions % 8 == 0) {
                CHECK(raw_sum_matches(*acc, board, raw), "raw sum differs, " << fen);
                ++exact_sums;
            }
            ++positions;

            const engine::MoveList legal = engine::generate_legal_moves(board);
            if (legal.count == 0) break;
            engine::Undo undo;
            engine::make_generated_move(board, legal.moves[rng() % static_cast<unsigned>(legal.count)], undo);
        }
    }

    CHECK(king_buckets[0].size() == lightless::KING_BUCKETS && king_buckets[1].size() == lightless::KING_BUCKETS,
          "random games must reach every king bucket, got " << king_buckets[0].size() << " and "
                                                            << king_buckets[1].size());
    std::cout << positions << " positions matched the engine, " << exact_sums << " of them to the exact raw sum\n";
    return check::result();
}
