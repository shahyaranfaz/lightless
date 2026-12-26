#ifndef LIGHTLESS_POSITION_H
#define LIGHTLESS_POSITION_H

#include "net.h"

#include <array>
#include <cstdint>
#include <string>

namespace lightless {

enum Colour : size_t { WHITE, BLACK };
enum PieceType : size_t { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };

struct Piece {
    uint8_t square; // a1 = 0, h8 = 63
    uint8_t type;
    uint8_t colour;
};

// Only what the net sees: the pieces and whose turn it is.
struct Position {
    std::array<Piece, MAX_PIECES> pieces;
    size_t piece_count = 0;
    size_t side_to_move = WHITE;
    std::array<size_t, 2> king_square{};
};

// Reads the board and side to move and ignores the other FEN fields.
// Throws std::runtime_error if the board is malformed.
Position parse_fen(const std::string &fen);

// Which row of the feature weights a piece selects, seen from one side.
// Each side sees itself as White, with its own king on files a-d.
constexpr size_t feature_index(size_t perspective, size_t king_square, size_t type, size_t colour, size_t square) {
    constexpr size_t FILE_BUCKET[8] = {0, 1, 2, 3, 3, 2, 1, 0};

    const size_t rank_flip = perspective == BLACK ? 56 : 0;
    const size_t king_file = king_square & 7;
    const size_t file_flip = king_file > 3 ? 7 : 0;

    const size_t bucket = ((king_square ^ rank_flip) >> 3) / 2 * 4 + FILE_BUCKET[king_file];
    const size_t plane = (colour ^ perspective) * 6 + type;
    return bucket * PLANES + plane * 64 + (square ^ rank_flip ^ file_flip);
}

// One training example, or one position to evaluate when the labels are unused.
struct Sample {
    std::array<std::array<uint16_t, MAX_PIECES>, 2> features; // [WHITE or BLACK][piece]
    size_t piece_count = 0;
    size_t side_to_move = WHITE;
    float score = 0;   // search score, from the side to move
    float outcome = 0; // 0 loss, 0.5 draw, 1 win, from the side to move
};

Sample make_sample(const Position &position, float score = 0, float outcome = 0);

} // namespace lightless

#endif // LIGHTLESS_POSITION_H
