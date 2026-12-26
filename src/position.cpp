#include "position.h"

#include <stdexcept>
#include <string_view>

namespace lightless {

Position parse_fen(const std::string &fen) {
    const auto fail = [&](const char *reason) -> void {
        throw std::runtime_error("bad FEN \"" + fen + "\": " + reason);
    };

    Position position;
    int kings[2] = {0, 0};
    size_t rank = 7;
    size_t file = 0;
    size_t i = 0;

    for (; i < fen.size() && fen[i] != ' '; ++i) {
        const char c = fen[i];
        if (c == '/') {
            if (file != 8 || rank == 0) fail("wrong rank length");
            --rank;
            file = 0;
        } else if (c >= '1' && c <= '8') {
            file += static_cast<size_t>(c - '0');
            if (file > 8) fail("wrong rank length");
        } else {
            const bool black = c >= 'a';
            const size_t type = std::string_view("PNBRQK").find(black ? static_cast<char>(c - 'a' + 'A') : c);
            if (type == std::string_view::npos) fail("unknown piece");
            if (file > 7) fail("wrong rank length");
            if (position.piece_count == MAX_PIECES) fail("more than 32 pieces");

            const size_t square = rank * 8 + file;
            const size_t colour = black ? BLACK : WHITE;
            position.pieces[position.piece_count++] = {static_cast<uint8_t>(square), static_cast<uint8_t>(type),
                                                       static_cast<uint8_t>(colour)};
            if (type == KING) {
                ++kings[colour];
                position.king_square[colour] = square;
            }
            ++file;
        }
    }

    if (rank != 0 || file != 8) fail("wrong number of ranks");
    if (kings[WHITE] != 1 || kings[BLACK] != 1) fail("each side needs exactly one king");
    if (i + 1 >= fen.size() || (fen[i + 1] != 'w' && fen[i + 1] != 'b')) fail("missing side to move");
    position.side_to_move = fen[i + 1] == 'w' ? WHITE : BLACK;
    return position;
}

Sample make_sample(const Position &position, float score, float outcome) {
    Sample sample;
    sample.piece_count = position.piece_count;
    sample.side_to_move = position.side_to_move;
    sample.score = score;
    sample.outcome = outcome;
    for (size_t side = 0; side < 2; ++side) {
        for (size_t p = 0; p < position.piece_count; ++p) {
            const Piece &piece = position.pieces[p];
            sample.features[side][p] = static_cast<uint16_t>(
                feature_index(side, position.king_square[side], piece.type, piece.colour, piece.square));
        }
    }
    return sample;
}

} // namespace lightless
