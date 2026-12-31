// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Two linear models, fitted by tools/fit.cpp and stored in weights.h:
//   move model   P(move | position), a softmax used to weight the opponent's hidden moves
//   evaluation   the log-odds of winning from a position both sides can see
// Each lists its features through a callback, so fitting and play cannot drift apart.
#pragma once
#include <cmath>

#include "board.h"

namespace fog {

const int VALUE[7] = {100, 300, 310, 500, 950, 0, 0};
inline int phase(const Pos& p) {  // 24 with every piece on the board, 0 with only pawns
    int n = count(p.type[KNIGHT] | p.type[BISHOP]) + 2 * count(p.type[ROOK]) + 4 * count(p.type[QUEEN]);
    return std::min(n, 24);
}
inline int flip(int c, int s) { return c == WHITE ? s : s ^ 56; }

// --- move model ----------------------------------------------------------------------------
enum {
    M_CAPTURE = 0,           // by victim type
    M_CAPTURE_HIGHER = 6,    // victim worth more than the piece taking it
    M_INTO_PAWN = 7,         // by mover: to a square an enemy pawn attacks
    M_INTO_SEEN = 13,        // by mover: to a square attacked by a piece the mover's side sees, undefended
    M_INTO_HIDDEN = 19,      // the same, but every attacker is hidden
    M_INTO_DEFENDED = 25,    // to an attacked square its own side defends
    M_FROM_SEEN = 31,        // by mover: leaves a square a seen piece attacks
    M_FROM_HIDDEN = 37,
    M_CASTLE_SHORT = 43, M_CASTLE_LONG, M_QUEEN, M_UNDERPROMOTE,
    M_CHECK = 47,            // by mover: attacks the enemy king
    M_CHECK_ANSWERED = 53,   // own king was attacked and no longer is: [attacker hidden, seen]
    M_CHECK_IGNORED = 55,
    M_KING_LINE = 57,        // by slider (bishop, rook, queen): reaches the king's line, blocked
    M_SQUARE = 60,           // [stage][type][square], arrival minus departure
    M_FREE = M_SQUARE + 3 * 6 * 64,  // by victim: captures a piece nothing seen defends
    M_RETAKE = M_FREE + 6,   // takes the piece that just moved: [it captured nothing, it captured]
    M_SAVE = M_RETAKE + 2,   // by mover: leaves a square where it was hanging
    M_GUARD = M_SAVE + 6,    // defends a piece that was hanging
    M_THREAT = M_GUARD + 1,  // by mover: attacks a seen piece that is worth more or undefended
    M_COVER = M_THREAT + 6,  // by type covered: newly defends an undefended piece of its own
    M_COVER_FAR = M_COVER + 6,  // ... that stands beyond its own half, where it is likely to be met
    M_DROP = M_COVER_FAR + 1,   // by type dropped: leaves the only defence of a piece
    M_DROP_FAR = M_DROP + 6,
    M_BACKED = M_DROP_FAR + 1,  // by mover: arrives on a square its own side defends, by [own half, beyond]
    M_BACKED_END = M_BACKED + 12,        // ... in the endgame, by mover
    M_CHECK_HIDDEN = M_BACKED_END + 6,   // by [endgame] and mover: a check from a square that king's side does not see
    M_AGAIN = M_CHECK_HIDDEN + 12,       // by mover: the piece that made its side's last move
    M_BACK = M_AGAIN + 6,                // ... back to where it came from: [that move took nothing, took]
    M_MOBILE = M_BACK + 2,               // by [endgame] and mover: squares attacked, after minus before, over 8
    M_OPENED = M_MOBILE + 12,            // by [endgame]: lines open to its own king, after minus before, over 8
    M_KEEP_KING = M_OPENED + 2,          // by [endgame]: own pawns next to the king, after minus before
    M_LEFT = M_KEEP_KING + 2,            // by type: an attacked, undefended piece it neither moves nor guards
    M_WORTH = M_LEFT + 6,                // what a capture search finds after the move, against the best move (belief.h)
    M_COUNT
};

// The move before: where it went and whether it took something. The side that lost the piece knows.
struct Last { int to = 64; bool took = false; };
// The move before that, by the side about to move.
struct Own { uint8_t from = 64, to = 64; bool took = false; };

struct MoveContext {
    int us, stage, enemy_king;
    Last last;
    Own own;
    u64 hanging, targets[6], held = 0, loose, single, far, holds[64];  // holds: what each piece attacks
    u64 enemy_pawn, enemy, enemy_seen, line_b = 0, line_r = 0, check[6] = {};
    bool in_check, checker_seen = false;
    explicit MoveContext(const Pos& p, Last before = Last(), Own previous = Own()) : last(before), own(previous) {
        us = p.side;
        int f = phase(p);
        stage = f >= 22 ? 2 : f >= 14 ? 0 : 1;
        u64 q = p.pieces(us ^ 1, PAWN), o = p.occ();
        enemy_pawn = us == BLACK ? ((q & ~FILE_A) << 7) | ((q & ~FILE_H) << 9) : ((q & ~FILE_H) >> 7) | ((q & ~FILE_A) >> 9);
        u64 seen = p.visible(us);
        enemy = enemy_seen = enemy_pawn;
        for (u64 b = p.color[us ^ 1] & ~q; b;) {
            int s = pop(b);
            u64 a = piece_attacks(p.sq[s], s, o);
            enemy |= a;
            if (seen & bit(s)) enemy_seen |= a;
        }
        u64 own = p.color[us], theirs = p.color[us ^ 1] & seen, twice = 0;
        for (u64 b = own; b;) {
            int s = pop(b);
            u64 a = holds[s] = p.sq[s] == PAWN ? T.pawn[us][s] : piece_attacks(p.sq[s], s, o);
            twice |= held & a;
            held |= a;
        }
        far = us == WHITE ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
        loose = own & ~held & ~p.type[KING];
        single = own & held & ~twice & ~p.type[KING];
        hanging = own & ~p.type[KING] & ((enemy_seen & ~held) | (enemy_pawn & ~p.type[PAWN]));
        for (int t = 0; t < 6; t++) {
            targets[t] = theirs & ~enemy_seen;
            for (int v = t + 1; v < KING; v++) if (VALUE[v] > VALUE[t] + 50) targets[t] |= theirs & p.type[v];
            targets[t] &= ~p.type[KING];
        }
        enemy_king = p.king(us ^ 1);
        int k = p.king(us);
        in_check = k >= 0 && (enemy & bit(k));
        if (in_check) checker_seen = p.attackers(us ^ 1, k, o) & seen;
        if (enemy_king >= 0) {
            check[PAWN] = T.pawn[us ^ 1][enemy_king];
            for (int t = KNIGHT; t < KING; t++) check[t] = piece_attacks(t, enemy_king, o);
            line_b = bishop_attacks(enemy_king, 0);
            line_r = rook_attacks(enemy_king, 0);
        }
    }
};

template <class F> inline void move_features(const Pos& p, const MoveContext& c, Move m, F f) {
    int t = p.sq[m.from], v = p.captured(m), us = c.us, to = m.promo != NONE ? m.promo : t, end = c.stage == 1;
    u64 b = bit(m.to);
    if (v != NONE) {
        f(M_CAPTURE + v, 1);
        if (v != KING && VALUE[v] > VALUE[t] + 50) f(M_CAPTURE_HIGHER, 1);
        if (!(c.enemy_seen & b)) f(M_FREE + v, 1);
        if (m.to == c.last.to) f(M_RETAKE + c.last.took, 1);
    }
    if (c.enemy_pawn & b) f(M_INTO_PAWN + t, 1);
    else if (c.enemy & b) {
        bool held = t != PAWN && count(p.attackers(us, m.to, p.occ())) > 1;
        f((held ? M_INTO_DEFENDED : c.enemy_seen & b ? M_INTO_SEEN : M_INTO_HIDDEN) + t, 1);
    }
    if (c.enemy & bit(m.from)) f((c.enemy_seen & bit(m.from) ? M_FROM_SEEN : M_FROM_HIDDEN) + t, 1);
    if (t == KING && m.to - m.from == 2) f(M_CASTLE_SHORT, 1);
    if (t == KING && m.from - m.to == 2) f(M_CASTLE_LONG, 1);
    if (m.promo != NONE) f(m.promo == QUEEN ? M_QUEEN : M_UNDERPROMOTE, 1);
    if (c.check[to] & b) {
        f(M_CHECK + to, 1);
        if (!(c.enemy & b)) f(M_CHECK_HIDDEN + 6 * end + to, 1);
    }
    else if ((to == BISHOP && (c.line_b & b)) || (to == ROOK && (c.line_r & b)) || (to == QUEEN && ((c.line_b | c.line_r) & b)))
        f(M_KING_LINE + to - BISHOP, 1);
    if (c.in_check) {
        Pos q = p;
        q.make(m);
        f((q.can_take_king(us ^ 1) ? M_CHECK_IGNORED : M_CHECK_ANSWERED) + c.checker_seen, 1);
    }
    if (c.hanging & bit(m.from)) f(M_SAVE + t, 1);
    u64 hit = to == PAWN ? T.pawn[us][m.to] : piece_attacks(to, m.to, p.occ() & ~bit(m.from));
    if (hit & c.hanging & ~bit(m.from)) f(M_GUARD, 1);
    if (hit & c.targets[to] & ~b) f(M_THREAT + to, 1);
    u64 cover = hit & c.loose & ~bit(m.from), drop = c.holds[m.from] & c.single & ~hit;
    if (cover & c.far) f(M_COVER_FAR, 1);
    if (drop & c.far) f(M_DROP_FAR, 1);
    while (cover) f(M_COVER + p.sq[pop(cover)], 1);
    while (drop) f(M_DROP + p.sq[pop(drop)], 1);
    // Defended by something other than itself.
    if ((c.held & b) && (!(c.holds[m.from] & b) || count(p.attackers(us, m.to, p.occ())) > 1)) {
        f(M_BACKED + (c.far & b ? 6 : 0) + t, 1);
        if (end) f(M_BACKED_END + t, 1);
    }
    if (m.from == c.own.to) {
        f(M_AGAIN + t, 1);
        if (m.to == c.own.from) f(M_BACK + c.own.took, 1);
    }
    f(M_MOBILE + 6 * end + t, float(count(hit & ~p.color[us]) - count(c.holds[m.from] & ~p.color[us])) / 8);
    if (t == KING) {
        u64 q = p.pieces(us, PAWN);
        int d = count(T.king[m.to] & q) - count(T.king[m.from] & q);
        if (d) f(M_KEEP_KING + end, float(d));
    } else if (int k = p.king(us); k >= 0) {
        u64 o = p.occ();
        int d = count(piece_attacks(QUEEN, k, (o & ~bit(m.from)) | b)) - count(piece_attacks(QUEEN, k, o));
        if (d) f(M_OPENED + end, float(d) / 8);
    }
    for (u64 h = p.color[us] & ~p.type[KING] & c.enemy & ~c.held & ~bit(m.from) & ~hit; h;) f(M_LEFT + p.sq[pop(h)], 1);
    int base = M_SQUARE + c.stage * 384;
    f(base + to * 64 + flip(us, m.to), 1);
    f(base + t * 64 + flip(us, m.from), -1);
}

// --- evaluation ----------------------------------------------------------------------------
enum {
    E_SQUARE = 0,           // [type][square]; fitted together with material
    E_MATERIAL = 384,
    E_PAIR = 390,
    E_MOBILITY = 391,       // by type, squares attacked and not held by own pieces, over 8
    E_KING_OPEN = 397,      // empty-board-style lines into the king, over 8
    E_KING_PAWNS = 398,     // own pawns next to the king
    E_KING_RING = 399,      // squares round the king the enemy attacks
    E_PASSED = 400,         // by rank
    E_ISOLATED = 408, E_DOUBLED, E_ROOK_OPEN, E_ROOK_SEMI,
    E_LOOSE = 412,          // own piece attacked and not defended, by type
    E_PAWN_HIT = 418,       // own piece attacked by a pawn
    E_VISION = 419,         // squares seen, over 16
    E_TEMPO = 420,
    E_COUNT = 421
};

// Calls f(index, value) once per feature, positive for white and negative for black.
template <class F> inline void eval_features(const Pos& p, F f) {
    u64 o = p.occ(), hit[2], pawn_hit[2];
    float mob[2][6] = {};
    for (int c = 0; c < 2; c++) {
        u64 q = p.pieces(c, PAWN);
        hit[c] = pawn_hit[c] = c == WHITE ? ((q & ~FILE_A) << 7) | ((q & ~FILE_H) << 9) : ((q & ~FILE_H) >> 7) | ((q & ~FILE_A) >> 9);
        u64 seen = p.color[c];
        for (u64 b = p.color[c] & ~q; b;) {
            int s = pop(b), t = p.sq[s];
            u64 a = piece_attacks(t, s, o);
            hit[c] |= a;
            seen |= a;
            if (t != KING) mob[c][t] += count(a & ~p.color[c]);
        }
        f(E_VISION, (c ? -1.f : 1.f) * count(seen) / 16);
    }
    for (int c = 0; c < 2; c++) {
        float g = c ? -1.f : 1.f;
        u64 own = p.color[c], pawns = p.pieces(c, PAWN), theirs = p.pieces(c ^ 1, PAWN);
        for (u64 b = own; b;) {
            int s = pop(b), t = p.sq[s];
            f(E_SQUARE + t * 64 + flip(c, s), g);
            if (t != KING) f(E_MATERIAL + t, g);
        }
        for (int t = KNIGHT; t < KING; t++) if (mob[c][t]) f(E_MOBILITY + t, g * mob[c][t] / 8);
        if (count(p.pieces(c, BISHOP)) > 1) f(E_PAIR, g);
        int k = p.king(c);
        if (k >= 0) {
            f(E_KING_OPEN, g * count(piece_attacks(QUEEN, k, o) & ~own) / 8);
            f(E_KING_PAWNS, g * count(T.king[k] & pawns));
            f(E_KING_RING, g * count(T.king[k] & hit[c ^ 1]));
        }
        for (u64 b = pawns; b;) {
            int s = pop(b), x = file_of(s), r = rank_of(flip(c, s));
            u64 file = FILE_A << x, near = (x ? FILE_A << (x - 1) : 0) | (x < 7 ? FILE_A << (x + 1) : 0);
            u64 ahead = c == WHITE ? (s < 56 ? ~0ULL << ((s | 7) + 1) : 0) : (s > 7 ? ~0ULL >> (64 - (s & 56)) : 0);
            if (!((file | near) & ahead & theirs)) f(E_PASSED + r, g);
            if (!(near & pawns)) f(E_ISOLATED, g);
            if (file & ahead & pawns) f(E_DOUBLED, g);
        }
        for (u64 b = p.pieces(c, ROOK); b;) {
            u64 file = FILE_A << file_of(pop(b));
            if (!(file & pawns)) f(file & theirs ? E_ROOK_SEMI : E_ROOK_OPEN, g);
        }
        for (u64 b = own & hit[c ^ 1] & ~hit[c]; b;) f(E_LOOSE + p.sq[pop(b)], g);
        u64 big = own & ~pawns & pawn_hit[c ^ 1];
        if (big) f(E_PAWN_HIT, g * count(big));
    }
    f(E_TEMPO, p.side ? -1.f : 1.f);
}

struct Weights {
    float move[M_COUNT];
    float eval[2][E_COUNT];  // [middlegame, endgame]
};
extern const Weights FITTED;  // weights.h

// The evaluation weights mixed ahead of time for each phase, so that a call adds up one table.
struct Evaluator {
    float mix[25][E_COUNT];
    explicit Evaluator(const Weights& w) {
        for (int h = 0; h < 25; h++)
            for (int i = 0; i < E_COUNT; i++) mix[h][i] = (w.eval[0][i] * float(h) + w.eval[1][i] * float(24 - h)) / 24;
    }
    // White's log-odds of winning.
    float operator()(const Pos& p) const {
        const float* w = mix[phase(p)];
        float s = 0;
        eval_features(p, [&](int i, float v) { s += v * w[i]; });
        return s;
    }
};

inline float move_score(const Pos& p, const MoveContext& c, Move m, const Weights& w) {
    float s = 0;
    move_features(p, c, m, [&](int i, float v) { s += v * w.move[i]; });
    return s;
}

}  // namespace fog
