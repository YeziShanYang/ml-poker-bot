// Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
// Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
//
// Fog of War rules: bitboards, pseudo-legal moves (there is no check), make-move and visibility.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fog {

typedef uint64_t u64;
enum { WHITE, BLACK };
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE };
enum { WK = 1, WQ = 2, BK = 4, BQ = 8 };

inline u64 bit(int s) { return 1ULL << s; }
inline int lsb(u64 b) { return __builtin_ctzll(b); }
inline int pop(u64& b) { int s = lsb(b); b &= b - 1; return s; }
inline int count(u64 b) { return __builtin_popcountll(b); }
inline int file_of(int s) { return s & 7; }
inline int rank_of(int s) { return s >> 3; }

const u64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;
const u64 RANK_1 = 0xFFULL;

struct Rng {  // xorshift64*
    u64 s = 0x9E3779B97F4A7C15ULL;
    void seed(u64 v) { s = v * 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL; if (!s) s = 1; for (int i = 0; i < 8; i++) next(); }
    u64 next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1DULL; }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// --- attack tables -------------------------------------------------------------------------
// Sliders use one 'ray minus blocked ray' lookup per direction, which needs no magic numbers.
struct Tables {
    u64 knight[64], king[64], pawn[2][64], ray[8][64], between[64][64];
    u64 zob[2][6][64], zob_ep[65], zob_castle[16], zob_side;
    Tables() {
        static const int df[8] = {0, 1, 1, 1, 0, -1, -1, -1}, dr[8] = {1, 1, 0, -1, -1, -1, 0, 1};
        static const int nf[8] = {1, 2, 2, 1, -1, -2, -2, -1}, nr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
        memset(this, 0, sizeof *this);
        for (int s = 0; s < 64; s++) {
            int f = file_of(s), r = rank_of(s);
            for (int d = 0; d < 8; d++) {
                int a = f + nf[d], b = r + nr[d];
                if (a >= 0 && a < 8 && b >= 0 && b < 8) knight[s] |= bit(b * 8 + a);
                a = f + df[d]; b = r + dr[d];
                if (a >= 0 && a < 8 && b >= 0 && b < 8) king[s] |= bit(b * 8 + a);
                u64 path = 0;
                for (; a >= 0 && a < 8 && b >= 0 && b < 8; a += df[d], b += dr[d]) {
                    between[s][b * 8 + a] = path;
                    path |= bit(b * 8 + a);
                }
                ray[d][s] = path;
            }
            for (int c = 0; c < 2; c++)
                for (int k = -1; k <= 1; k += 2) {
                    int a = f + k, b = r + (c == WHITE ? 1 : -1);
                    if (a >= 0 && a < 8 && b >= 0 && b < 8) pawn[c][s] |= bit(b * 8 + a);
                }
        }
        Rng g; g.seed(20261224);
        for (auto& c : zob) for (auto& p : c) for (u64& z : p) z = g.next();
        for (int i = 0; i < 64; i++) zob_ep[i] = g.next();
        for (int i = 1; i < 16; i++) zob_castle[i] = g.next();
        zob_side = g.next();
    }
};
extern const Tables T;

inline u64 ray_up(int d, int s, u64 occ) {  // directions whose squares increase: N, NE, E, NW
    u64 r = T.ray[d][s], b = r & occ;
    return b ? r ^ T.ray[d][lsb(b)] : r;
}
inline u64 ray_down(int d, int s, u64 occ) {
    u64 r = T.ray[d][s], b = r & occ;
    return b ? r ^ T.ray[d][63 - __builtin_clzll(b)] : r;
}
inline u64 rook_attacks(int s, u64 o) { return ray_up(0, s, o) | ray_up(2, s, o) | ray_down(4, s, o) | ray_down(6, s, o); }
inline u64 bishop_attacks(int s, u64 o) { return ray_up(1, s, o) | ray_up(7, s, o) | ray_down(3, s, o) | ray_down(5, s, o); }
inline u64 piece_attacks(int t, int s, u64 o) {
    switch (t) {
        case KNIGHT: return T.knight[s];
        case BISHOP: return bishop_attacks(s, o);
        case ROOK: return rook_attacks(s, o);
        case QUEEN: return bishop_attacks(s, o) | rook_attacks(s, o);
        case KING: return T.king[s];
    }
    return 0;
}

// --- moves ---------------------------------------------------------------------------------
struct Move {
    uint8_t from = 0, to = 0, promo = NONE;  // promo is a piece type
    bool operator==(const Move& m) const { return from == m.from && to == m.to && promo == m.promo; }
    bool ok() const { return from != to; }
};
struct MoveList {
    Move m[256];
    int n = 0;
    void add(int f, int t, int p = NONE) { m[n].from = uint8_t(f); m[n].to = uint8_t(t); m[n++].promo = uint8_t(p); }
    Move* begin() { return m; }
    Move* end() { return m + n; }
};
inline std::string uci(Move m) {
    std::string s = {char('a' + file_of(m.from)), char('1' + rank_of(m.from)), char('a' + file_of(m.to)), char('1' + rank_of(m.to))};
    if (m.promo != NONE) s += "pnbrqk"[m.promo];
    return s;
}
inline Move parse_uci(const std::string& s) {
    Move m;
    if (s.size() < 4) return m;
    m.from = uint8_t((s[1] - '1') * 8 + s[0] - 'a');
    m.to = uint8_t((s[3] - '1') * 8 + s[2] - 'a');
    if (s.size() > 4) m.promo = uint8_t(std::string("pnbrqk").find(s[4]));
    return m;
}

// --- position ------------------------------------------------------------------------------
struct Pos {
    u64 type[6], color[2];
    uint8_t sq[64];  // piece type on each square, NONE when empty
    uint8_t side, castle, ep, half;  // ep: the square a pawn just skipped, 64 when none

    u64 occ() const { return color[0] | color[1]; }
    u64 pieces(int c, int t) const { return type[t] & color[c]; }
    int king(int c) const { u64 k = pieces(c, KING); return k ? lsb(k) : -1; }
    int color_at(int s) const { return color[WHITE] & bit(s) ? WHITE : BLACK; }

    void clear() { memset(this, 0, sizeof *this); memset(sq, NONE, 64); ep = 64; }
    void put(int c, int t, int s) { type[t] |= bit(s); color[c] |= bit(s); sq[s] = uint8_t(t); }
    void remove(int s) { u64 b = ~bit(s); type[sq[s]] &= b; color[0] &= b; color[1] &= b; sq[s] = NONE; }

    u64 hash() const {
        u64 h = T.zob_castle[castle] ^ T.zob_ep[ep] ^ (side ? T.zob_side : 0);
        for (int c = 0; c < 2; c++)
            for (u64 b = color[c]; b;) { int s = pop(b); h ^= T.zob[c][sq[s]][s]; }
        return h;
    }

    // Squares attacked by color c.
    u64 attacks(int c) const {
        u64 o = occ(), a = 0, p = pieces(c, PAWN);
        a |= c == WHITE ? ((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9) : ((p & ~FILE_H) >> 7) | ((p & ~FILE_A) >> 9);
        for (u64 b = color[c] & ~p; b;) { int s = pop(b); a |= piece_attacks(sq[s], s, o); }
        return a;
    }
    // Pieces of color c attacking square s.
    u64 attackers(int c, int s, u64 o) const {
        return ((T.pawn[c ^ 1][s] & type[PAWN]) | (T.knight[s] & type[KNIGHT]) | (T.king[s] & type[KING]) |
                (bishop_attacks(s, o) & (type[BISHOP] | type[QUEEN])) | (rook_attacks(s, o) & (type[ROOK] | type[QUEEN]))) & color[c];
    }
    bool attacked(int c, int s) const {
        if ((T.knight[s] & type[KNIGHT] & color[c]) || (T.pawn[c ^ 1][s] & type[PAWN] & color[c]) || (T.king[s] & type[KING] & color[c])) return true;
        u64 o = occ(), q = type[QUEEN];
        return (bishop_attacks(s, o) & (type[BISHOP] | q) & color[c]) || (rook_attacks(s, o) & (type[ROOK] | q) & color[c]);
    }
    // Can color c take the other king?
    bool can_take_king(int c) const { int k = king(c ^ 1); return k >= 0 && attacked(c, k); }

    void generate(MoveList& l, bool captures_only = false) const {
        int us = side;
        u64 own = color[us], opp = color[us ^ 1], o = own | opp, target = captures_only ? opp : ~own;
        int up = us == WHITE ? 8 : -8, last = us == WHITE ? 7 : 0, home = us == WHITE ? 1 : 6;
        for (u64 b = pieces(us, PAWN); b;) {
            int s = pop(b), t = s + up;
            if (!(o & bit(t))) {
                if (rank_of(t) == last) promote(l, s, t);
                else if (!captures_only) {
                    l.add(s, t);
                    if (rank_of(s) == home && !(o & bit(t + up))) l.add(s, t + up);
                }
            }
            u64 c = T.pawn[us][s] & (opp | (ep < 64 ? bit(ep) : 0));
            while (c) { t = pop(c); if (rank_of(t) == last) promote(l, s, t); else l.add(s, t); }
        }
        for (u64 b = own & ~type[PAWN]; b;) {
            int s = pop(b);
            for (u64 a = piece_attacks(sq[s], s, o) & target; a;) l.add(s, pop(a));
        }
        if (!captures_only) {
            int k = us == WHITE ? 4 : 60, r = castle >> (us == WHITE ? 0 : 2);
            if ((r & 1) && !(o & (bit(k + 1) | bit(k + 2)))) l.add(k, k + 2);
            if ((r & 2) && !(o & (bit(k - 1) | bit(k - 2) | bit(k - 3)))) l.add(k, k - 2);
        }
    }
    static void promote(MoveList& l, int s, int t) { for (int p : {QUEEN, KNIGHT, ROOK, BISHOP}) l.add(s, t, p); }

    bool is_ep(Move m) const { return m.to == ep && sq[m.from] == PAWN && file_of(m.from) != file_of(m.to); }
    int captured(Move m) const { return is_ep(m) ? int(PAWN) : int(sq[m.to]); }

    void make(Move m) {
        int us = side, p = sq[m.from];
        half = uint8_t(std::min(half + 1, 200));
        if (is_ep(m)) { remove(m.to + (us == WHITE ? -8 : 8)); half = 0; }
        else if (sq[m.to] != NONE) { remove(m.to); half = 0; }
        remove(m.from);
        put(us, m.promo != NONE ? m.promo : p, m.to);
        ep = 64;
        if (p == PAWN) {
            half = 0;
            if (m.to - m.from == 16 || m.from - m.to == 16) {
                int e = (m.from + m.to) / 2;  // set only when a pawn can use it, so equal positions hash alike
                if (T.pawn[us][e] & pieces(us ^ 1, PAWN)) ep = uint8_t(e);
            }
        } else if (p == KING && (m.to - m.from == 2 || m.from - m.to == 2)) {
            int r = m.to > m.from ? m.from + 3 : m.from - 4, t = (m.from + m.to) / 2;
            remove(r);
            put(us, ROOK, t);
        }
        castle &= uint8_t(~(rights(m.from) | rights(m.to)));
        side ^= 1;
    }
    static int rights(int s) {
        switch (s) { case 0: return WQ; case 4: return WK | WQ; case 7: return WK; case 56: return BQ; case 60: return BK | BQ; case 63: return BK; }
        return 0;
    }

    // The squares color c sees: its pieces, everywhere they can move, and a pawn it can take en passant.
    u64 visible(int c) const {
        u64 own = color[c], opp = color[c ^ 1], o = own | opp, v = own, p = pieces(c, PAWN);
        u64 one = (c == WHITE ? p << 8 : p >> 8) & ~o;
        v |= one | ((c == WHITE ? (one & (RANK_1 << 16)) << 8 : (one & (RANK_1 << 40)) >> 8) & ~o);
        u64 cap = c == WHITE ? ((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9) : ((p & ~FILE_H) >> 7) | ((p & ~FILE_A) >> 9);
        v |= cap & opp;
        if (ep < 64 && side == c && (cap & bit(ep))) v |= bit(ep) | bit(ep + (c == WHITE ? -8 : 8));
        for (u64 b = own & ~p; b;) { int s = pop(b); v |= piece_attacks(sq[s], s, o); }
        return v;  // castling lands on squares the rook already sees
    }

    bool from_fen(const std::string& f) {
        clear();
        size_t i = 0;
        int r = 7, c = 0;
        for (; i < f.size() && f[i] != ' '; i++) {
            char x = f[i];
            if (x == '/') { r--; c = 0; }
            else if (x >= '1' && x <= '8') c += x - '0';
            else {
                size_t t = std::string("pnbrqk").find(char(x | 32));
                if (t == std::string::npos || r < 0 || c > 7) return false;
                put(x < 'a' ? WHITE : BLACK, int(t), r * 8 + c++);
            }
        }
        side = i + 1 < f.size() && f[i + 1] == 'b';
        for (i += 3; i < f.size() && f[i] != ' '; i++) {
            size_t k = std::string("KQkq").find(f[i]);
            if (k != std::string::npos) castle |= uint8_t(1 << k);
        }
        if (i + 2 < f.size() && f[i + 1] != '-') ep = uint8_t((f[i + 2] - '1') * 8 + f[i + 1] - 'a');
        i = f.find(' ', i + 1);
        if (i != std::string::npos) half = uint8_t(std::min(std::max(atoi(f.c_str() + i), 0), 200));
        return true;
    }
    std::string fen() const {
        std::string s;
        for (int r = 7; r >= 0; r--) {
            int e = 0;
            for (int c = 0; c < 8; c++) {
                int q = r * 8 + c;
                if (sq[q] == NONE) { e++; continue; }
                if (e) s += char('0' + e);
                e = 0;
                char x = "pnbrqk"[sq[q]];
                s += color_at(q) == WHITE ? char(x - 32) : x;
            }
            if (e) s += char('0' + e);
            if (r) s += '/';
        }
        s += side ? " b " : " w ";
        for (int k = 0; k < 4; k++) if (castle & (1 << k)) s += "KQkq"[k];
        if (!castle) s += '-';
        s += ' ';
        if (ep < 64) { s += char('a' + file_of(ep)); s += char('1' + rank_of(ep)); } else s += '-';
        return s + " " + std::to_string(half) + " 1";
    }
};

// What one side is shown before its move.
struct View {
    u64 seen = 0;
    uint8_t sq[64];       // type on seen squares, NONE when empty or unseen
    u64 own = 0, opp = 0;  // pieces on seen squares
    uint8_t castle = 0;    // own rights only
    uint8_t ep = 64;       // the legal moves show it even when the squares alone do not
    void of(const Pos& p, int c) {
        seen = p.visible(c);
        own = p.color[c];
        opp = p.color[c ^ 1] & seen;
        for (int s = 0; s < 64; s++) sq[s] = seen & bit(s) ? p.sq[s] : uint8_t(NONE);
        castle = p.castle & (c == WHITE ? 3 : 12);
        ep = p.ep;
    }
    bool matches(const Pos& p, int c) const {
        if (p.ep != ep || p.color[c] != own || (p.color[c ^ 1] & seen) != opp) return false;
        for (u64 b = own | opp; b;) { int s = pop(b); if (p.sq[s] != sq[s]) return false; }
        return p.visible(c) == seen;
    }
};

}  // namespace fog
