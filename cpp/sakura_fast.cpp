// SakuraGo fast C++ core: bitboard rules, feature encoding, PUCT search.
// The neural net is evaluated through a Python callback; everything else runs
// natively with the GIL released.
#include <torch/extension.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

static constexpr int MAXN = 19;
static constexpr int MAXAREA = 361;
static constexpr int POLICY = 362;
static constexpr int PASS_PID = 361;

using B = std::bitset<MAXAREA>;

struct Geom {
    int w = 19, h = 19, area = 361;
    B full, left, right;
};

static Geom GEOM[20][20];
static bool GEOM_READY = false;

static void init_geom() {
    if (GEOM_READY) return;
    for (int w = 2; w <= MAXN; ++w) {
        for (int h = 2; h <= MAXN; ++h) {
            Geom& g = GEOM[w][h];
            g.w = w;
            g.h = h;
            g.area = w * h;
            g.full.reset();
            for (int i = 0; i < g.area; ++i) g.full.set(i);
            g.left.reset();
            g.right.reset();
            for (int y = 0; y < h; ++y) {
                g.left.set(y * w);
                g.right.set(y * w + w - 1);
            }
        }
    }
    GEOM_READY = true;
}

inline B nbr(const Geom& g, const B& b) {
    return ((b & ~g.left) >> 1) | ((b & ~g.right) << 1) | (b >> g.w) | ((b << g.w) & g.full);
}

inline int first_bit(const B& b) {
    for (int i = 0; i < MAXAREA; ++i)
        if (b.test(i)) return i;
    return -1;
}

struct Group {
    B grp;
    int libs;
};

inline Group group_libs(const Geom& g, const B& own, const B& opp, int start) {
    B grp, frontier;
    grp.set(start);
    frontier.set(start);
    while (true) {
        B nw = nbr(g, frontier) & own & ~grp;
        if (nw.none()) break;
        grp |= nw;
        frontier = nw;
    }
    B libs = nbr(g, grp) & ~(own | opp) & g.full;
    return {grp, (int)libs.count()};
}

inline int move_to_policy(int move, int w, int area) {
    if (move >= area) return PASS_PID;
    return (move / w) * 19 + (move % w);
}

inline int policy_to_move(int pid, int w, int area) {
    if (pid >= 361) return area;
    return (pid / 19) * w + (pid % 19);
}

struct Board {
    int w = 19;
    int h = 19;
    int area = 361;
    int max_moves = 722;
    B black, white;
    int player = 0;
    int ko = -1;
    int passes = 0;
    int move_count = 0;
    int ko_rule = 0;  // 0 simple, 1 positional, 2 situational
    bool multi_stone_suicide = false;
    int scoring_rule = 0;  // 0 area, 1 territory
    int tax_rule = 0;      // 0 none, 1 seki, 2 all
    bool has_button = false;
    bool friendly_pass_ok = true;
    bool button_used = false;
    int button_owner = -1;
    int prisoners_black = 0;
    int prisoners_white = 0;
    std::array<int, 8> last{};
    int nlast = 0;

    Board() { init_geom(); }
    Board(int w_, int h_, int max_moves_ = 0)
        : w(w_), h(h_), max_moves(max_moves_ > 0 ? max_moves_ : 2 * w_ * h_) {
        init_geom();
        area = w * h;
    }

    static Board from_state(int w, int h, py::bytes black_bytes, py::bytes white_bytes, int player, int ko,
                            int passes, int move_count, std::vector<int> last_moves, int max_moves,
                            int ko_rule, bool multi_stone_suicide, int scoring_rule, int tax_rule,
                            bool has_button, bool friendly_pass_ok, bool button_used,
                            int button_owner, int prisoners_black, int prisoners_white) {
        init_geom();
        Board b(w, h, max_moves);
        std::string sb = black_bytes, sw = white_bytes;
        for (int i = 0; i < b.area; ++i) {
            if ((i / 8) < (int)sb.size() && ((sb[i / 8] >> (i % 8)) & 1)) b.black.set(i);
            if ((i / 8) < (int)sw.size() && ((sw[i / 8] >> (i % 8)) & 1)) b.white.set(i);
        }
        b.player = player;
        b.ko = ko;
        b.passes = passes;
        b.move_count = move_count;
        b.nlast = std::min((int)last_moves.size(), 8);
        for (int i = 0; i < b.nlast; ++i) b.last[i] = last_moves[last_moves.size() - b.nlast + i];
        b.ko_rule = ko_rule;
        b.multi_stone_suicide = multi_stone_suicide;
        b.scoring_rule = scoring_rule;
        b.tax_rule = tax_rule;
        b.has_button = has_button;
        b.friendly_pass_ok = friendly_pass_ok;
        b.button_used = button_used;
        b.button_owner = button_owner;
        b.prisoners_black = prisoners_black;
        b.prisoners_white = prisoners_white;
        return b;
    }

    void push_last(int m) {
        if (nlast < 8) {
            last[nlast++] = m;
        } else {
            for (int i = 1; i < 8; ++i) last[i - 1] = last[i];
            last[7] = m;
        }
    }

    bool terminal() const { return passes >= 2 || move_count >= max_moves; }

    bool any_atari() const {
        const Geom& g = GEOM[w][h];
        for (int color = 0; color < 2; ++color) {
            B stones = color == 0 ? black : white;
            B other = color == 0 ? white : black;
            B rem = stones;
            while (rem.any()) {
                int s = first_bit(rem);
                Group grp = group_libs(g, stones, other, s);
                if (grp.libs == 1) return true;
                rem &= ~grp.grp;
            }
        }
        return false;
    }

    bool can_pass(bool no_legal_moves = false) const {
        if (friendly_pass_ok) return true;
        if ((black | white) == GEOM[w][h].full) return true;
        if (no_legal_moves) return true;
        if (legal_mask().none()) return true;
        return !any_atari();
    }

    bool play(int move, Board& out) const {
        const Geom& g = GEOM[w][h];
        if (move == area) {
            if (!can_pass()) return false;
            out = *this;
            out.player = 1 - player;
            out.ko = -1;
            out.move_count = move_count + 1;
            if (has_button && scoring_rule == 0 && !button_used) {
                out.button_used = true;
                out.button_owner = player;
                out.passes = 0;
            } else {
                out.passes = passes + 1;
            }
            out.push_last(move);
            return true;
        }
        if (move < 0 || move >= area) return false;
        if ((black | white).test(move)) return false;
        if (move == ko) return false;

        B bit;
        bit.set(move);
        B own = player == 0 ? black : white;
        B opp = player == 0 ? white : black;
        B captured;
        B rem = nbr(g, bit) & opp;
        while (rem.any()) {
            int s = first_bit(rem);
            Group grp = group_libs(g, opp, own | bit, s);
            if (grp.libs == 0) captured |= grp.grp;
            rem &= ~grp.grp;
        }
        B own2 = own | bit;
        B opp2 = opp & ~captured;
        Group grp = group_libs(g, own2, opp2, move);
        int self_captured = 0;
        if (grp.libs == 0 && captured.none()) {
            if ((int)grp.grp.count() <= 1 || !multi_stone_suicide) return false;
            self_captured = (int)grp.grp.count();
            own2 &= ~grp.grp;
        }

        int nko = -1;
        if (captured.count() == 1 && grp.grp == bit && grp.libs == 1) {
            nko = first_bit(captured);
        }
        out = *this;
        if (player == 0) {
            out.black = own2;
            out.white = opp2;
            out.prisoners_black += (int)captured.count();
            out.prisoners_white += self_captured;
        } else {
            out.white = own2;
            out.black = opp2;
            out.prisoners_white += (int)captured.count();
            out.prisoners_black += self_captured;
        }
        out.player = 1 - player;
        out.ko = nko;
        out.passes = 0;
        out.move_count = move_count + 1;
        out.push_last(move);
        return true;
    }

    B legal_mask() const {
        const Geom& g = GEOM[w][h];
        B empties = g.full & ~(black | white);
        if (ko >= 0) empties.reset(ko);
        B safe = empties & nbr(g, empties);
        B mask = safe;
        B unsafe = empties & ~safe;
        while (unsafe.any()) {
            int m = first_bit(unsafe);
            Board tmp;
            if (play(m, tmp)) mask.set(m);
            unsafe.reset(m);
        }
        return mask;
    }

    std::pair<double, std::array<int8_t, MAXAREA>> score(double komi) const {
        const Geom& g = GEOM[w][h];
        B b = black, w = white;
        B empties = g.full & ~(b | w);
        int terr_b = 0, terr_w = 0;
        B owned_b, owned_w;
        while (empties.any()) {
            int s = first_bit(empties);
            B region, frontier;
            region.set(s);
            frontier.set(s);
            while (true) {
                B nw = nbr(g, frontier) & empties & ~region;
                if (nw.none()) break;
                region |= nw;
                frontier = nw;
            }
            B border = nbr(g, region) & (b | w);
            bool hb = (border & b).any(), hw = (border & w).any();
            if (border.any() && (hb != hw)) {
                if (hb) {
                    terr_b += (int)region.count();
                    owned_b |= region;
                } else {
                    terr_w += (int)region.count();
                    owned_w |= region;
                }
            }
            empties &= ~region;
        }
        double black_score, white_score;
        if (scoring_rule == 0) {
            black_score = (double)(b.count() + terr_b);
            white_score = (double)(w.count() + terr_w);
        } else {
            black_score = (double)(terr_b + prisoners_black);
            white_score = (double)(terr_w + prisoners_white);
        }
        if (tax_rule == 2) {
            for (int color = 0; color < 2; ++color) {
                B stones = color == 0 ? b : w;
                B other = color == 0 ? w : b;
                B rem = stones;
                while (rem.any()) {
                    int s = first_bit(rem);
                    Group grp = group_libs(g, stones, other, s);
                    if (color == 0) black_score -= 2.0;
                    else white_score -= 2.0;
                    rem &= ~grp.grp;
                }
            }
        }
        if (has_button && scoring_rule == 0) {
            if (button_owner == 0) black_score += 0.5;
            else if (button_owner == 1) white_score += 0.5;
        }
        double diff = black_score - white_score - komi;
        std::array<int8_t, MAXAREA> own{};
        for (int i = 0; i < area; ++i) {
            if (b.test(i)) own[i] = 1;
            else if (w.test(i)) own[i] = -1;
            else if (owned_b.test(i)) own[i] = 1;
            else if (owned_w.test(i)) own[i] = -1;
        }
        return {diff, own};
    }

    std::string ascii() const {
        std::string s;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                int i = y * w + x;
                if (black.test(i)) s += 'X';
                else if (white.test(i)) s += 'O';
                else if (ko == i) s += 'k';
                else s += '.';
            }
            s += '\n';
        }
        return s;
    }
};

struct SearchConfig {
    int visits = 100;
    float c_puct = 1.1f;
    float c_fpu = 0.2f;
    float forced_k = 2.0f;
    float dirichlet_weight = 0.25f;
    int top_k = 48;
    int root_top_k = 64;
    bool prune_targets = true;
    float komi = 7.5f;
    int input_size = 19;
    int min_pass_move = 0;
    bool use_transposition = false;
};

static float cfg_f(py::dict& d, const char* k, float def) {
    if (!d.contains(k) || d[k].is_none()) return def;
    return d[k].cast<float>();
}
static int cfg_i(py::dict& d, const char* k, int def) {
    if (!d.contains(k) || d[k].is_none()) return def;
    return d[k].cast<int>();
}
static bool cfg_b(py::dict& d, const char* k, bool def) {
    if (!d.contains(k) || d[k].is_none()) return def;
    return d[k].cast<bool>();
}

struct Node {
    Board board;
    float prior = 0.0f;
    int n = 0;
    float w = 0.0f;
    bool expanded = false;
    bool terminal = false;
    bool noise_applied = false;
    float term_value = 0.0f;
    std::vector<int16_t> moves;
    std::vector<float> priors;
    std::vector<int32_t> cn;
    std::vector<float> cw;
    std::vector<std::shared_ptr<Node>> children;
    std::vector<float> raw_policy;

    explicit Node(const Board& b) : board(b) {}
};

class FastSearch {
public:
    FastSearch(const Board& board, py::function eval_fn, py::dict cfg, uint64_t seed,
               uintptr_t feat_ptr = 0, uintptr_t glob_ptr = 0, uintptr_t logits_ptr = 0,
               uintptr_t value_ptr = 0, uintptr_t ready_ptr = 0, uintptr_t model_ptr = 0,
               int wid = 0)
        : eval_fn_(eval_fn) {
        feat_ = reinterpret_cast<uint8_t*>(feat_ptr);
        glob_ = reinterpret_cast<float*>(glob_ptr);
        logits_ = reinterpret_cast<float*>(logits_ptr);
        value_ptr_ = reinterpret_cast<float*>(value_ptr);
        ready_ = reinterpret_cast<volatile int*>(ready_ptr);
        model_ = reinterpret_cast<int*>(model_ptr);
        wid_ = wid;
        native_ = feat_ && glob_ && logits_ && value_ptr_ && ready_;
        py::dict s = cfg.contains("search") ? cfg["search"].cast<py::dict>() : py::dict();
        py::dict bc = cfg.contains("board") ? cfg["board"].cast<py::dict>() : py::dict();
        cfg_.visits = cfg_i(s, "full_visits", 100);
        cfg_.c_puct = cfg_f(s, "c_puct", 1.1f);
        cfg_.c_fpu = cfg_f(s, "c_fpu", 0.2f);
        cfg_.forced_k = cfg_f(s, "forced_k", 2.0f);
        cfg_.dirichlet_weight = cfg_f(s, "dirichlet_weight", 0.25f);
        cfg_.top_k = cfg_i(s, "top_k", 48);
        cfg_.root_top_k = cfg_i(s, "root_top_k", 64);
        cfg_.prune_targets = cfg_b(s, "prune_targets", true);
        cfg_.min_pass_move = cfg_i(s, "min_pass_move", 0);
        cfg_.use_transposition = cfg_b(s, "use_transposition", false);
        cfg_.komi = cfg_f(bc, "komi", 7.5f);
        if (cfg.contains("net")) {
            py::dict nc = cfg["net"].cast<py::dict>();
            cfg_.input_size = cfg_i(nc, "input_size", 19);
        }
        rng_.seed(seed);
        root_ = std::make_shared<Node>(board);
        if (cfg_.use_transposition) tt_[state_key(board)] = root_;
    }

    void reset(const Board& board) {
        tt_.clear();
        root_ = std::make_shared<Node>(board);
        if (cfg_.use_transposition) tt_[state_key(board)] = root_;
    }

    void run(int visits, bool add_noise, bool forced) {
        if (root_->terminal) return;
        while (root_->n < visits) {
            playout(forced);
            if (add_noise && !root_->noise_applied && root_->expanded && !root_->terminal) {
                apply_noise(root_.get());
            }
        }
        if (add_noise && !root_->noise_applied && root_->expanded && !root_->terminal) {
            apply_noise(root_.get());
        }
    }

    void evaluate_root() {
        if (!root_->expanded && !root_->terminal) playout(false);
    }

    py::array_t<float> policy_target() {
        std::vector<double> counts(root_->cn.begin(), root_->cn.end());
        int k = (int)counts.size();
        if (cfg_.prune_targets && k > 0) {
            int best = 0;
            for (int i = 1; i < k; ++i)
                if (counts[i] > counts[best]) best = i;
            double total = std::max(root_->n, 1);
            for (int i = 0; i < k; ++i) {
                if (i == best) continue;
                double nf = std::sqrt(std::max(0.0f, cfg_.forced_k * root_->priors[i] * (float)total));
                double excess = std::max(0.0, counts[i] - 1.0);
                counts[i] -= std::min(excess, nf);
            }
            for (int i = 0; i < k; ++i)
                if (counts[i] <= 0.5) counts[i] = 0.0;
        }
        double sum = 0;
        for (double c : counts) sum += c;
        py::array_t<float> out(POLICY);
        auto* p = out.mutable_data();
        std::fill(p, p + POLICY, 0.0f);
        if (sum <= 0) {
            int bi = 0;
            for (int i = 1; i < k; ++i)
                if (root_->priors[i] > root_->priors[bi]) bi = i;
            if (k > 0) p[move_to_policy(root_->moves[bi], root_->board.w, root_->board.area)] = 1.0f;
            return out;
        }
        for (int i = 0; i < k; ++i) {
            if (counts[i] > 0)
                p[move_to_policy(root_->moves[i], root_->board.w, root_->board.area)] = (float)(counts[i] / sum);
        }
        return out;
    }

    int select_move(float temperature) {
        int k = (int)root_->cn.size();
        if (k == 0) return root_->board.area;
        if (temperature <= 0.02f) {
            int bi = 0;
            for (int i = 1; i < k; ++i)
                if (root_->cn[i] > root_->cn[bi]) bi = i;
            return root_->moves[bi];
        }
        std::vector<double> weights(k);
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            double c = std::max(1e-9, (double)root_->cn[i]);
            weights[i] = std::pow(c, 1.0 / std::max(temperature, 1e-3f));
            sum += weights[i];
        }
        std::discrete_distribution<int> dist(weights.begin(), weights.end());
        return root_->moves[dist(rng_)];
    }

    int sample_raw_policy(float temperature) {
        if (root_->raw_policy.empty()) evaluate_root();
        std::vector<double> w(POLICY);
        double sum = 0;
        for (int i = 0; i < POLICY; ++i) {
            double p = std::max(1e-12f, root_->raw_policy[i]);
            w[i] = temperature == 1.0f ? p : std::pow(p, 1.0 / std::max(temperature, 1e-3f));
            sum += w[i];
        }
        std::discrete_distribution<int> dist(w.begin(), w.end());
        return policy_to_move(dist(rng_), root_->board.w, root_->board.area);
    }

    bool advance(int move) {
        for (size_t i = 0; i < root_->moves.size(); ++i) {
            if (root_->moves[i] == move && root_->children[i]) {
                root_ = root_->children[i];
                return true;
            }
        }
        return false;
    }

    int root_n() const { return root_->n; }
    Board root_board() const { return root_->board; }

    int root_visits() const { return root_->n; }

    float root_value() const { return root_->n ? (float)(root_->w / root_->n) : 0.0f; }

    int move_visits(int move) const {
        for (int i = 0; i < (int)root_->moves.size(); ++i) {
            if ((int)root_->moves[i] == move) return (int)root_->cn[i];
        }
        return 0;
    }

    py::tuple debug_features() {
        py::array_t<uint8_t> feat({15, cfg_.input_size, cfg_.input_size});
        auto* p = feat.mutable_data();
        std::fill(p, p + 15 * cfg_.input_size * cfg_.input_size, 0);
        py::array_t<float> glob(14);
        encode(root_->board, p, glob.mutable_data());
        return py::make_tuple(feat, glob);
    }

    void set_model_id(int model_id) { model_id_ = model_id; }

private:
    std::pair<std::vector<float>, float> evaluate(Node& node) {
        if (native_) {
            const int planes = 15;
            const int stride = planes * cfg_.input_size * cfg_.input_size;
            uint8_t* p = feat_ + (size_t)wid_ * stride;
            std::fill(p, p + stride, 0);
            encode(node.board, p, glob_ + (size_t)wid_ * 14);
            if (model_) model_[wid_] = model_id_;
            ready_[wid_] = 1;
            while (ready_[wid_] != 2) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            if (ready_[wid_] < 0) throw std::runtime_error("inference server stopped");
            std::vector<float> out(POLICY);
            const float* lp = logits_ + (size_t)wid_ * POLICY;
            for (int i = 0; i < POLICY; ++i) out[i] = lp[i];
            float value = value_ptr_[wid_];
            ready_[wid_] = 0;
            return {out, value};
        }
        py::gil_scoped_acquire gil;
        py::array_t<uint8_t> feat({15, cfg_.input_size, cfg_.input_size});
        auto* p = feat.mutable_data();
        std::fill(p, p + 15 * cfg_.input_size * cfg_.input_size, 0);
        py::array_t<float> glob(14);
        encode(node.board, p, glob.mutable_data());
        py::object res = eval_fn_(feat, glob);
        py::tuple tup = res.cast<py::tuple>();
        py::array_t<float> logits = tup[0].cast<py::array_t<float>>();
        float value = tup[1].cast<float>();
        std::vector<float> out(POLICY);
        auto* lp = logits.data();
        for (int i = 0; i < POLICY; ++i) out[i] = lp[i];
        return {out, value};
    }

    void encode(const Board& b, uint8_t* out, float* glob) {
        const Geom& g = GEOM[b.w][b.h];
        int n = b.w;
        int area = b.area;
        // plane 0: on board
        for (int i = 0; i < area; ++i) {
            out[(i / b.w) * cfg_.input_size + (i % b.w)] = 1;
        }
        for (int i = 0; i < area; ++i) {
            int dst = (i / b.w) * cfg_.input_size + (i % b.w);
            if (b.player == 0) {
                if (b.black.test(i)) out[cfg_.input_size * cfg_.input_size + dst] = 1;
                if (b.white.test(i)) out[2 * cfg_.input_size * cfg_.input_size + dst] = 1;
            } else {
                if (b.white.test(i)) out[cfg_.input_size * cfg_.input_size + dst] = 1;
                if (b.black.test(i)) out[2 * cfg_.input_size * cfg_.input_size + dst] = 1;
            }
        }
        // liberties
        B own = b.player == 0 ? b.black : b.white;
        B opp = b.player == 0 ? b.white : b.black;
        for (int color = 0; color < 2; ++color) {
            B stones = color == 0 ? own : opp;
            B other = color == 0 ? opp : own;
            B rem = stones;
            while (rem.any()) {
                int s = first_bit(rem);
                Group grp = group_libs(g, stones, other, s);
                if (grp.libs >= 1 && grp.libs <= 3) {
                    int plane = 2 + grp.libs;
                    for (int i = 0; i < area; ++i)
                        if (grp.grp.test(i)) out[plane * cfg_.input_size * cfg_.input_size +
                                                 (i / n) * cfg_.input_size + (i % n)] = 1;
                }
                rem &= ~grp.grp;
            }
        }
        if (b.ko >= 0) {
            int dst = (b.ko / b.w) * cfg_.input_size + (b.ko % b.w);
            out[6 * cfg_.input_size * cfg_.input_size + dst] = 1;
        }
        for (int t = 0; t < b.nlast; ++t) {
            int m = b.last[t];
            if (m >= 0 && m < area) {
                int dst = (m / b.w) * cfg_.input_size + (m % b.w);
                out[(7 + t) * cfg_.input_size * cfg_.input_size + dst] = 1;
            }
        }
        glob[0] = cfg_.komi / 15.0f;
        glob[1] = b.w / 19.0f;
        glob[2] = b.move_count / (float)(2 * area);
        glob[3] = std::min(b.passes, 2) / 2.0f;
        glob[4] = b.ko_rule == 1 ? 1.0f : 0.0f;
        glob[5] = b.ko_rule == 2 ? 1.0f : 0.0f;
        glob[6] = b.multi_stone_suicide ? 1.0f : 0.0f;
        glob[7] = (float)(((int)std::llround(cfg_.komi * 2.0)) % 2);
        glob[8] = b.h / 19.0f;
        glob[9] = b.scoring_rule == 1 ? 1.0f : 0.0f;
        glob[10] = b.tax_rule == 1 ? 1.0f : 0.0f;
        glob[11] = b.tax_rule == 2 ? 1.0f : 0.0f;
        glob[12] = b.has_button ? 1.0f : 0.0f;
        glob[13] = b.friendly_pass_ok ? 1.0f : 0.0f;
    }

    float terminal_value(const Board& b) const {
        auto sc = b.score(cfg_.komi);
        if (sc.first == 0) return 0.0f;
        float v = sc.first > 0 ? 1.0f : -1.0f;
        return b.player == 0 ? v : -v;
    }

    float expand(Node& node, bool is_root) {
        Board& b = node.board;
        if (b.terminal()) {
            node.terminal = true;
            node.expanded = true;
            node.term_value = terminal_value(b);
            return node.term_value;
        }
        auto [logits, value] = evaluate(node);

        B legal = b.legal_mask();
        std::array<bool, POLICY> legal_arr{};
        B tmp = legal;
        while (tmp.any()) {
            int m = first_bit(tmp);
            legal_arr[move_to_policy(m, b.w, b.area)] = true;
            tmp.reset(m);
        }
        legal_arr[PASS_PID] = (b.can_pass(legal.none()) && b.move_count >= cfg_.min_pass_move) || legal.none();
        int legal_count = 0;
        for (bool x : legal_arr) legal_count += x ? 1 : 0;

        double mx = -1e30;
        for (int i = 0; i < POLICY; ++i) {
            if (!legal_arr[i]) logits[i] = -1e9f;
            if (logits[i] > mx) mx = logits[i];
        }
        std::vector<double> probs(POLICY);
        double sum = 0;
        for (int i = 0; i < POLICY; ++i) {
            probs[i] = std::exp((double)logits[i] - mx);
            sum += probs[i];
        }
        for (double& x : probs) x /= sum;
        node.raw_policy.assign(probs.begin(), probs.end());

        int k = std::min(is_root ? cfg_.root_top_k : cfg_.top_k, legal_count);
        k = std::max(k, 1);
        std::vector<int> idx;
        idx.reserve(POLICY);
        for (int i = 0; i < POLICY; ++i)
            if (legal_arr[i]) idx.push_back(i);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int c) { return probs[a] > probs[c]; });
        idx.resize(k);
        if (b.passes >= 1 && legal_arr[PASS_PID] &&
            std::find(idx.begin(), idx.end(), PASS_PID) == idx.end()) {
            idx.back() = PASS_PID;
        }
        std::sort(idx.begin(), idx.end(), [&](int a, int c) { return probs[a] > probs[c]; });

        node.moves.resize(k);
        node.priors.resize(k);
        node.cn.assign(k, 0);
        node.cw.assign(k, 0.0f);
        node.children.clear();
        node.children.resize(k);
        double psum = 0;
        for (int i = 0; i < k; ++i) {
            node.moves[i] = (int16_t)policy_to_move(idx[i], b.w, b.area);
            psum += probs[idx[i]];
        }
        for (int i = 0; i < k; ++i) node.priors[i] = (float)(probs[idx[i]] / psum);
        node.expanded = true;
        node.terminal = false;
        return value;
    }

    void apply_noise(Node* node) {
        if (node->noise_applied) return;
        int k = (int)node->priors.size();
        if (k == 0) return;
        int legal = 0;
        for (float p : node->priors) legal += p > 0 ? 1 : 0;
        float alpha = std::max(0.005f, 0.03f * 192.0f / std::max(1, legal));
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(k);
        double sum = 0;
        for (int i = 0; i < k; ++i) {
            noise[i] = gamma(rng_);
            sum += noise[i];
        }
        float w = cfg_.dirichlet_weight;
        double total = 0;
        for (int i = 0; i < k; ++i) {
            node->priors[i] = (1.0f - w) * node->priors[i] + w * (float)(noise[i] / sum);
            total += node->priors[i];
        }
        for (float& p : node->priors) p /= (float)total;
        node->noise_applied = true;
    }

    int select(Node* node, bool is_root, bool forced) {
        int k = (int)node->priors.size();
        int n = node->n;
        float sqrt_n = std::sqrt(std::max(n, 1));
        float c_fpu = (is_root && node->noise_applied) ? 0.0f : cfg_.c_fpu;
        double explored = 0;
        for (int i = 0; i < k; ++i)
            if (node->cn[i] > 0) explored += node->priors[i];
        float fpu = node->n ? node->w / node->n : 0.0f;
        fpu -= c_fpu * (float)std::sqrt(explored);

        if (forced && is_root && cfg_.forced_k > 0) {
            int best_i = -1;
            float best_p = -1.0f;
            for (int i = 0; i < k; ++i) {
                int ni = node->cn[i];
                if (ni == 0) continue;
                float need = std::sqrt(cfg_.forced_k * node->priors[i] * std::max(n, 1));
                if (ni < need && node->priors[i] > best_p) {
                    best_p = node->priors[i];
                    best_i = i;
                }
            }
            if (best_i >= 0) return best_i;
        }

        int best_i = 0;
        double best_score = -1e30;
        for (int i = 0; i < k; ++i) {
            int ni = node->cn[i];
            double q = ni ? (double)node->cw[i] / ni : (double)fpu;
            double score = q + cfg_.c_puct * node->priors[i] * sqrt_n / (1.0 + ni);
            if (score > best_score) {
                best_score = score;
                best_i = i;
            }
        }
        return best_i;
    }

    void playout(bool forced) {
        Node* node = root_.get();
        std::vector<std::pair<Node*, int>> path;
        float v = 0.0f;
        while (true) {
            if (node->terminal) {
                v = node->term_value;
                break;
            }
            if (!node->expanded) {
                v = expand(*node, node == root_.get());
                node->n = 1;
                node->w = v;
                break;
            }
            int i = select(node, node == root_.get(), forced);
            if (!node->children[i]) {
                Board nb;
                if (!node->board.play(node->moves[i], nb)) {
                    // Should not happen: legal moves are filtered on expansion.
                    node->cn[i] += 1;
                    node->cw[i] += 0.0f;
                    node->n += 1;
                    return;
                }
                auto child = get_node(nb);
                node->children[i] = child;
                path.emplace_back(node, i);
                Node* ch = child.get();
                if (ch->board.terminal()) {
                    ch->terminal = true;
                    ch->expanded = true;
                    ch->term_value = terminal_value(ch->board);
                    ch->n = 1;
                    ch->w = ch->term_value;
                    v = ch->term_value;
                    break;
                }
                node = ch;
                continue;
            }
            path.emplace_back(node, i);
            node = node->children[i].get();
        }

        while (!path.empty()) {
            auto [parent, idx] = path.back();
            path.pop_back();
            v = -v;
            parent->cn[idx] += 1;
            parent->cw[idx] += v;
            parent->n += 1;
            parent->w += v;
        }
    }

    std::shared_ptr<Node> get_node(const Board& board) {
        if (!cfg_.use_transposition) return std::make_shared<Node>(board);
        std::string key = state_key(board);
        auto it = tt_.find(key);
        if (it != tt_.end()) return it->second;
        auto node = std::make_shared<Node>(board);
        tt_[key] = node;
        return node;
    }

    std::string state_key(const Board& board) const {
        std::string k = board.black.to_string();
        k += board.white.to_string();
        k += std::to_string(board.player) + ",";
        k += std::to_string(board.ko) + ",";
        k += std::to_string(board.passes) + ",";
        k += std::to_string(board.move_count) + ",";
        k += std::to_string((int)board.button_used) + ",";
        k += std::to_string(board.button_owner) + ",";
        for (int i = 0; i < board.nlast; ++i) k += std::to_string(board.last[i]) + ",";
        return k;
    }

    std::shared_ptr<Node> root_;
    std::unordered_map<std::string, std::shared_ptr<Node>> tt_;
    py::function eval_fn_;
    uint8_t* feat_ = nullptr;
    float* glob_ = nullptr;
    float* logits_ = nullptr;
    float* value_ptr_ = nullptr;
    volatile int* ready_ = nullptr;
    int* model_ = nullptr;
    int wid_ = 0;
    int model_id_ = 0;
    bool native_ = false;
    SearchConfig cfg_;
    std::mt19937_64 rng_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<Board>(m, "Board")
        .def(py::init<int, int, int>(), py::arg("w"), py::arg("h"), py::arg("max_moves") = 0)
        .def_static("from_state", &Board::from_state, py::arg("w"), py::arg("h"), py::arg("black"), py::arg("white"),
                    py::arg("player"), py::arg("ko"), py::arg("passes"), py::arg("move_count"),
                    py::arg("last_moves"), py::arg("max_moves"), py::arg("ko_rule") = 0,
                    py::arg("multi_stone_suicide") = false, py::arg("scoring_rule") = 0,
                    py::arg("tax_rule") = 0, py::arg("has_button") = false,
                    py::arg("friendly_pass_ok") = true, py::arg("button_used") = false,
                    py::arg("button_owner") = -1, py::arg("prisoners_black") = 0,
                    py::arg("prisoners_white") = 0)
        .def("play", [](const Board& b, int move) {
            Board out;
            if (!b.play(move, out)) throw std::runtime_error("illegal move");
            return out;
        })
        .def("legal_mask", [](const Board& b) {
            B m = b.legal_mask();
            std::string out((b.area + 7) / 8, '\0');
            for (int i = 0; i < b.area; ++i)
                if (m.test(i)) out[i / 8] = (char)(out[i / 8] | (1 << (i % 8)));
            return py::bytes(out);
        })
        .def("score", [](const Board& b, double komi) {
            auto sc = b.score(komi);
            py::array_t<int8_t> own(b.area);
            auto* p = own.mutable_data();
            for (int i = 0; i < b.area; ++i) p[i] = sc.second[i];
            return py::make_tuple(sc.first, own);
        })
        .def("ascii", &Board::ascii)
        .def_property_readonly("terminal", &Board::terminal)
        .def_property_readonly("black", [](const Board& b) {
            std::string out(46, '\0');
            for (int i = 0; i < b.area; ++i)
                if (b.black.test(i)) out[i / 8] = (char)(out[i / 8] | (1 << (i % 8)));
            return py::bytes(out);
        })
        .def_property_readonly("white", [](const Board& b) {
            std::string out(46, '\0');
            for (int i = 0; i < b.area; ++i)
                if (b.white.test(i)) out[i / 8] = (char)(out[i / 8] | (1 << (i % 8)));
            return py::bytes(out);
        })
        .def_readonly("w", &Board::w)
        .def_readonly("h", &Board::h)
        .def_readonly("player", &Board::player)
        .def_readonly("passes", &Board::passes)
        .def_readonly("move_count", &Board::move_count)
        .def_readonly("ko", &Board::ko)
        .def_readonly("button_used", &Board::button_used)
        .def_readonly("button_owner", &Board::button_owner)
        .def_readonly("prisoners_black", &Board::prisoners_black)
        .def_readonly("prisoners_white", &Board::prisoners_white);

    py::class_<FastSearch>(m, "Search")
        .def(py::init<const Board&, py::function, py::dict, uint64_t, uintptr_t, uintptr_t,
                      uintptr_t, uintptr_t, uintptr_t, uintptr_t, int>(),
             py::arg("board"), py::arg("evaluator"), py::arg("cfg"), py::arg("seed") = 0,
             py::arg("feat_ptr") = 0, py::arg("glob_ptr") = 0, py::arg("logits_ptr") = 0,
             py::arg("value_ptr") = 0, py::arg("ready_ptr") = 0, py::arg("model_ptr") = 0,
             py::arg("wid") = 0)
        .def("set_model_id", &FastSearch::set_model_id)
        .def("root_visits", &FastSearch::root_visits)
        .def("root_value", &FastSearch::root_value)
        .def("move_visits", &FastSearch::move_visits)
        .def("debug_features", &FastSearch::debug_features)
        .def("run", &FastSearch::run, py::arg("visits"), py::arg("add_noise") = false,
             py::arg("forced") = true, py::call_guard<py::gil_scoped_release>())
        .def("evaluate_root", &FastSearch::evaluate_root, py::call_guard<py::gil_scoped_release>())
        .def("policy_target", &FastSearch::policy_target)
        .def("select_move", &FastSearch::select_move)
        .def("sample_raw_policy", &FastSearch::sample_raw_policy)
        .def("advance", &FastSearch::advance)
        .def("reset", &FastSearch::reset)
        .def_property_readonly("root_n", &FastSearch::root_n);
}
