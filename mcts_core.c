
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SIZE 13
#define NUM_CELLS 169
#define WIN_LEN 5
#define INITIAL_CAP 4096

static const int DIRS[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

typedef struct {
    int8_t cells[NUM_CELLS];
    int player;      /* 1 = black, -1 = white */
    int last_move;   /* -1 if none */
    int move_count;
    int winner;      /* 0 = none yet, 1 = black, -1 = white */
} Board;

typedef struct {
    float prior;
    float total_value;
    int visits;
    int first_child;
    int num_children;
    int move;
} Node;

typedef struct {
    Board board;
    Node* nodes;
    int capacity;
    int count;
    int root;
    int path[NUM_CELLS + 4];
    int path_len;
    Board leaf_board;
} MCTSTree;

static inline int check_win(const int8_t* cells, int move, int mark) {
    int r0 = move / SIZE;
    int c0 = move % SIZE;
    for (int d = 0; d < 4; ++d) {
        int dr = DIRS[d][0];
        int dc = DIRS[d][1];
        int cnt = 1;
        for (int s = -1; s <= 1; s += 2) {
            int r = r0 + dr * s;
            int c = c0 + dc * s;
            while (r >= 0 && r < SIZE && c >= 0 && c < SIZE && cells[r * SIZE + c] == mark) {
                cnt++;
                r += dr * s;
                c += dc * s;
            }
        }
        if (cnt >= WIN_LEN) return 1;
    }
    return 0;
}

/* Returns: 1 (black), -1 (white), 0 (draw), 2 (ongoing) */
static inline int board_outcome(const Board* b) {
    if (b->winner != 0) return b->winner;
    if (b->move_count >= NUM_CELLS) return 0;
    return 2;
}

static inline void board_init(Board* b) {
    memset(b->cells, 0, NUM_CELLS);
    b->player = 1;
    b->last_move = -1;
    b->move_count = 0;
    b->winner = 0;
}

static inline void board_apply(Board* b, int move) {
    b->cells[move] = (int8_t)b->player;
    b->last_move = move;
    b->move_count++;
    if (check_win(b->cells, move, b->player)) {
        b->winner = b->player;
    }
    b->player = -b->player;
}

/* Active candidates: empty cells within Chebyshev distance <= 2 of any stone.
 * On an empty board, restrict to the central 5x5 region (rows 4..8, cols 4..8). */
static inline int compute_candidates(const Board* b, uint8_t* mask) {
    memset(mask, 0, NUM_CELLS);
    int cnt = 0;
    if (b->move_count == 0) {
        for (int r = 4; r <= 8; ++r) {
            for (int c = 4; c <= 8; ++c) {
                mask[r * SIZE + c] = 1;
                cnt++;
            }
        }
        return cnt;
    }
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (b->cells[i] != 0) {
            int r0 = i / SIZE;
            int c0 = i % SIZE;
            int rmin = r0 - 2 < 0 ? 0 : r0 - 2;
            int rmax = r0 + 2 >= SIZE ? SIZE - 1 : r0 + 2;
            int cmin = c0 - 2 < 0 ? 0 : c0 - 2;
            int cmax = c0 + 2 >= SIZE ? SIZE - 1 : c0 + 2;
            for (int r = rmin; r <= rmax; ++r) {
                for (int c = cmin; c <= cmax; ++c) {
                    int idx = r * SIZE + c;
                    if (b->cells[idx] == 0 && !mask[idx]) {
                        mask[idx] = 1;
                        cnt++;
                    }
                }
            }
        }
    }
    if (cnt == 0) {
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (b->cells[i] == 0) {
                mask[i] = 1;
                cnt++;
            }
        }
    }
    return cnt;
}

/* 3 symmetric feature planes: [my stones, opponent stones, last move]. */
static inline void write_features(const Board* b, float* feat, uint8_t* legal) {
    memset(feat, 0, sizeof(float) * 3 * NUM_CELLS);
    int p = b->player;
    float* f0 = feat;
    float* f1 = feat + NUM_CELLS;
    float* f2 = feat + 2 * NUM_CELLS;

    for (int i = 0; i < NUM_CELLS; ++i) {
        int8_t m = b->cells[i];
        if (m == p) {
            f0[i] = 1.0f;
        } else if (m == -p) {
            f1[i] = 1.0f;
        }
    }
    if (b->last_move >= 0) {
        f2[b->last_move] = 1.0f;
    }
    compute_candidates(b, legal);
}

static void ensure_capacity(MCTSTree* t, int extra) {
    if (t->count + extra <= t->capacity) return;
    int new_cap = t->capacity;
    while (new_cap < t->count + extra) {
        new_cap *= 2;
    }
    Node* new_nodes = (Node*)realloc(t->nodes, sizeof(Node) * (size_t)new_cap);
    if (!new_nodes) return;
    t->nodes = new_nodes;
    t->capacity = new_cap;
}

static void init_root_node(MCTSTree* t) {
    t->count = 1;
    t->root = 0;
    t->nodes[0].prior = 1.0f;
    t->nodes[0].total_value = 0.0f;
    t->nodes[0].visits = 0;
    t->nodes[0].first_child = -1;
    t->nodes[0].num_children = 0;
    t->nodes[0].move = -1;
}

MCTSTree* tree_create(void) {
    MCTSTree* t = (MCTSTree*)malloc(sizeof(MCTSTree));
    if (!t) return NULL;
    board_init(&t->board);
    t->capacity = INITIAL_CAP;
    t->nodes = (Node*)malloc(sizeof(Node) * (size_t)t->capacity);
    if (!t->nodes) {
        free(t);
        return NULL;
    }
    init_root_node(t);
    t->path_len = 0;
    return t;
}

void tree_free(MCTSTree* t) {
    if (!t) return;
    free(t->nodes);
    free(t);
}

void tree_reset(MCTSTree* t) {
    board_init(&t->board);
    init_root_node(t);
    t->path_len = 0;
}

void tree_set_board(MCTSTree* t, const int8_t* cells, int player, int last_move, int move_count, int winner) {
    memcpy(t->board.cells, cells, NUM_CELLS);
    t->board.player = player;
    t->board.last_move = last_move;
    t->board.move_count = move_count;
    t->board.winner = winner;
    init_root_node(t);
    t->path_len = 0;
}

static void compact_subtree(MCTSTree* t, int old_root) {
    int q_cap = 1024;
    int* old_idx = (int*)malloc(sizeof(int) * (size_t)q_cap);
    int* new_idx = (int*)malloc(sizeof(int) * (size_t)q_cap);
    int head = 0, tail = 0;

    int new_cap = INITIAL_CAP;
    Node* new_nodes = (Node*)malloc(sizeof(Node) * (size_t)new_cap);
    int new_count = 1;

    new_nodes[0] = t->nodes[old_root];
    new_nodes[0].move = -1;
    new_nodes[0].first_child = -1;

    old_idx[tail] = old_root;
    new_idx[tail] = 0;
    tail++;

    while (head < tail) {
        int oi = old_idx[head];
        int ni = new_idx[head];
        head++;

        int fc = t->nodes[oi].first_child;
        int nc = t->nodes[oi].num_children;
        if (fc >= 0 && nc > 0) {
            if (new_count + nc > new_cap) {
                while (new_count + nc > new_cap) new_cap *= 2;
                new_nodes = (Node*)realloc(new_nodes, sizeof(Node) * (size_t)new_cap);
            }
            new_nodes[ni].first_child = new_count;
            new_nodes[ni].num_children = nc;
            for (int k = 0; k < nc; ++k) {
                int child_old = fc + k;
                int child_new = new_count++;
                new_nodes[child_new] = t->nodes[child_old];
                new_nodes[child_new].first_child = -1;
                if (t->nodes[child_old].first_child >= 0 && t->nodes[child_old].num_children > 0) {
                    if (tail >= q_cap) {
                        q_cap *= 2;
                        old_idx = (int*)realloc(old_idx, sizeof(int) * (size_t)q_cap);
                        new_idx = (int*)realloc(new_idx, sizeof(int) * (size_t)q_cap);
                    }
                    old_idx[tail] = child_old;
                    new_idx[tail] = child_new;
                    tail++;
                } else {
                    new_nodes[child_new].num_children = 0;
                }
            }
        } else {
            new_nodes[ni].first_child = -1;
            new_nodes[ni].num_children = 0;
        }
    }

    free(old_idx);
    free(new_idx);
    free(t->nodes);
    t->nodes = new_nodes;
    t->capacity = new_cap;
    t->count = new_count;
    t->root = 0;
}

int tree_play_move(MCTSTree* t, int move) {
    board_apply(&t->board, move);
    int found = -1;
    Node* r = &t->nodes[t->root];
    if (r->first_child >= 0) {
        for (int k = 0; k < r->num_children; ++k) {
            if (t->nodes[r->first_child + k].move == move) {
                found = r->first_child + k;
                break;
            }
        }
    }
    if (found >= 0) {
        compact_subtree(t, found);
    } else {
        init_root_node(t);
    }
    t->path_len = 0;
    return board_outcome(&t->board);
}

int tree_root_visits(const MCTSTree* t) {
    return t->nodes[t->root].visits;
}

float tree_root_value(const MCTSTree* t) {
    const Node* r = &t->nodes[t->root];
    return (r->visits > 0) ? (r->total_value / (float)r->visits) : 0.0f;
}

int tree_root_expanded(const MCTSTree* t) {
    return t->nodes[t->root].first_child >= 0 ? 1 : 0;
}

void tree_get_state(const MCTSTree* t, int8_t* cells_out, int* player_out, int* last_move_out, int* outcome_out) {
    memcpy(cells_out, t->board.cells, NUM_CELLS);
    *player_out = t->board.player;
    *last_move_out = t->board.last_move;
    *outcome_out = board_outcome(&t->board);
}

void tree_add_dirichlet_noise(MCTSTree* t, const float* noise, float eps) {
    Node* r = &t->nodes[t->root];
    if (r->first_child < 0 || r->num_children <= 0) return;
    float sum = 0.0f;
    for (int k = 0; k < r->num_children; ++k) sum += noise[k];
    if (sum <= 0.0f) return;
    for (int k = 0; k < r->num_children; ++k) {
        Node* c = &t->nodes[r->first_child + k];
        c->prior = (1.0f - eps) * c->prior + eps * (noise[k] / sum);
    }
}

void tree_get_policy(const MCTSTree* t, float* policy_out) {
    memset(policy_out, 0, sizeof(float) * NUM_CELLS);
    const Node* r = &t->nodes[t->root];
    if (r->first_child < 0 || r->num_children <= 0) return;
    float total = 0.0f;
    for (int k = 0; k < r->num_children; ++k) {
        total += (float)t->nodes[r->first_child + k].visits;
    }
    if (total <= 0.0f) {
        float inv = 1.0f / (float)r->num_children;
        for (int k = 0; k < r->num_children; ++k) {
            policy_out[t->nodes[r->first_child + k].move] = inv;
        }
        return;
    }
    for (int k = 0; k < r->num_children; ++k) {
        const Node* c = &t->nodes[r->first_child + k];
        policy_out[c->move] = (float)c->visits / total;
    }
}

static inline void backprop(MCTSTree* t, float value) {
    for (int i = t->path_len - 1; i >= 0; --i) {
        Node* n = &t->nodes[t->path[i]];
        n->total_value += value;
        n->visits += 1;
        value = -value;
    }
}

static inline void expand_node(MCTSTree* t, int node_idx, const Board* b, const float* priors) {
    uint8_t mask[NUM_CELLS];
    int legal_cnt = compute_candidates(b, mask);
    if (legal_cnt == 0) return;
    ensure_capacity(t, legal_cnt);
    int first = t->count;
    t->nodes[node_idx].first_child = first;
    t->nodes[node_idx].num_children = legal_cnt;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (mask[i]) {
            Node* c = &t->nodes[t->count++];
            c->prior = priors[i];
            c->total_value = 0.0f;
            c->visits = 0;
            c->first_child = -1;
            c->num_children = 0;
            c->move = i;
        }
    }
}

/*
 * Batch selection with FPU (First Play Urgency) reduction:
 * Unvisited children get parent_q - fpu_reduction (internal nodes) or
 * parent_q - 0.5 * fpu_reduction (root), focusing search depth on promising lines.
 */
int batch_select(
    MCTSTree** trees,
    int n_trees,
    float c_puct,
    float fpu_reduction,
    float* features_out,
    uint8_t* legal_out,
    int* eval_indices_out
) {
    int n_eval = 0;
    for (int i = 0; i < n_trees; ++i) {
        MCTSTree* t = trees[i];
        Board pos = t->board;
        int cur = t->root;
        int plen = 0;
        t->path[plen++] = cur;

        while (t->nodes[cur].first_child >= 0 && t->nodes[cur].num_children > 0) {
            int fc = t->nodes[cur].first_child;
            int nc = t->nodes[cur].num_children;
            int p_visits = t->nodes[cur].visits;
            float sqrt_p = sqrtf((float)(p_visits > 0 ? p_visits : 1));
            float parent_q = (p_visits > 0) ? (t->nodes[cur].total_value / (float)p_visits) : 0.0f;
            float red = (cur == t->root) ? (0.5f * fpu_reduction) : fpu_reduction;
            float fpu_val = parent_q - red;
            if (fpu_val < -1.0f) fpu_val = -1.0f;
            if (fpu_val > 1.0f) fpu_val = 1.0f;

            int best_child = fc;
            float best_score = -1e30f;
            for (int k = 0; k < nc; ++k) {
                Node* c = &t->nodes[fc + k];
                float q = (c->visits > 0) ? (-c->total_value / (float)c->visits) : fpu_val;
                float u = c_puct * c->prior * sqrt_p / (float)(1 + c->visits);
                float score = q + u;
                if (score > best_score) {
                    best_score = score;
                    best_child = fc + k;
                }
            }
            board_apply(&pos, t->nodes[best_child].move);
            cur = best_child;
            t->path[plen++] = cur;
        }
        t->path_len = plen;

        int outcome = board_outcome(&pos);
        if (outcome != 2) {
            backprop(t, (float)(outcome * pos.player));
        } else {
            t->leaf_board = pos;
            write_features(&pos, features_out + (size_t)n_eval * 3 * NUM_CELLS, legal_out + (size_t)n_eval * NUM_CELLS);
            eval_indices_out[n_eval] = i;
            n_eval++;
        }
    }
    return n_eval;
}

void batch_expand_and_backprop(
    MCTSTree** trees,
    const int* eval_indices,
    int n_eval,
    const float* policies,
    const float* values
) {
    for (int k = 0; k < n_eval; ++k) {
        MCTSTree* t = trees[eval_indices[k]];
        int leaf_idx = t->path[t->path_len - 1];
        expand_node(t, leaf_idx, &t->leaf_board, policies + (size_t)k * NUM_CELLS);
        backprop(t, values[k]);
    }
}

/* =========================================================================
 * Fast C VCF (Victory by Continuous Fours) Solver for razor-sharp play
 * ========================================================================= */

static int find_winning_moves(const int8_t* cells, int mark, int* out_moves, int max_out) {
    int cnt = 0;
    for (int i = 0; i < NUM_CELLS; ++i) {
        if (cells[i] == 0) {
            /* Temporarily test */
            if (check_win(cells, i, mark)) {
                if (cnt < max_out) out_moves[cnt] = i;
                cnt++;
            }
        }
    }
    return cnt;
}

/* Check if placing `mark` at `move` creates any 4-in-a-row threat(s).
 * Returns number of distinct winning reply squares created (0 = not a four,
 * 1 = closed/jump four forcing exact block at threats[0], >=2 = open/double four!). */
static int find_four_threats_after_move(int8_t* cells, int move, int mark, int* threats_out) {
    cells[move] = (int8_t)mark;
    int r0 = move / SIZE;
    int c0 = move % SIZE;
    int n_threats = 0;

    for (int d = 0; d < 4; ++d) {
        int dr = DIRS[d][0];
        int dc = DIRS[d][1];
        /* Scan empty squares within +/- 4 steps along this direction */
        for (int step = -4; step <= 4; ++step) {
            if (step == 0) continue;
            int r = r0 + dr * step;
            int c = c0 + dc * step;
            if (r < 0 || r >= SIZE || c < 0 || c >= SIZE) continue;
            int sq = r * SIZE + c;
            if (cells[sq] == 0) {
                /* Check if `mark` playing at `sq` completes 5 along this direction */
                int cnt = 1;
                for (int s = -1; s <= 1; s += 2) {
                    int rr = r + dr * s;
                    int cc = c + dc * s;
                    while (rr >= 0 && rr < SIZE && cc >= 0 && cc < SIZE && cells[rr * SIZE + cc] == mark) {
                        cnt++;
                        rr += dr * s;
                        cc += dc * s;
                    }
                }
                if (cnt >= WIN_LEN) {
                    int dup = 0;
                    for (int t = 0; t < n_threats; ++t) {
                        if (threats_out[t] == sq) { dup = 1; break; }
                    }
                    if (!dup) {
                        if (n_threats < 4) threats_out[n_threats] = sq;
                        n_threats++;
                    }
                }
            }
        }
    }

    cells[move] = 0;
    return n_threats;
}

typedef struct {
    int nodes;
    int max_nodes;
} VCFBudget;

static int vcf_dfs(int8_t* cells, int attacker, int depth, VCFBudget* budget) {
    if (depth <= 0 || budget->nodes >= budget->max_nodes) return -1;
    budget->nodes++;

    int defender = -attacker;
    int tmp[4];

    /* 1. Immediate 5-in-a-row win for attacker */
    if (find_winning_moves(cells, attacker, tmp, 4) > 0) {
        return tmp[0];
    }

    /* 2. Check if defender already has an immediate 5-in-a-row threat */
    int opp_wins = find_winning_moves(cells, defender, tmp, 4);
    if (opp_wins >= 2) {
        return -1; /* Cannot block two simultaneous winning threats */
    }

    /* Collect candidate four-creating moves for attacker */
    int cand_moves[NUM_CELLS];
    int cand_def[NUM_CELLS];
    int cand_cnt = 0;

    if (opp_wins == 1) {
        /* Attacker MUST play the forced block square; VCF continues only if this block also makes a 4 */
        int m = tmp[0];
        int threats[4];
        int nt = find_four_threats_after_move(cells, m, attacker, threats);
        if (nt >= 2) return m; /* Counter-open-4 / double-4 wins! */
        if (nt == 1) {
            cand_moves[0] = m;
            cand_def[0] = threats[0];
            cand_cnt = 1;
        }
    } else {
        /* Only inspect empty squares within distance 2 of attacker's stones */
        uint8_t near[NUM_CELLS];
        memset(near, 0, NUM_CELLS);
        for (int i = 0; i < NUM_CELLS; ++i) {
            if (cells[i] == attacker) {
                int r0 = i / SIZE, c0 = i % SIZE;
                int rmin = r0 - 2 < 0 ? 0 : r0 - 2;
                int rmax = r0 + 2 >= SIZE ? SIZE - 1 : r0 + 2;
                int cmin = c0 - 2 < 0 ? 0 : c0 - 2;
                int cmax = c0 + 2 >= SIZE ? SIZE - 1 : c0 + 2;
                for (int r = rmin; r <= rmax; ++r) {
                    for (int c = cmin; c <= cmax; ++c) {
                        int idx = r * SIZE + c;
                        if (cells[idx] == 0) near[idx] = 1;
                    }
                }
            }
        }
        for (int m = 0; m < NUM_CELLS; ++m) {
            if (!near[m]) continue;
            int threats[4];
            int nt = find_four_threats_after_move(cells, m, attacker, threats);
            if (nt >= 2) {
                return m; /* Open 4 or double 4 -> guaranteed win next turn! */
            }
            if (nt == 1) {
                cand_moves[cand_cnt] = m;
                cand_def[cand_cnt] = threats[0];
                cand_cnt++;
            }
        }
    }

    /* Try each forcing 4-move: defender is forced to block at cand_def[i] */
    for (int i = 0; i < cand_cnt; ++i) {
        int m = cand_moves[i];
        int def_sq = cand_def[i];
        cells[m] = (int8_t)attacker;
        /* If defender's forced block actually wins for defender, this line fails */
        int def_wins_immediately = check_win(cells, def_sq, defender);
        if (!def_wins_immediately) {
            cells[def_sq] = (int8_t)defender;
            int sub = vcf_dfs(cells, attacker, depth - 1, budget);
            cells[def_sq] = 0;
            if (sub >= 0) {
                cells[m] = 0;
                return m;
            }
        }
        cells[m] = 0;
    }

    return -1;
}

/*
 * Public C tactical & VCF entry point.
 * Returns:
 *   >= 0 : winning move (or forced block move if mode_out == 2)
 *   -1   : no immediate forced win/block found (let MCTS decide)
 * mode_out:
 *   1 = immediate win or VCF kill found!
 *   2 = forced immediate block against opponent 5-in-a-row
 *   0 = none
 */
int find_tactical_move(const int8_t* cells_in, int player, int max_vcf_depth, int max_nodes, int* mode_out) {
    int8_t cells[NUM_CELLS];
    memcpy(cells, cells_in, NUM_CELLS);
    int tmp[4];

    /* 1. Immediate 5-in-a-row win */
    if (find_winning_moves(cells, player, tmp, 4) > 0) {
        if (mode_out) *mode_out = 1;
        return tmp[0];
    }

    /* 2. Forced block against opponent immediate 5-in-a-row */
    int opp_wins = find_winning_moves(cells, -player, tmp, 4);
    if (opp_wins >= 1) {
        if (mode_out) *mode_out = 2;
        return tmp[0];
    }

    /* 3. Search our own VCF kill (iterative deepening 1..max_vcf_depth for shortest kill) */
    for (int d = 1; d <= max_vcf_depth; ++d) {
        VCFBudget budget = {0, max_nodes};
        int mv = vcf_dfs(cells, player, d, &budget);
        if (mv >= 0) {
            if (mode_out) *mode_out = 1;
            return mv;
        }
        if (budget.nodes >= budget.max_nodes) break;
    }

    if (mode_out) *mode_out = 0;
    return -1;
}

/* Check if opponent has a VCF kill from current board (if it were opponent's turn).
 * Used to filter/defend against opponent's VCF threats during play! */
int opponent_has_vcf(const int8_t* cells_in, int opponent, int max_vcf_depth, int max_nodes) {
    int8_t cells[NUM_CELLS];
    memcpy(cells, cells_in, NUM_CELLS);
    VCFBudget budget = {0, max_nodes};
    return vcf_dfs(cells, opponent, max_vcf_depth, &budget);
}
