"""13x13 Gomoku rules, C-accelerated MCTS (FPU + subtree reuse + 2-cell pruning), and C VCF solver."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import Callable

import numpy as np

SIZE = 13
NUM_CELLS = SIZE * SIZE
WIN_LEN = 5
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass(frozen=True)
class Board:
    cells: tuple[int, ...] = (0,) * NUM_CELLS
    player: int = 1
    last_move: int = -1
    move_count: int = 0
    winner: int | None = None

    def outcome(self) -> int | None:
        if self.winner is not None:
            return self.winner
        return 0 if self.move_count == NUM_CELLS else None

    def legal_moves(self) -> tuple[int, ...]:
        if self.outcome() is not None:
            return ()
        return tuple(i for i, mark in enumerate(self.cells) if mark == 0)

    def candidate_moves(self) -> tuple[int, ...]:
        """Empty squares within Chebyshev distance <= 2 of any stone (central 5x5 if empty)."""
        if self.outcome() is not None:
            return ()
        if self.move_count == 0:
            return tuple(r * SIZE + c for r in range(4, 9) for c in range(4, 9))
        mask = [False] * NUM_CELLS
        for idx, mark in enumerate(self.cells):
            if mark != 0:
                r0, c0 = divmod(idx, SIZE)
                for r in range(max(0, r0 - 2), min(SIZE, r0 + 3)):
                    row_off = r * SIZE
                    for c in range(max(0, c0 - 2), min(SIZE, c0 + 3)):
                        sq = row_off + c
                        if self.cells[sq] == 0:
                            mask[sq] = True
        cands = tuple(i for i, ok in enumerate(mask) if ok)
        return cands if cands else self.legal_moves()

    def play(self, move: int) -> "Board":
        if not (0 <= move < NUM_CELLS) or self.outcome() is not None or self.cells[move] != 0:
            raise ValueError(f"Illegal move: {move}")
        cells = self.cells[:move] + (self.player,) + self.cells[move + 1:]
        winner = self.player if self._is_win(cells, move, self.player) else None
        return Board(
            cells=cells,
            player=-self.player,
            last_move=move,
            move_count=self.move_count + 1,
            winner=winner,
        )

    @staticmethod
    def _is_win(cells: tuple[int, ...], move: int, mark: int) -> bool:
        r0, c0 = divmod(move, SIZE)
        for dr, dc in DIRECTIONS:
            count = 1
            for step in (1, -1):
                r, c = r0 + dr * step, c0 + dc * step
                while 0 <= r < SIZE and 0 <= c < SIZE and cells[r * SIZE + c] == mark:
                    count += 1
                    r += dr * step
                    c += dc * step
            if count >= WIN_LEN:
                return True
        return False

    def features_np(self) -> np.ndarray:
        """Return (3, 13, 13) symmetric float32 array: [my stones, opponent stones, last move]."""
        feat = np.zeros((3, SIZE, SIZE), dtype=np.float32)
        arr = np.asarray(self.cells, dtype=np.int8).reshape(SIZE, SIZE)
        feat[0] = (arr == self.player).astype(np.float32)
        feat[1] = (arr == -self.player).astype(np.float32)
        if self.last_move >= 0:
            r, c = divmod(self.last_move, SIZE)
            feat[2, r, c] = 1.0
        return feat


# ---------------------------------------------------------------------------
# C-accelerated MCTS & VCF backend (auto-compiles mcts_core.c -> libmcts.so)
# ---------------------------------------------------------------------------

_C_LIB: ctypes.CDLL | None = None
_C_TRIED = False


def load_c_mcts() -> ctypes.CDLL | None:
    """Load (and auto-compile if needed) libmcts.so. Returns None if unavailable."""
    global _C_LIB, _C_TRIED
    if _C_TRIED:
        return _C_LIB
    _C_TRIED = True

    base_dir = Path(__file__).resolve().parent
    c_src = base_dir / "mcts_core.c"
    so_path = base_dir / "libmcts.so"

    if c_src.is_file():
        need_build = (not so_path.is_file()) or (c_src.stat().st_mtime > so_path.stat().st_mtime)
        if need_build:
            try:
                res = subprocess.run(
                    ["gcc", "-O3", "-shared", "-fPIC", str(c_src), "-o", str(so_path), "-lm"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    print(f"[警告] gcc 编译 mcts_core.c 失败，将回退到纯 Python MCTS:\n{res.stderr}", flush=True)
                    return None
            except FileNotFoundError:
                return None

    if not so_path.is_file():
        return None

    lib = ctypes.CDLL(str(so_path))
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_float = ctypes.c_float
    c_int8_p = ctypes.POINTER(ctypes.c_int8)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_int_p = ctypes.POINTER(c_int)
    c_float_p = ctypes.POINTER(c_float)
    c_void_pp = ctypes.POINTER(c_void_p)

    lib.tree_create.argtypes = []
    lib.tree_create.restype = c_void_p
    lib.tree_free.argtypes = [c_void_p]
    lib.tree_free.restype = None
    lib.tree_reset.argtypes = [c_void_p]
    lib.tree_reset.restype = None
    lib.tree_set_board.argtypes = [c_void_p, c_int8_p, c_int, c_int, c_int, c_int]
    lib.tree_set_board.restype = None
    lib.tree_play_move.argtypes = [c_void_p, c_int]
    lib.tree_play_move.restype = c_int
    lib.tree_root_visits.argtypes = [c_void_p]
    lib.tree_root_visits.restype = c_int
    lib.tree_root_value.argtypes = [c_void_p]
    lib.tree_root_value.restype = c_float
    lib.tree_root_expanded.argtypes = [c_void_p]
    lib.tree_root_expanded.restype = c_int
    lib.tree_get_state.argtypes = [c_void_p, c_int8_p, c_int_p, c_int_p, c_int_p]
    lib.tree_get_state.restype = None
    lib.tree_add_dirichlet_noise.argtypes = [c_void_p, c_float_p, c_float]
    lib.tree_add_dirichlet_noise.restype = None
    lib.tree_get_policy.argtypes = [c_void_p, c_float_p]
    lib.tree_get_policy.restype = None
    lib.batch_select.argtypes = [c_void_pp, c_int, c_float, c_float, c_float_p, c_uint8_p, c_int_p]
    lib.batch_select.restype = c_int
    lib.batch_expand_and_backprop.argtypes = [c_void_pp, c_int_p, c_int, c_float_p, c_float_p]
    lib.batch_expand_and_backprop.restype = None
    lib.find_tactical_move.argtypes = [c_int8_p, c_int, c_int, c_int, c_int_p]
    lib.find_tactical_move.restype = c_int
    lib.opponent_has_vcf.argtypes = [c_int8_p, c_int, c_int, c_int]
    lib.opponent_has_vcf.restype = c_int

    _C_LIB = lib
    return _C_LIB


def find_vcf_move(board: Board, max_depth: int = 11, max_nodes: int = 40000) -> tuple[int, int]:
    """
    Call C tactical & VCF solver.
    Returns (move, mode):
      mode == 1: immediate 5-in-a-row win or forced VCF kill
      mode == 2: forced immediate block against opponent 5-in-a-row
      mode == 0: no immediate forced win/block (move == -1)
    """
    lib = load_c_mcts()
    if lib is None or board.outcome() is not None:
        return -1, 0
    cells = np.asarray(board.cells, dtype=np.int8)
    mode = ctypes.c_int(0)
    mv = int(
        lib.find_tactical_move(
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            board.player,
            max_depth,
            max_nodes,
            ctypes.byref(mode),
        )
    )
    return mv, mode.value


def check_opponent_vcf(board: Board, max_depth: int = 9, max_nodes: int = 15000) -> int:
    """Check if the side NOT to move (after a candidate reply) has a VCF kill. Returns winning move or -1."""
    lib = load_c_mcts()
    if lib is None or board.outcome() is not None:
        return -1
    cells = np.asarray(board.cells, dtype=np.int8)
    return int(
        lib.opponent_has_vcf(
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            board.player,
            max_depth,
            max_nodes,
        )
    )


class CTreePool:
    """Pool of C MCTSTree objects for fast batched self-play with subtree reuse and FPU."""

    def __init__(self, num_trees: int) -> None:
        lib = load_c_mcts()
        if lib is None:
            raise RuntimeError("无法加载 libmcts.so，请确保同目录下有 mcts_core.c 且系统已安装 gcc。")
        self.lib = lib
        self.num_trees = num_trees
        self.trees = [lib.tree_create() for _ in range(num_trees)]

        self.feat_buf = np.empty((num_trees, 3, SIZE, SIZE), dtype=np.float32)
        self.legal_buf = np.empty((num_trees, NUM_CELLS), dtype=np.uint8)
        self.eval_idx_buf = np.empty((num_trees,), dtype=np.int32)

    def close(self) -> None:
        for ptr in self.trees:
            if ptr:
                self.lib.tree_free(ptr)
        self.trees = []

    def __enter__(self) -> "CTreePool":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def set_board(self, idx: int, board: Board) -> None:
        cells = np.asarray(board.cells, dtype=np.int8)
        winner = 0 if board.winner is None else board.winner
        self.lib.tree_set_board(
            self.trees[idx],
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            board.player,
            board.last_move,
            board.move_count,
            winner,
        )

    def get_state(self, idx: int) -> tuple[bytes, int, int, int]:
        cells = np.empty((NUM_CELLS,), dtype=np.int8)
        player = ctypes.c_int()
        last_move = ctypes.c_int()
        outcome = ctypes.c_int()
        self.lib.tree_get_state(
            self.trees[idx],
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            ctypes.byref(player),
            ctypes.byref(last_move),
            ctypes.byref(outcome),
        )
        return cells.tobytes(), player.value, last_move.value, outcome.value

    def play_move(self, idx: int, move: int) -> int:
        return int(self.lib.tree_play_move(self.trees[idx], move))

    def root_visits(self, idx: int) -> int:
        return int(self.lib.tree_root_visits(self.trees[idx]))

    def root_value(self, idx: int) -> float:
        return float(self.lib.tree_root_value(self.trees[idx]))

    def root_expanded(self, idx: int) -> bool:
        return bool(self.lib.tree_root_expanded(self.trees[idx]))

    def add_dirichlet_noise(self, idx: int, np_rng: np.random.Generator, alpha: float = 0.2, eps: float = 0.25) -> None:
        noise = np_rng.gamma(alpha, 1.0, size=NUM_CELLS).astype(np.float32)
        self.lib.tree_add_dirichlet_noise(
            self.trees[idx],
            noise.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(eps),
        )

    def get_policy(self, idx: int) -> np.ndarray:
        policy = np.empty((NUM_CELLS,), dtype=np.float32)
        self.lib.tree_get_policy(
            self.trees[idx],
            policy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return policy

    def step_batch(
        self,
        active_indices: list[int],
        eval_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        c_puct: float = 1.5,
        fpu_reduction: float = 0.20,
    ) -> None:
        n = len(active_indices)
        if n == 0:
            return
        ptrs = (ctypes.c_void_p * n)(*(self.trees[i] for i in active_indices))
        n_eval = self.lib.batch_select(
            ptrs,
            n,
            ctypes.c_float(c_puct),
            ctypes.c_float(fpu_reduction),
            self.feat_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.legal_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.eval_idx_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        if n_eval > 0:
            policies, values = eval_fn(self.feat_buf[:n_eval], self.legal_buf[:n_eval])
            policies = np.ascontiguousarray(policies, dtype=np.float32)
            values = np.ascontiguousarray(values, dtype=np.float32)
            self.lib.batch_expand_and_backprop(
                ptrs,
                self.eval_idx_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                n_eval,
                policies.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )


class PersistentMCTSPlayer:
    """
    Match/play engine that keeps a C MCTS tree alive across the entire game (subtree reuse)
    and optionally combines neural MCTS with the C VCF tactical solver (offense + defense).
    """

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        simulations: int = 1200,
        c_puct: float = 1.5,
        fpu_reduction: float = 0.25,
        use_vcf: bool = True,
    ) -> None:
        self.eval_fn = eval_fn
        self.simulations = simulations
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.use_vcf = use_vcf
        self.pool = CTreePool(1) if load_c_mcts() is not None else None

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def reset(self, board: Board | None = None) -> None:
        if self.pool is not None:
            if board is None:
                self.pool.set_board(0, Board())
            else:
                self.pool.set_board(0, board)

    def notify_move(self, move: int) -> None:
        if self.pool is not None:
            self.pool.play_move(0, move)

    def choose_with_info(self, board: Board) -> tuple[int, float, str]:
        """Return (move, estimated_win_prob_0_to_1, tag)."""
        # 1. C VCF & immediate win/block check
        if self.use_vcf and load_c_mcts() is not None:
            mv, mode = find_vcf_move(board, max_depth=11, max_nodes=40000)
            if mode == 1 and mv >= 0:
                return mv, 0.999, "VCF必杀"
            if mode == 2 and mv >= 0:
                return mv, 0.50, "必防冲四"

        # 2. Neural-guided MCTS (reusing surviving subtree!)
        if self.pool is not None:
            if not self.pool.root_expanded(0):
                self.pool.step_batch([0], self.eval_fn, c_puct=self.c_puct, fpu_reduction=self.fpu_reduction)
            reused = max(0, self.pool.root_visits(0) - 1)
            need = max(self.simulations // 2, self.simulations - reused)
            for _ in range(need):
                self.pool.step_batch([0], self.eval_fn, c_puct=self.c_puct, fpu_reduction=self.fpu_reduction)
            policy = self.pool.get_policy(0)
            root_val = self.pool.root_value(0)
        else:
            policy = search_single(board, self.eval_fn, self.simulations, c_puct=self.c_puct)
            root_val = 0.0

        legal = board.legal_moves()
        ranked = sorted(legal, key=lambda m: float(policy[m]), reverse=True)
        chosen = ranked[0]
        tag = "MCTS"

        # 3. Opponent VCF defense guard: don't walk into an opponent's VCF kill!
        if self.use_vcf and load_c_mcts() is not None and board.move_count >= 6:
            if check_opponent_vcf(board.play(chosen), max_depth=9, max_nodes=12000) >= 0:
                # Try top MCTS candidates first to find a move that neutralizes opponent's VCF
                found_safe = -1
                for cand in ranked[1:25]:
                    if check_opponent_vcf(board.play(cand), max_depth=9, max_nodes=10000) < 0:
                        found_safe = cand
                        break
                # If still unsafe, scan all proximity candidates
                if found_safe < 0:
                    tried = set(ranked[:25])
                    for cand in board.candidate_moves():
                        if cand not in tried:
                            if check_opponent_vcf(board.play(cand), max_depth=9, max_nodes=8000) < 0:
                                found_safe = cand
                                break
                if found_safe >= 0:
                    chosen = found_safe
                    tag = "防对手VCF"

        win_prob = max(0.0, min(1.0, 0.5 * (root_val + 1.0)))
        return chosen, win_prob, tag


# ---------------------------------------------------------------------------
# Pure Python fallback for single-board search (e.g. Windows without gcc)
# ---------------------------------------------------------------------------

@dataclass
class _PyNode:
    prior: float = 1.0
    visits: int = 0
    total_value: float = 0.0
    children: dict[int, "_PyNode"] = field(default_factory=dict)

    def expand(self, board: Board, priors: np.ndarray) -> None:
        self.children = {move: _PyNode(float(priors[move])) for move in board.candidate_moves()}

    def score(self, parent_visits: int, fpu_val: float, c_puct: float = 1.5) -> float:
        value = -self.total_value / self.visits if self.visits else fpu_val
        return value + c_puct * self.prior * sqrt(parent_visits) / (1 + self.visits)


def search_single(
    board: Board,
    eval_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    simulations: int,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.25,
) -> np.ndarray:
    if load_c_mcts() is not None:
        with CTreePool(1) as pool:
            pool.set_board(0, board)
            for _ in range(simulations + 1):
                pool.step_batch([0], eval_fn, c_puct=c_puct, fpu_reduction=fpu_reduction)
            return pool.get_policy(0)

    root = _PyNode(visits=1)
    feat = board.features_np()[None, ...]
    cands = set(board.candidate_moves())
    legal = np.asarray([[i in cands for i in range(NUM_CELLS)]], dtype=np.uint8)
    priors, root_v = eval_fn(feat, legal)
    root.total_value = float(root_v[0])
    root.expand(board, priors[0])

    for _ in range(simulations):
        pos = board
        node = root
        path = [root]
        while node.children:
            pv = node.visits
            pq = node.total_value / pv if pv > 0 else 0.0
            fpu = max(-1.0, min(1.0, pq - (0.5 * fpu_reduction if node is root else fpu_reduction)))
            move, node = max(node.children.items(), key=lambda it: it[1].score(pv, fpu, c_puct))
            pos = pos.play(move)
            path.append(node)
        outcome = pos.outcome()
        if outcome is None:
            f = pos.features_np()[None, ...]
            cs = set(pos.candidate_moves())
            l = np.asarray([[i in cs for i in range(NUM_CELLS)]], dtype=np.uint8)
            p, v = eval_fn(f, l)
            node.expand(pos, p[0])
            val = float(v[0])
        else:
            val = float(outcome * pos.player)
        for n in reversed(path):
            n.total_value += val
            n.visits += 1
            val = -val

    policy = np.zeros((NUM_CELLS,), dtype=np.float32)
    total = sum(c.visits for c in root.children.values())
    if total > 0:
        for m, c in root.children.items():
            policy[m] = c.visits / total
    return policy
