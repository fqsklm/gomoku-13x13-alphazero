"""Command-line entry point for 13x13 Gomoku AlphaZero Pro (training, evaluation, play)."""

from __future__ import annotations

import argparse
from pathlib import Path
from random import Random

from game import DIRECTIONS, SIZE, Board, PersistentMCTSPlayer
from learning import PolicyValue, initial_model, load_checkpoint, resolve_device, train

COL_LABELS = "abcdefghijklm"


def _line_score_for_move(cells: tuple[int, ...], move: int, mark: int) -> int:
    """Evaluate tactical pattern strength (including jump-3 / jump-4) created by `mark` at `move`."""
    r0, c0 = divmod(move, SIZE)
    best = 0
    open_threes = 0
    fours = 0

    for dr, dc in DIRECTIONS:
        # Inspect 9-cell window centered at move: -4..+4
        line = []
        for s in range(-4, 5):
            r, c = r0 + dr * s, c0 + dc * s
            if s == 0:
                line.append(1)
            elif 0 <= r < SIZE and 0 <= c < SIZE:
                v = cells[r * SIZE + c]
                line.append(1 if v == mark else (0 if v == 0 else -1))
            else:
                line.append(-1)

        # Slide 5-cell windows for 5-in-a-row and 4-in-a-row (handles jump-4 like XX.XX!)
        has_five = False
        four_empty_pos = set()
        for start in range(5):
            w = line[start : start + 5]
            if -1 in w:
                continue
            ones = sum(w)
            if ones == 5:
                has_five = True
            elif ones == 4:
                empty_offset = start + w.index(0)
                four_empty_pos.add(empty_offset)

        if has_five:
            return 100_000
        if len(four_empty_pos) >= 2:
            best = max(best, 10_000)  # Open 4 or double-threat 4
        elif len(four_empty_pos) == 1:
            fours += 1
            best = max(best, 1_500)   # Closed or jump 4
        else:
            # Check open 3 (6-cell window .XXX.. / ..XXX. / .XX.X. / .X.XX.)
            is_open_three = False
            for start in range(4):
                w6 = line[start : start + 6]
                if w6[0] == 0 and w6[5] == 0 and (-1 not in w6) and sum(w6) == 3:
                    is_open_three = True
                    break
            if is_open_three:
                open_threes += 1
                best = max(best, 1_200)
            else:
                # Simple contiguous count for weak threats
                cnt = 1
                open_ends = 0
                for step in (1, -1):
                    r, c = r0 + dr * step, c0 + dc * step
                    while 0 <= r < SIZE and 0 <= c < SIZE and cells[r * SIZE + c] == mark:
                        cnt += 1
                        r += dr * step
                        c += dc * step
                    if 0 <= r < SIZE and 0 <= c < SIZE and cells[r * SIZE + c] == 0:
                        open_ends += 1
                if cnt == 3 and open_ends == 1:
                    best = max(best, 150)
                elif cnt == 2 and open_ends == 2:
                    best = max(best, 80)

    if fours >= 2 or (fours >= 1 and open_threes >= 1):
        best = max(best, 8_000)
    elif open_threes >= 2:
        best = max(best, 4_000)
    return best


def heuristic_player(board: Board, rng: Random) -> int:
    """Strong rule-based sparring partner (detects 5, open-4, jump-4, 4-3, double-3, jump-3)."""
    if board.move_count == 0:
        return (SIZE // 2) * SIZE + (SIZE // 2)

    cands = board.candidate_moves()
    me = board.player
    opp = -me

    best_score = -1
    best_moves: list[int] = []
    center = SIZE // 2

    for move in cands:
        atk = _line_score_for_move(board.cells, move, me)
        if atk >= 100_000:
            return move
        dfn = _line_score_for_move(board.cells, move, opp)
        if dfn >= 100_000:
            score = 50_000
        elif atk >= 10_000:
            score = 20_000
        elif dfn >= 10_000:
            score = 15_000
        else:
            r, c = divmod(move, SIZE)
            dist_bonus = max(0, 12 - (abs(r - center) + abs(c - center)))
            score = int(atk * 1.1 + dfn * 0.95) + dist_bonus

        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)

    return rng.choice(best_moves)


def match_persistent(
    engine: PersistentMCTSPlayer,
    opponent,
    openings: list[Board],
) -> tuple[int, int, int]:
    counts = {1: 0, 0: 0, -1: 0}
    for index, opening in enumerate(openings):
        for seat in (1, -1):
            rng = Random(index * 2 + (0 if seat == 1 else 1))
            board = opening
            engine.reset(board)
            while (outcome := board.outcome()) is None:
                if board.player == seat:
                    move, _, _ = engine.choose_with_info(board)
                else:
                    move = opponent(board, rng)
                board = board.play(move)
                engine.notify_move(move)
            counts[outcome * seat] += 1
    return counts[1], counts[0], counts[-1]


def generate_openings(pairs: int, seed: int = 2026) -> list[Board]:
    """Generate distinct 2-ply openings within the central 5x5 region of the 13x13 board."""
    center_squares = [r * SIZE + c for r in range(4, 9) for c in range(4, 9)]
    all_openings = [
        Board().play(first).play(second)
        for first in center_squares
        for second in center_squares
        if first != second
    ]
    rng = Random(seed)
    return rng.sample(all_openings, min(pairs, len(all_openings)))


def evaluate(args) -> None:
    device = resolve_device(args.device)
    saved = load_checkpoint(args.checkpoint)
    channels = saved.get("channels", 128)
    blocks = saved.get("blocks", 8)

    model = PolicyValue(channels=channels, blocks=blocks).to(device).eval()
    model.load_state_dict(saved["model"])
    initial = initial_model(saved["seed"], channels=channels, blocks=blocks).to(device).eval()

    openings = generate_openings(args.pairs)
    use_vcf = not args.no_vcf
    print(
        f"第 {saved['round']} 轮 13x13 模型 | 设备 {device} | 每步 {args.simulations} 次模拟 "
        f"| VCF={'开' if use_vcf else '关'} | {len(openings)} 个开局交换先后手",
        flush=True,
    )

    candidate = PersistentMCTSPlayer(model.evaluate_np, simulations=args.simulations, use_vcf=use_vcf)
    baseline = PersistentMCTSPlayer(initial.evaluate_np, simulations=min(args.simulations, 150), use_vcf=False)

    def baseline_fn(board: Board, _rng: Random) -> int:
        baseline.reset(board)
        mv, _, _ = baseline.choose_with_info(board)
        return mv

    try:
        for name, opponent in (
            ("初始权重(纯MCTS)", baseline_fn),
            ("强规则基线(含跳活三/跳冲四/四三)", heuristic_player),
        ):
            wins, draws, losses = match_persistent(candidate, opponent, openings)
            total = wins + draws + losses
            score = (wins + 0.5 * draws) / total
            print(f"{name} | {wins} 胜 {draws} 和 {losses} 负 | 得分率 {score:.1%}", flush=True)
    finally:
        candidate.close()
        baseline.close()


def format_move(move: int) -> str:
    r, c = divmod(move, SIZE)
    return f"{COL_LABELS[c]}{r + 1}"


def parse_move(raw: str) -> int | None:
    raw = raw.strip().lower()
    if 2 <= len(raw) <= 3 and raw[0] in COL_LABELS and raw[1:].isdigit():
        c = COL_LABELS.index(raw[0])
        r = int(raw[1:]) - 1
        if 0 <= r < SIZE:
            return r * SIZE + c
    parts = raw.replace(",", " ").split()
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        r, c = int(parts[0]) - 1, int(parts[1]) - 1
        if 0 <= r < SIZE and 0 <= c < SIZE:
            return r * SIZE + c
    return None


def render_board(board: Board) -> str:
    marks = {1: "X", -1: "O", 0: "."}
    header = "    " + "  ".join(COL_LABELS)
    lines = [header]
    for r in range(SIZE):
        row_cells = []
        for c in range(SIZE):
            idx = r * SIZE + c
            sym = marks[board.cells[idx]]
            if idx == board.last_move:
                row_cells.append(f"[{sym}]")
            else:
                row_cells.append(f" {sym} ")
        lines.append(f"{r + 1:2d} " + "".join(row_cells))
    return "\n".join(lines)


def play(args) -> None:
    device = resolve_device(args.device)
    saved = load_checkpoint(args.checkpoint)
    channels = saved.get("channels", 128)
    blocks = saved.get("blocks", 8)

    model = PolicyValue(channels=channels, blocks=blocks).to(device).eval()
    model.load_state_dict(saved["model"])
    use_vcf = not args.no_vcf
    engine = PersistentMCTSPlayer(
        model.evaluate_np,
        simulations=args.simulations,
        fpu_reduction=0.25,
        use_vcf=use_vcf,
    )

    human = 1 if args.human == "X" else -1
    board = Board()
    history: list[Board] = []
    engine.reset(board)

    print(f"13x13 五子棋人机对弈（第 {saved['round']} 轮模型 | 模拟 {args.simulations} | VCF {'开' if use_vcf else '关'}）")
    print("X 为黑棋先手，O 为白棋后手。中心天元为 g7。")
    print("输入格式：如 g7（列 a-m + 行 1-13）或 '7 7'，输入 u 悔棋，输入 q 退出。")

    try:
        while True:
            print("\n" + render_board(board))
            outcome = board.outcome()
            if outcome is not None:
                print("和棋！" if outcome == 0 else "你赢了！" if outcome == human else "AI 赢了！")
                return
            if board.player != human:
                move, win_prob, tag = engine.choose_with_info(board)
                print(f"AI 落子: {format_move(move)}  [{tag} | AI 预估胜率 {win_prob:.1%}]")
                history.append(board)
                board = board.play(move)
                engine.notify_move(move)
            else:
                try:
                    reply = input("你的落子：").strip()
                except EOFError:
                    return
                low = reply.lower()
                if low == "q":
                    return
                if low == "u":
                    # Undo back to human's previous turn
                    if len(history) >= 2:
                        board = history[-2]
                        history = history[:-2]
                        engine.reset(board)
                        print("已悔棋一步。")
                    else:
                        print("开局无法继续悔棋。")
                    continue
                move = parse_move(reply)
                if move is None or move not in board.legal_moves():
                    print("无效落子，请输入空位坐标（如 g7 或 7 7）。")
                    continue
                history.append(board)
                board = board.play(move)
                engine.notify_move(move)
    finally:
        engine.close()


def positive(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="13×13 五子棋 AlphaZero Pro（C 加速 + FPU + VCF + 5x5 SE-ResNet）")
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="从随机权重训练或断点续训")
    training.add_argument("--rounds", type=positive, default=200, help="本次追加训练轮数")
    training.add_argument("--target-rounds", type=positive, default=None, help="目标总轮次上限")
    training.add_argument("--stage2-round", type=int, default=60, help="前 N 轮全量深搜，之后自动切换 PCR")
    training.add_argument("--stage1-sims", type=positive, default=200, help="阶段 1 全量模拟次数")
    training.add_argument("--games", type=positive, default=64, help="每轮并发自弈局数")
    training.add_argument("--full-sims", type=positive, default=500, help="阶段 2 深搜模拟次数")
    training.add_argument("--fast-sims", type=positive, default=120, help="阶段 2 快搜模拟次数")
    training.add_argument("--full-prob", type=float, default=0.25, help="阶段 2 深搜比例")
    training.add_argument("--updates", type=positive, default=80, help="每轮梯度更新次数")
    training.add_argument("--batch-size", type=positive, default=512, help="训练批大小")
    training.add_argument("--replay-size", type=positive, default=60000, help="回放池最大容量")
    training.add_argument("--channels", type=positive, default=128, help="SE-ResNet 通道数")
    training.add_argument("--blocks", type=positive, default=8, help="SE-ResNet 残差块数")
    training.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    training.add_argument("--min-lr", type=float, default=1e-4, help="余弦退火最小学习率")
    training.add_argument("--temp-moves", type=positive, default=6, help="开局按概率采样的步数")
    training.add_argument("--c-puct", type=float, default=1.5, help="MCTS 探索系数")
    training.add_argument("--fpu", type=float, default=0.20, help="FPU 悲观初值衰减")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--resume", action="store_true", help="从已有检查点恢复训练")

    assessment = commands.add_parser("evaluate", help="评估模型棋力")
    assessment.add_argument("--pairs", type=positive, default=10, help="交换先后的开局数")
    assessment.add_argument("--simulations", type=positive, default=400)
    assessment.add_argument("--no-vcf", action="store_true", help="关闭 VCF 算杀器，仅测纯神经网络+MCTS")

    playing = commands.add_parser("play", help="在终端与 AI 对弈")
    playing.add_argument("--human", choices=("X", "O"), default="X")
    playing.add_argument("--simulations", type=positive, default=1200)
    playing.add_argument("--no-vcf", action="store_true", help="关闭 VCF 算杀器")

    for command, handler in (
        (training, train),
        (assessment, evaluate),
        (playing, play),
    ):
        command.add_argument("--checkpoint", type=Path, default=Path("runs/gomoku13x13.pt"))
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        command.set_defaults(handler=handler)

    args = parser.parse_args()
    if args.command == "train":
        if args.resume and not args.checkpoint.is_file():
            parser.error("--resume 需要已有的检查点文件")
        if not args.resume and args.checkpoint.exists():
            parser.error("检查点已存在。请使用 --resume，或用 --checkpoint 指定新路径。")
    elif not args.checkpoint.is_file():
        parser.error("找不到检查点。请先运行 train，或用 --checkpoint 指定模型路径。")

    args.handler(args)


if __name__ == "__main__":
    main()
