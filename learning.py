"""13x13 Gomoku AlphaZero Pro: 5x5-stem SE-ResNet + FPU + Speed-Weighted Value + PCR."""

from __future__ import annotations

from collections import deque
from math import cos, pi
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from game import NUM_CELLS, SIZE, CTreePool

# Compact sample: (cells_bytes, player, last_move, policy_float16_bytes, value_float, policy_weight_float)
Sample = tuple[bytes, int, int, bytes, float, float]


def _build_symmetries() -> np.ndarray:
    """Return (8, 169) int64 index table mapping new_sq -> old_sq for fast numpy gather."""
    inv_maps = np.empty((8, NUM_CELLS), dtype=np.int64)
    idx = 0
    for mirrored in (False, True):
        for turns in range(4):
            for sq in range(NUM_CELLS):
                r, c = divmod(sq, SIZE)
                if mirrored:
                    c = SIZE - 1 - c
                for _ in range(turns):
                    r, c = c, SIZE - 1 - r
                new_sq = r * SIZE + c
                inv_maps[idx, new_sq] = sq
            idx += 1
    return inv_maps


SYM_INV = _build_symmetries()
SYM_FWD = np.argsort(SYM_INV, axis=1)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation global channel attention for full 13x13 board awareness."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 16)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SEResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(x + out, inplace=True)


class PolicyValue(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 8) -> None:
        super().__init__()
        self.channels = channels
        self.blocks = blocks
        # 5x5 stem directly captures full 5-in-a-row patterns (including jump-3 / jump-4)
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.res = nn.Sequential(*(SEResBlock(channels) for _ in range(blocks)))
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(4),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(4 * NUM_CELLS, NUM_CELLS),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * NUM_CELLS, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.res(self.stem(features))
        logits = self.policy_head(hidden)
        value = self.value_head(hidden).tanh().squeeze(-1)
        return logits, value

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.inference_mode()
    def evaluate_np(self, features_np: np.ndarray, legal_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dev = self.device
        use_amp = dev.type == "cuda"
        inputs = torch.from_numpy(features_np).to(dev, non_blocking=True)
        legal = torch.from_numpy(legal_np).to(dev, non_blocking=True).bool()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits, values = self(inputs)
        logits = logits.float().masked_fill(~legal, -1e9)
        policies = logits.softmax(dim=1)
        return policies.cpu().numpy(), values.float().cpu().numpy()


def encode_augmented_batch(
    batch: list[Sample],
    np_rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 8-fold symmetry augmentation for 3-channel 13x13 boards."""
    b = len(batch)
    sym_ids = np_rng.integers(0, 8, size=b)
    inv_idx = SYM_INV[sym_ids]  # (B, 169)

    cells_arr = np.empty((b, NUM_CELLS), dtype=np.int8)
    players = np.empty((b,), dtype=np.int8)
    last_moves = np.empty((b,), dtype=np.int32)
    policies = np.empty((b, NUM_CELLS), dtype=np.float32)
    values = np.empty((b,), dtype=np.float32)
    p_weights = np.empty((b,), dtype=np.float32)

    for i, (c_bytes, pl, lm, pi_bytes, val, pw) in enumerate(batch):
        cells_arr[i] = np.frombuffer(c_bytes, dtype=np.int8)
        players[i] = pl
        last_moves[i] = lm
        policies[i] = np.frombuffer(pi_bytes, dtype=np.float16).astype(np.float32)
        values[i] = float(val)
        p_weights[i] = pw

    row_idx = np.arange(b)[:, None]
    aug_cells = cells_arr[row_idx, inv_idx]
    aug_policy = policies[row_idx, inv_idx]

    inputs = np.zeros((b, 3, NUM_CELLS), dtype=np.float32)
    inputs[:, 0, :] = (aug_cells == players[:, None]).astype(np.float32)
    inputs[:, 1, :] = (aug_cells == -players[:, None]).astype(np.float32)

    has_last = last_moves >= 0
    if np.any(has_last):
        valid_rows = np.nonzero(has_last)[0]
        mapped_last = SYM_FWD[sym_ids[valid_rows], last_moves[valid_rows]]
        inputs[valid_rows, 2, mapped_last] = 1.0

    inputs = inputs.reshape(b, 3, SIZE, SIZE)

    return (
        torch.from_numpy(inputs).to(device, non_blocking=True),
        torch.from_numpy(aug_policy).to(device, non_blocking=True),
        torch.from_numpy(values).to(device, non_blocking=True),
        torch.from_numpy(p_weights).to(device, non_blocking=True),
    )


def self_play_batch(
    model: PolicyValue,
    num_games: int,
    full_sims: int,
    fast_sims: int,
    full_prob: float,
    np_rng: np.random.Generator,
    temp_moves: int = 6,
    c_puct: float = 1.5,
    fpu_reduction: float = 0.20,
) -> tuple[list[Sample], dict[int, int], int]:
    """
    Concurrent self-play using C MCTS with:
    1. Subtree reuse & 2-cell proximity pruning
    2. FPU reduction for deeper tactical search
    3. Playout Cap Randomization
    4. Speed-weighted value targets (encourages fast kills & tenacious defense)
    """
    model.eval()
    histories: list[list[tuple[bytes, int, int, bytes, float]]] = [[] for _ in range(num_games)]
    active = list(range(num_games))
    outcomes: dict[int, int] = {1: 0, -1: 0, 0: 0}
    samples: list[Sample] = []
    full_move_count = 0

    with CTreePool(num_games) as pool:
        while active:
            is_full = {idx: bool(np_rng.random() < full_prob) for idx in active}

            unexpanded = [idx for idx in active if not pool.root_expanded(idx)]
            if unexpanded:
                pool.step_batch(unexpanded, model.evaluate_np, c_puct=c_puct, fpu_reduction=fpu_reduction)

            for idx in active:
                if is_full[idx]:
                    pool.add_dirichlet_noise(idx, np_rng, alpha=0.20, eps=0.25)

            rem_sims: dict[int, int] = {}
            for idx in active:
                existing = max(0, pool.root_visits(idx) - 1)
                if is_full[idx]:
                    need = max(full_sims - existing, full_sims // 2)
                else:
                    need = max(1, fast_sims - existing)
                rem_sims[idx] = need

            max_steps = max(rem_sims.values())
            for step in range(max_steps):
                running = [idx for idx in active if rem_sims[idx] > step]
                if not running:
                    break
                pool.step_batch(running, model.evaluate_np, c_puct=c_puct, fpu_reduction=fpu_reduction)

            next_active: list[int] = []
            for idx in active:
                cells_b, player, last_move, _ = pool.get_state(idx)
                policy = pool.get_policy(idx)
                pw = 1.0 if is_full[idx] else 0.0
                if is_full[idx]:
                    full_move_count += 1

                histories[idx].append(
                    (cells_b, player, last_move, policy.astype(np.float16).tobytes(), pw)
                )

                ply = len(histories[idx])
                if ply <= temp_moves:
                    probs = policy.astype(np.float64)
                    s = probs.sum()
                    if s > 0:
                        probs /= s
                        move = int(np_rng.choice(NUM_CELLS, p=probs))
                    else:
                        move = int(np.argmax(policy))
                else:
                    move = int(np.argmax(policy))

                outcome = pool.play_move(idx, move)
                if outcome == 2:
                    next_active.append(idx)
                else:
                    outcomes[outcome] += 1
                    total_plies = len(histories[idx])
                    for step_idx, (c_b, pl, lm, pi_b, weight) in enumerate(histories[idx]):
                        rem_plies = (total_plies - 1) - step_idx
                        # Winner gets +0.85..+1.0 (faster win = higher); loser gets -1.0..-0.85 (longer defense = less penalty)
                        speed_scale = 0.85 + 0.15 * (0.97 ** rem_plies)
                        val = float(outcome * pl) * speed_scale
                        samples.append((c_b, pl, lm, pi_b, val, weight))
            active = next_active

    return samples, outcomes, full_move_count


def initial_model(seed: int, channels: int = 128, blocks: int = 8) -> PolicyValue:
    torch.manual_seed(seed)
    return PolicyValue(channels=channels, blocks=blocks)


def load_checkpoint(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def cosine_lr(round_num: int, total_rounds: int, max_lr: float, min_lr: float) -> float:
    if total_rounds <= 1:
        return max_lr
    progress = min(max((round_num - 1) / (total_rounds - 1), 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + cos(pi * progress))


def train(args) -> None:
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    saved = load_checkpoint(args.checkpoint) if args.resume else None

    seed = args.seed if saved is None else saved["seed"]
    channels = args.channels if saved is None else saved.get("channels", args.channels)
    blocks = args.blocks if saved is None else saved.get("blocks", args.blocks)

    model = initial_model(seed, channels=channels, blocks=blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_amp)
        if hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_amp)
    )
    replay: deque[Sample] = deque(maxlen=args.replay_size)
    rng = Random(seed)
    np_rng = np.random.default_rng(seed)
    completed = 0

    if saved is not None:
        model.load_state_dict(saved["model"])
        if "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
        if "replay" in saved:
            replay.extend(saved["replay"])
        if "random_state" in saved:
            rng.setstate(saved["random_state"])
        if "np_rng_state" in saved:
            np_rng.bit_generator.state = saved["np_rng_state"]
        completed = saved["round"]

    if args.target_rounds is not None:
        end_round = args.target_rounds
        if completed >= end_round:
            print(f"当前已完成第 {completed} 轮，已达到目标轮次 --target-rounds {end_round}，无需继续训练。", flush=True)
            return
    else:
        end_round = completed + args.rounds

    schedule_total = max(end_round, args.target_rounds or end_round)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    slim_path = args.checkpoint.with_name(args.checkpoint.stem + "_slim.pt")

    print(
        f"13x13 五子棋 AlphaZero Pro | 设备 {device} (AMP={use_amp}) "
        f"| 5x5-SE-ResNet({blocks}x{channels}) | 轮次 {completed} → {end_round} "
        f"| 阶段切换第 {args.stage2_round} 轮 | FPU={args.fpu}",
        flush=True,
    )

    for round_number in range(completed + 1, end_round + 1):
        round_start = perf_counter()

        cur_lr = cosine_lr(round_number, schedule_total, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Auto two-stage schedule:
        # Stage 1 (<= stage2_round): 100% full sims to master defense & basic patterns quickly
        # Stage 2 (> stage2_round):  Playout Cap Randomization with deeper full_sims
        if round_number <= args.stage2_round:
            cur_full_sims = args.stage1_sims
            cur_fast_sims = args.stage1_sims
            cur_full_prob = 1.0
            stage_tag = "S1"
        else:
            cur_full_sims = args.full_sims
            cur_fast_sims = args.fast_sims
            cur_full_prob = args.full_prob
            stage_tag = "S2"

        sp_start = perf_counter()
        new_samples, outcomes, full_moves = self_play_batch(
            model=model,
            num_games=args.games,
            full_sims=cur_full_sims,
            fast_sims=cur_fast_sims,
            full_prob=cur_full_prob,
            np_rng=np_rng,
            temp_moves=args.temp_moves,
            c_puct=args.c_puct,
            fpu_reduction=args.fpu,
        )
        sp_seconds = perf_counter() - sp_start
        replay.extend(new_samples)

        model.train()
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        data = list(replay)

        for _ in range(args.updates):
            batch = rng.sample(data, min(len(data), args.batch_size))
            inputs, target_policy, target_value, p_weights = encode_augmented_batch(batch, np_rng, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits, value = model(inputs)
                log_probs = F.log_softmax(logits.float(), dim=1)
                per_sample_ce = -(target_policy * log_probs).sum(dim=1)
                pw_sum = p_weights.sum()
                if pw_sum.item() > 0:
                    policy_loss = (per_sample_ce * p_weights).sum() / pw_sum
                else:
                    policy_loss = per_sample_ce.mean() * 0.0
                value_loss = F.mse_loss(value.float(), target_value)
                loss = policy_loss + value_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            policy_loss_sum += float(policy_loss.detach().item())
            value_loss_sum += float(value_loss.detach().item())

        temporary = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "round": round_number,
                "seed": seed,
                "channels": channels,
                "blocks": blocks,
                "board_size": SIZE,
                "replay": data,
                "random_state": rng.getstate(),
                "np_rng_state": np_rng.bit_generator.state,
            },
            temporary,
        )
        temporary.replace(args.checkpoint)

        if round_number % 10 == 0 or round_number == end_round:
            slim_tmp = slim_path.with_suffix(slim_path.suffix + ".tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "round": round_number,
                    "seed": seed,
                    "channels": channels,
                    "blocks": blocks,
                    "board_size": SIZE,
                },
                slim_tmp,
            )
            slim_tmp.replace(slim_path)

        positions = len(new_samples)
        avg_len = positions / max(args.games, 1)
        print(
            f"[{stage_tag}] 第 {round_number:03d}/{end_round} 轮 | {positions:4d} 局面(均 {avg_len:4.1f} 步, 深搜 {full_moves}) "
            f"| 池 {len(replay)} | 黑 {outcomes[1]} / 白 {outcomes[-1]} / 和 {outcomes[0]} "
            f"| {positions / max(sp_seconds, 1e-6):.1f} 步/秒 "
            f"| P损 {policy_loss_sum / args.updates:.3f} | V损 {value_loss_sum / args.updates:.3f} "
            f"| lr {cur_lr:.1e} | {perf_counter() - round_start:.1f}s",
            flush=True,
        )
