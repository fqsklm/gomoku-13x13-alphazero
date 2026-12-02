# 13×13 五子棋 AlphaZero Pro 技术架构文档

> **项目定位**：基于 AlphaZero 范式、C 语言底层加速搜索与轻量级 VCF（连续冲四）战术算杀构建的高棋力 13×13 无禁手五子棋 AI 系统。  
> **核心技术栈**：PyTorch (FP16 AMP) · 5×5-Stem SE-ResNet · C99 (`ctypes` 零拷贝交互) · MCTS (FPU + 子树复用 + 2 格邻域剪枝) · 迭代加深 VCF 算杀器。

---

## 1. 项目概述与演进背景

本项目旨在从零构建一个能够在 13×13 无禁手五子棋盘面上稳定击败业余人类棋手、且在消费级 GPU（如 Colab L4/T4 或本地 RTX 5070 Ti）上高效完成训练与推理的强化学习博弈系统。

### 1.1 架构演进与关键踩坑复盘

项目经历了 **9×9 → 11×11 → 13×13** 三个阶段的迭代，每次升级都直接针对前代暴露出的核心算法瓶颈进行了重构：

1. **深度饥饿与“盲棋速死”现象（11×11 早期教训）**
   - **现象**：在 11×11 棋盘（121 格）上，若在训练初期直接开启 Playout Cap Randomization（快搜仅 60～100 次模拟），由于初始策略网络分布平坦，MCTS 会将全部模拟消耗在第一层合法空位的横向遍历上，搜索深度恒等于 1，导致白棋无法在搜索树中“看见”黑棋下一步连五，进而演变为 10 步互不防守的 64:0 单边速死循环。
   - **解决方案**：在 C 层引入 **2 格邻域剪枝（Proximity Pruning）** 将有效分支数压缩 4～5 倍；引入 **FPU（First Play Urgency）悲观初值** 强化纵向深算；采用 **两阶段调度（S1 全量深搜 → S2 深浅交替 PCR）**。
2. **第 4 通道“先后手偷懒捷径”**
   - **现象**：早期输入特征包含第 4 通道（黑棋全 1、白棋全 0）。由于无禁手五子棋黑白规则完全对称，价值头在训练初期容易直接依赖该通道背诵“黑胜白败”的先验偏置，而非学习真实棋型。
   - **解决方案**：精简输入为 **3 通道完全对称特征**，强迫网络在黑白双方之间 100% 共享攻防表征。
3. **探索温度步数过长（`temp_moves` 失配）**
   - **现象**：开局按概率采样的步数若设为 16 步，在早期短局（10～14 步）中会导致整盘棋全程随机抽签，破坏防守逻辑。
   - **解决方案**：收紧 `--temp-moves` 至 `6`，前 6 步保证开局多样性，第 7 步起严格执行 $\arg\max$ 最优落子。

---

## 2. 系统整体架构与代码组织

系统采用 **Python（控制流 + 神经网络训练/推理）+ C99（高频树搜索 + 战术算杀）** 的混合架构，兼顾开发灵活性与底层算力吞吐。

```text
+-------------------------------------------------------------------------+
|                           main.py (CLI 入口层)                           |
|   [train: 训练调度]    [evaluate: 规则基线评测]    [play: 人机交互对弈]    |
+-----------------------+--------------------------+----------------------+
                        |                          |
                        v                          v
+--------------------------------------+  +-------------------------------+
|       learning.py (训练与网络层)      |  |    game.py (桥接与对弈引擎)    |
| - PolicyValue (5x5 SE-ResNet 8x128)  |  | - Board (不可变棋盘状态)       |
| - 8倍对称向量化增强 (D4群)            |  | - CTreePool (ctypes 零拷贝池)  |
| - Replay Buffer (60,000 FIFO)        |  | - PersistentMCTSPlayer        |
| - 两阶段调度 (S1/S2) & 余弦退火        |  |   (持久子树复用 + VCF 护盾)    |
+-------------------+------------------+  +---------------+---------------+
                    |                                     |
                    +------------------+------------------+
                                       | ctypes (共享内存缓冲区)
                                       v
+-------------------------------------------------------------------------+
|                   mcts_core.c -> libmcts.so (纯 C 引擎)                  |
| - 扁平节点池 (Flat Node Pool) & BFS 子树内存压缩 (compact_subtree)       |
| - 2 格切比雪夫邻域剪枝 (compute_candidates)                              |
| - 批量 PUCT 选择与 FPU 悲观初值 (batch_select / batch_expand_and_backprop)|
| - 迭代加深 VCF 算杀器 & 对手 VCF 检测 (find_tactical_move / vcf_dfs)     |
+-------------------------------------------------------------------------+
```

### 核心文件职责

| 文件名 | 语言 | 核心职责 |
| :--- | :--- | :--- |
| `mcts_core.c` | C99 | 核心计算引擎。实现棋盘规则、2 格邻域生成、扁平节点池 MCTS、FPU 选点、BFS 子树压缩复用及 11 步 VCF 算杀器。 |
| `game.py` | Python | 自动调用 `gcc -O3 -shared -fPIC` 编译并加载 `libmcts.so`；封装 `CTreePool`（自对弈并发池）与 `PersistentMCTSPlayer`（实战持久树对弈引擎）；提供无 `gcc` 环境下的纯 Python 回退实现。 |
| `learning.py` | Python | 定义 `PolicyValue` 神经网络、向量化 8 倍对称增强、带速胜衰减的自对弈数据采集、FP16 AMP 混合精度训练循环与原子化检查点读写。 |
| `main.py` | Python | 命令行接口（`train` / `evaluate` / `play`）；内置支持跳活三/跳冲四/四三杀识别的强规则基线 `heuristic_player`；支持 `u` 悔棋与实时胜率展示。 |

---

## 3. 神经网络架构设计 (`PolicyValue`)

网络采用专为 13×13 五子棋定制的 **5×5-Stem SE-ResNet（8 层 × 128 通道）**，总参数量约 **265 万**，FP32 轻量权重体积约 **10.6 MB**。

### 3.1 输入特征编码

输入张量形状为 $(B, 3, 13, 13)$，采用完全视角对称的 3 通道二值平面：
- **Channel 0**：当前待落子方（我方）的棋子分布（有子为 `1.0`，否则为 `0.0`）。
- **Channel 1**：对手的棋子分布。
- **Channel 2**：对手上一步落子位置（One-hot 标记，引导网络聚焦最新局部攻防焦点）。

### 3.2 主干网络与双头结构

1. **5×5 卷积输入层（Stem）**
   - 配置：`Conv2d(3, 128, kernel_size=5, padding=2, bias=False) -> BatchNorm2d -> ReLU`。
   - **设计动机**：五子棋的获胜条件天然是长度为 5 的直线。相比传统 `3×3` 卷积需要堆叠多层才能覆盖 5 格跨度，`5×5` 首层在第一层即可直接捕获完整的活四、冲四、跳活三（如 `XX.X`）与跳冲四（如 `XX.XX`）局部棋型。
2. **8 层 SE-ResNet 残差主干**
   - 每个 `SEResBlock` 包含两层 `3×3` 卷积（128 通道）与一个 **Squeeze-and-Excitation (SE)** 全局通道注意力模块（降维比 $r=4$）：
     $$w = \sigma\left(W_2 \cdot \text{ReLU}\left(W_1 \cdot \text{GlobalAvgPool}(x)\right)\right), \quad \text{out} = x \odot w$$
   - **设计动机**：标准卷积受限于局部感受野，难以感知 13×13 全盘远距离外势牵制与多战场联动；SE 模块通过全局平均池化聚合全盘信息，动态重标定特征通道权重。
3. **策略头（Policy Head）**
   - `Conv2d(128, 4, 1×1) -> BN -> ReLU -> Flatten(676) -> Linear(676, 169)`。
   - 输出 169 个格子的未归一化 Logits。推理阶段结合 C 层传回的合法候选掩码 `legal_mask`，将非法/剪枝区域填充为 $-10^9$ 后执行 Softmax。
4. **价值头（Value Head）**
   - `Conv2d(128, 2, 1×1) -> BN -> ReLU -> Flatten(338) -> Linear(338, 128) -> ReLU -> Linear(128, 1) -> tanh`。
   - 输出标量 $v \in [-1, 1]$，表示当前待落子方的预期胜率。

---

## 4. C 语言高性能 MCTS 引擎 (`mcts_core.c`)

为消除 Python 解释器循环开销与对象 GC 压力，MCTS 树的内存分配、选择、扩展与反向传播全部下沉至 C99 实现。

### 4.1 内存布局与零拷贝交互
- **扁平节点池**：每棵 `MCTSTree` 维护一段连续的 `Node*` 数组（初始容量 4096，按 2 倍动态扩容）。每个 `Node` 仅占 24 字节，通过 `first_child` 与 `num_children` 索引连续排列的子节点，对 CPU Cache 极为友好。
- **零拷贝缓冲区**：`CTreePool` 在初始化时预分配连续的 NumPy 数组 `feat_buf (N, 3, 13, 13)`、`legal_buf (N, 169)` 与 `eval_idx_buf (N,)`，通过 `ctypes` 指针直接传入 C 函数。C 层在批量选择到达叶子节点后直接写入缓冲区，PyTorch 通过 `torch.from_numpy()` 零拷贝接管并异步传输（`non_blocking=True`）至 GPU 执行 FP16 推理。

### 4.2 2 格邻域剪枝（Proximity Pruning）
`compute_candidates` 函数将展开节点限制在有效战术区内：
- 空棋盘时：限定在中心 $5 \times 5$ 区域（行 4～8，列 4～8，共 25 个候选点）。
- 落子后：仅保留与盘面任意已有棋子**切比雪夫距离（Chebyshev Distance）$\le 2$** 的空位：
  $$\max(|r - r_0|, |c - c_0|) \le 2$$
- 效果：将 13×13 盘面的平均分支因子从 ~140 压缩至 **20～45**，在同等模拟次数下显著提升有效搜索深度。

### 4.3 PUCT 公式与 FPU 悲观初值
在 `batch_select` 中，子节点 $c$ 的选择得分遵循带 **FPU（First Play Urgency）** 的 PUCT 公式：
$$\text{Score}(c) = Q(c) + c_{\text{puct}} \cdot P(c) \cdot \frac{\sqrt{N_{\text{parent}}}}{1 + N(c)}$$
- 若子节点已访问（$N(c) > 0$）：$Q(c) = -\frac{W(c)}{N(c)}$（取负号转换对手视角）。
- 若子节点未访问（$N(c) = 0$）：不再默认给 `0.0`，而是赋予悲观初值：
  $$Q_{\text{FPU}} = \text{clip}\left(Q_{\text{parent}} - \delta_{\text{FPU}},\ -1,\ 1\right)$$
  其中内部节点 $\delta_{\text{FPU}} = 0.20$（实战对弈为 `0.25`），根节点减半为 $0.5 \cdot \delta_{\text{FPU}}$ 以保留适度广度。该机制迫使 MCTS 优先顺着高价值主线向深处挖掘 6～10 层，而非浪费模拟去试探平庸空位。

### 4.4 子树复用与 BFS 内存压缩
落子后调用 `tree_play_move(t, move)`：若目标走法存在于当前根节点的子节点中，则调用 `compact_subtree` 通过广度优先遍历（BFS）将该子节点及其所有后代紧凑拷贝到新的节点数组中作为新根节点，并释放废弃分支内存。此举在自对弈与人机实战中均可直接继承上一手的深层搜索统计。

---

## 5. C 层战术与 VCF 算杀引擎

为弥补纯 MCTS 在超深单行道强迫杀棋（如 7～11 步连续冲四）上的偶发漏算，系统在 `mcts_core.c` 中内置了毫秒级纯 C **VCF（Victory by Continuous Fours）** 算杀模块（仅在 `evaluate` 与 `play` 实战阶段启用，训练阶段保持纯神经 MCTS）。

### 5.1 算杀逻辑 (`find_tactical_move` & `vcf_dfs`)
1. **一步连五检测**：扫描我方是否已有直接连五的获胜点。
2. **必防冲四检测**：若对手存在直接连五威胁，强制返回唯一防守点。
3. **迭代加深 VCF 搜索**：按深度 $d = 1, 2, \dots, 11$ 迭代执行 `vcf_dfs`（单层预算上限 `max_nodes = 40000`），确保优先找到**最短步数**的必杀路径：
   - 仅扫描距离我方棋子 2 格以内的空位，通过 `find_four_threats_after_move` 判断落子后制造的冲四威胁数。
   - 若威胁数 $\ge 2$（活四或双冲四），直接判定必胜返回。
   - 若威胁数 $= 1$（单冲四/跳冲四），强制对手在唯一防点落子，随后递归搜索下一层。

### 5.2 实战三段式决策流水线 (`PersistentMCTSPlayer`)
人机对弈时，AI 每一步落子依次经过三层管线：
1. **主动算杀与必防**：调用 `find_tactical_move`。若触发 `VCF必杀` 或 `必防冲四`，直接落子。
2. **持久树神经 MCTS**：复用上一手留存的搜索树，补足至目标模拟次数（默认 1200 次，且保证至少新增一半的新鲜模拟），按访问次数排序得到候选招法序列。
3. **对手 VCF 防守过滤**：对 MCTS 选出的首选招法，模拟落子后调用 `opponent_has_vcf`（深度 9）。若发现该招法会导致对手下一手触发 VCF 必杀，则自动顺延检查 MCTS 排名前 25 及邻域候选点，切换为首个能化解对手 VCF 的安全招法（标记为 `防对手VCF`）。

---

## 6. 强化学习训练管线 (`learning.py`)

### 6.1 两阶段自动训练调度
- **阶段 1（`[S1]`，第 1～60 轮）**：关闭快搜，100% 步数执行 `stage1_sims = 200` 次全量模拟，确保在策略网络尚未成型前稳定穿透搜索深度，快速建立基本攻防意识并填满回放池。
- **阶段 2（`[S2]`，第 61～220 轮）**：自动切换至 **Playout Cap Randomization (PCR)**——每步以 $p = 0.25$ 的概率执行 `full_sims = 500` 次深搜（施加 Dirichlet 探索噪声 $\alpha = 0.20, \epsilon = 0.25$，策略权重 $w_p = 1.0$），以 $0.75$ 的概率执行 `fast_sims = 120` 次快搜（仅用于生成对局推进与价值标签，策略权重 $w_p = 0.0$，防止浅搜噪音污染策略头）。

### 6.2 速胜与顽强防守价值标签
传统 AlphaZero 对整盘棋的所有步数统一赋予终局胜负 $z \in \{-1, 0, 1\}$。本系统引入基于剩余步数 $r = (T - 1) - t$ 的微小衰减系数：
$$v_t = z_t \cdot \left(0.85 + 0.15 \cdot 0.97^r\right)$$
- **胜方**：剩余步数越少（越快结束战斗），标签越接近 $+1.0$，激励 AI 在优势时果断连续做杀，不下缓手。
- **负方**：拖延步数越多，负分惩罚越轻（趋近 $-0.85$），激励 AI 在劣势时顽强防守寻找翻盘机会。

### 6.3 紧凑回放池与向量化 8 倍增强
- **回放池**：采用 `collections.deque(maxlen=60000)`。每条样本压缩为 6 元组 `(cells_bytes[169B], player, last_move, policy_fp16[338B], value, p_weight)`，单条样本仅占约 530 字节。
- **二面体群 $D_4$ 对称增强**：预计算 8 种旋转/镜像变换的索引映射表 `SYM_INV (8, 169)` 与 `SYM_FWD (8, 169)`。每次采样 `batch_size = 512` 时，在 CPU 端通过 NumPy 高级索引一次性向量化完成随机对称变换，再送入 GPU。

### 6.4 损失函数与优化策略
每轮自对弈（64 局并发）后执行 `80` 次梯度更新，优化器采用 `AdamW`（`weight_decay = 1e-4`），配合 FP16 `GradScaler` 与最大范数 `2.0` 的梯度裁剪：
$$\mathcal{L} = \frac{\sum_{i=1}^{B} w_{p,i} \left(-\sum_{a=1}^{169} \pi_{i,a} \log p_{i,a}\right)}{\sum_{i=1}^{B} w_{p,i}} + \frac{1}{B} \sum_{i=1}^{B} \left(v_i - z_i^{\text{scaled}}\right)^2$$
学习率按余弦退火从 $1.0 \times 10^{-3}$ 平滑衰减至 $1.0 \times 10^{-4}$：
$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\pi \cdot \frac{t - 1}{T_{\text{total}} - 1}\right)\right)$$

### 6.5 检查点存储格式（`.pt`）
PyTorch `.pt` 文件底层为无压缩 ZIP 归档（`data.pkl` 元数据索引 + `data/0, 1, ...` 原始张量字节流）。系统采用原子写入（先写 `.tmp` 再 `replace`）维护两份存档：
- **`ckpt.pt`（~65–75 MB）**：完整训练状态，包含模型权重、AdamW 动量张量、60,000 条回放池数据及 Python/NumPy 随机数状态，用于断点续训（`--resume`）。
- **`ckpt_slim.pt`（~10.6 MB）**：每 10 轮自动导出，仅包含 `model` 权重与网络结构超参，专用于推理部署与 GitHub 发布。

---

## 7. 训练实测数据分析与监控指南

基于在 Colab GPU 上实测至第 141 轮的训练日志，系统呈现出高度健康的进化曲线：

| 训练阶段 | 轮次区间 | 平均步数 / 局 | 黑 : 白 : 和 (64局) | P损 (策略) | V损 (价值) | 状态解读 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **初期探索 `[S1]`** | 001 – 015 | 55.5 → 16.7 | ~38 : 26 : 0 | 4.91 → 3.63 | 0.28 → 0.36 | 走出随机落子，学会主动连子进攻 |
| **攻防拉锯 `[S1]`** | 016 – 042 | 17.6 → 25.1 | ~41 : 23 : 0 | 3.60 → 3.05 | 0.37 → 0.46 | 矛与盾螺旋上升，池子于第 43 轮满载 |
| **旧数据换血 `[S1]`** | 043 – 060 | 23.3 → 34.5 | ~44 : 20 : 0 | 3.01 → 2.36 | 0.47 → 0.48 | 早期低质量样本被挤出，P损加速下降 |
| **深搜爬坡 `[S2]`** | 061 – 105 | 33.1 → 49.8 | ~44 : 19 : 1 | 2.35 → 2.03 → 2.18 | 0.48 → 0.34 | 500 次深搜启动，第 76 轮起逼出和棋 |
| **精修收口 `[S2]`** | 106 – 141 | 41.0 → 51.8 | ~44 : 18 : 2 | 2.23 → 2.17 | 0.34 – 0.35 | 题库变难消化完毕，P损见顶回落，进入抛光期 |

### 训练健康度诊断标准
- **健康信号**：平均步数稳步拉长至 35～55 步；黑棋胜率维持在 60%～72%（符合无禁手先手优势）；V损稳定在 `0.25–0.45`；P损随学习率退火缓慢收口。
- **异常警报**：若连续多轮同时出现 **均步跌破 12 步 + 黑白比突破 60:4 + V损异常跌穿 0.15**，则表明陷入单边速死循环或价值头作弊过拟合。

---

## 8. 部署、运行与工程化展望

### 8.1 本地部署指南（Windows 11 / WSL2 + RTX 5070 Ti）

从云盘仅下载 `mcts_core.c`、`game.py`、`learning.py`、`main.py`、`ckpt_slim.pt`（**切勿拷贝 Linux 下编译的 `libmcts.so`**）。

**Windows 原生环境配置**：
```powershell
python -m venv .venv
.\.venv\Scripts\activate

# 安装支持 RTX 50 系显卡 (Blackwell / CUDA 12.8) 的 PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy

# 安装 MinGW-w64 并静态编译 C 引擎（安装后需重开终端）
winget install BrechtSanders.WinLibs.POSIX.UCRT
gcc -O3 -shared -static mcts_core.c -o libmcts.so -lm
```

### 8.2 常用命令行接口

```bash
# 1. 启动训练 / 自动断点续训
python main.py train --resume --device cuda --target-rounds 220 \
  --stage2-round 60 --stage1-sims 200 --full-sims 500 --fast-sims 120 \
  --games 64 --temp-moves 6 --fpu 0.20 --checkpoint ckpt.pt

# 2. 棋力评测（对比纯神经版 vs 开启 VCF 完全体）
python main.py evaluate --device cuda --pairs 10 --simulations 400 --no-vcf --checkpoint ckpt_slim.pt
python main.py evaluate --device cuda --pairs 10 --simulations 400 --checkpoint ckpt_slim.pt

# 3. 人机实战（--human X 执黑先手，O 执白后手；支持 u 悔棋、q 退出）
python main.py play --device cuda --human X --simulations 1500 --checkpoint ckpt_slim.pt
```

### 8.3 当前工程局限与生产级演进路线

本项目目前定位为高棋力单机/实验级引擎，若需演进为高并发在线对战服务或专业竞技引擎，后续可在以下 5 个方向进行重构：
1. **打破 Batch=1 串行推理瓶颈**：在实战 MCTS 中引入多线程搜索 + 虚拟损失（Virtual Loss）与服务端动态合批队列（Dynamic Batching），将多路并发玩家的叶子评估合并为大 Batch 喂给 GPU。
2. **去 Python 化与推理加速**：将 `ckpt_slim.pt` 导出为 **ONNX / TensorRT**，用纯 C++ / Rust 重写外层调度，消除 Python GIL 与 PyTorch 运行时内存开销，将单步延迟压至毫秒级。
3. **Zobrist 哈希与置换表（Transposition Table）**：将纯树搜索升级为 DAG 图搜索，合并不同落子顺序到达的相同盘面，同时缓存 VCF 算杀结果。
4. **时间管理与后台思考（Ponder）**：引入动态时间分配器（简单局面提前截断模拟）以及在人类思考期间持续扩展搜索树的后台思考机制。
5. **标准协议与交互层**：接入 WebSocket / HTTP API 与前端图形化棋盘，或实现五子棋圈标准的 **Gomocup / Piskvork** 引擎通信协议；进一步可扩展至 15×15 棋盘与 Renju（禁手）/ Swap2 竞技规则。