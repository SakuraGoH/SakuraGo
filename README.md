# SakuraGo

SakuraGo 是一个从零实现的、以 **INT8 推理（TensorRT）**、**FP16 训练/回退** 和 **高效自对弈搜索** 为核心的围棋 AlphaZero 式训练系统。它借鉴 KataGo 的公开思想与工程经验，但不使用任何外部围棋 AI 的权重或人类棋谱：网络从随机初始化开始，通过“自对弈 → 数据落盘 → 打乱采样 → 训练 → 门控 → 迭代”闭环持续变强。

当前目标网络为 **b6c96**（6 个残差块、96 通道，约 1.08M 参数），从**随机初始化**开始训练；b20c256 的线程/INT8 实测保留在“当前结果”中作为架构基准。支持 **9×9 到 19×19 的任意矩形棋盘**（如 9×13、13×9、19×9，最小 9×9）；训练时随机化棋盘尺寸、贴目、ko/数子/征税/自杀/button/friendly-pass 规则和让子棋，并保存 SGF collection。

b20c256 的 C=256 是 INT8 的收益区间：TensorRT INT8 实测比 FP16 快约 **1.37–1.41×**；早期 b6c96（C=96）INT8 没有收益，因此不作为部署目标。当前自对弈数据生成仍使用 FP16 PyTorch，INT8 engine 已构建并通过精度/吞吐验证，接入 NN server 是下一步。

测试结果见 [TEST_REPORT.md](TEST_REPORT.md)；许可证为 [MIT](LICENSE)。

> 本项目是研究/工程原型，不是 KataGo 的替代品。代码、数据格式、训练脚本全部在本仓库内，可复现。

---

## 1. 特性

### 训练循环

```
 ┌────────────┐   ┌──────────┐   ┌──────────┐   ┌────────┐   ┌────────┐
 │  Self-play  │ → │  Shards  │ → │ Shuffle  │ → │ Train  │ → │  Gate  │
 │  (MCTS+NN)  │   │ (.npy)   │   │ sampler  │   │ (FP16) │   │ 100-200│
 └────────────┘   └──────────┘   └──────────┘   └────────┘   └───┬────┘
        ↑                                                          │
        └──────────────── promote if winrate ≥ threshold ──────────┘
```

- **自对弈**：**96 个并发对局 worker + 1 个 NN server（max_batch 128）** + FP16 CUDA Graph；当前每个训练循环 **1000 局**（早期 b6c96 基线为 5000 局）。每手搜索量从 **M±R = 350±250**（100–600 visits）随机采样，`visit_decay>1` 时偏向较少访问；所有搜索手数都写入样本，并按 `visits/(M+R)` 加权。所有尺寸（含矩形）都走 C++ 搜索。2026-11-30 起目标模型为 b20c256，从随机权重重新开始；当前 self-play 用 FP16，TensorRT INT8 engine 已构建并完成 benchmark。
- **KataGo 式域随机化**：每局随机棋盘尺寸（`9x9/9x13/13x9/13x13/19x19/19x9` 等，最小 9×9）、贴目（N(7,1)，5% 用 σ=10 的极端贴目，四舍五入到 0.5）、ko 规则（simple/positional/situational）、数子规则（area/territory）、征税（none/seki/all）、多子自杀、button go、friendlyPassOk；5% 让子棋（2–9 子，贴目 0.5，固定 3-3 点而非星位）。被让子方（黑）只搜索 1/8–1/4，模拟较弱对手。规则/贴目信息进入网络 14 维全局特征。
- **SGF 存档**：每 100 局合并写入一个 SGF collection（`data/sgfs/itXXXXX/part_XXXXX.sgf`）；`RU[]` 留空，规则由根节点 `C[...]` 的随机组合决定；每一手都带 `C[BW=...;WW=...;SC=...;V=...;N=...;W=...]` 标签（黑白胜率、终局目差、该手访问数、根访问数、学习权重）。
- **数据落盘**：每个 shard 保存定长 `.npy` 文件（特征、稀疏策略、价值、归属、目差、元数据），支持 mmap 随机读取。
- **Shuffle**：按最近样本窗口建立索引，`RandomSampler(replacement=True)` 均匀采样；窗口外旧数据自动清理。
- **训练**：PyTorch，AdamW，warmup，policy/value/ownership/score/opponent-policy 多任务损失；FP16 混合精度（autocast + GradScaler，FP32 master weights），EMA，checkpoint 中 best/candidate 以 FP16 保存。
- **门控**：候选网络（训练权重的 EMA）与当前 best 网络对弈，交替黑白、固定 komi、低访问数，胜率超过阈值才晋升；门控可混合 19/13/9 路对局。晋升后 best 用于下一轮自对弈。
- **断点续训**：`state.json`、`train_latest.pt`、`best.pt`、`candidate.pt`，进程重启后从当前 iteration 继续。
- **时间戳日志**：自对弈/训练/门控/推理统计全部输出 `[YYYY-MM-DD HH:MM:SS]` 前缀；GTP 协议行保持原样，避免破坏 GUI 解析。

### INT8 / FP16 推理

- **目标推理精度为 TensorRT INT8**（b20c256，C=256）：batch=128 时 INT8 比 FP16 快约 1.37–1.41×。
- 安装：TensorRT **10.16.1.11 Linux CUDA 13.2**，engine 通过 ONNX + entropy calibrator 构建。
- 当前 `selfplay` 数据生成仍走 FP16 PyTorch（因为 INT8 engine 还没接进 NN server）；INT8 engine 已构建、精度对比完成。
- b6c96（C=96）INT8 没有收益，只作为历史基线；FP16 保留为训练精度和 CPU/兼容回退。
- 端到端 FP16 `GraphRunner`（含 H2D、CUDA Graph、输出回拷）batch=128 约 **3.0 ms / 41k evals/s**。
- CUDA Graph 按 batch bucket（8/16/32/64/96/128）捕获，一次 replay 完成整个网络。
- 共享内存批处理：每个 worker 一个请求槽，无 pickle 队列；GPU 服务一次收集最多 128 个叶子统一推理。
- 自对弈并发实测（128 局并发、batch≈120）：早期 b6c96 约 **14.8k evals/s，GPU 38%**；当前 b20c256 FP16 约 **3.2–3.5k evals/s，GPU 94%**。



### 搜索（Sakura Search）

在 AlphaZero PUCT 基础上加入 KataGo 验证过的高效组件，并针对 Python 实现做了分支裁剪：

| 组件 | 说明 |
|---|---|
| PUCT + FPU reduction | 未访问子节点用 `Q(parent) − c_FPU·√ΣP_explored`，避免高估 |
| Forced playouts | 根节点对已访问子节点保证 `√(k·P·N)` 次强制访问，避免噪声好手被埋没 |
| Policy target pruning | 生成训练策略前扣除强制访问带来的额外 playouts，解耦探索与目标 |
| Playout 随机化 | 每手 visits 从 350±250 采样，`visit_decay=2` 偏向低访问；样本按访问量加权 |
| Top-K expansion | 每节点只展开策略先验最高的 K 手（默认 48，根 64），分支从 362 降到 48 |
| Tree reuse | 落子后复用子树，下一手继续搜索 |
| Dirichlet noise | 根节点 0.75/0.25 混合，α 随合法点数缩放 |
| Temperature | 随手数从 0.8 退火到 0.2（半衰期 = 棋盘宽度） |
| **C++ core** | 所有尺寸（含矩形）的规则/特征/PUCT 由 `cpp/sakura_fast.cpp` 原生执行，pybind11 绑定，搜索期间释放 GIL；NN 评估通过回调交给 GPU 服务 |
| **Transposition table** | 可选节点级置换表（合并相同局面），`search.use_transposition: true`；默认关闭，因为低 visits 下哈希开销大于 Go 的置换收益 |

C++ 搜索与 Python 搜索的等条件对比（19×19，200 visits，随机评估器，5 次平均）：

| 实现 | ms/move | playouts/s | 加速 |
|---|---:|---:|---:|
| Python | 93.6 | 2136 | 1.00× |
| C++ | 22.4 | 8924 | **4.18×** |

C++ 置换表（节点合并）在 200 visits 下约 47.0ms vs 39.3ms（约 20% 开销），因此默认关闭；高 visits 分析局可用 `use_transposition: true` 启用。

本地 CPU 搜索微基准（19×19，200 visits，随机评估器，8 手平均，Python 实现）：

| top_k | ms/move | playouts/s | 相对 362 全宽 |
|---:|---:|---:|---:|
| 16 | 32.4 | 6176 | 3.09× |
| 32 | 35.6 | 5625 | 2.81× |
| 48 | 38.9 | 5142 | 2.57× |
| 96 | 52.3 | 3824 | 1.91× |
| 362 | 100.0 | 2000 | 1.00× |

因此 top-K 是**等访问数下更快的搜索**；它是否损失棋力由门控对局检验，K 可配置（设为 362 即退化为全宽 AlphaZero）。C++ 核可用 `search.fast_cpp: false` 回退到 Python（无编译器时自动回退）。

### 规则与网络

- 支持矩形棋盘的 Tromp-Taylor/area 与 territory 数子；贴目随机；ko 规则 simple/positional/situational；多子自杀（单子自杀始终禁手）；`taxRule=NONE/SEKI/ALL`（SEKI 当前按 NONE 计分，ALL 对每个棋块征 2 目）；button go（area 下第一次 pass 得 0.5 且不结束）；`friendlyPassOk` 近似实现为“有棋块仅剩 1 气时禁止 pass，除非棋盘无合法落子”。
- 让子棋：`handicap_mode: stones`，固定 3-3 点（19 路上是 3-3，不是 4-4 星位），最多 9 子；黑方是被让子方，搜索量为正常的 1/8–1/4；贴目 0.5，白先。SGF 写 `HA[N]` 和 `AB[...]`。
- 输入 15 个平面：棋盘掩码（矩形取左上 w×h）、己方/对方棋子、1/2/3 气棋子、劫点、最近 8 手 one-hot；14 个全局特征（贴目、宽、手数、连续 pass、ko one-hot、多子自杀、贴目奇偶、高、territory、tax seki/all、button、friendlyPass）。
- 网络：5×5 输入卷积 → 6 个 pre-activation 残差块（第 2、4 块带 global pooling bias）→ policy head（362 手 + 对手策略辅助头）与 value head（胜/负/和、标量目差、201-bin score belief、361 归属）。
- 损失：policy CE + 0.15·opponent policy CE + 1.5·value CE + 1.5·ownership MSE + 0.02·score Huber + 0.02·score belief（CE+CDF）。训练启用 8 重（正方形）/4 重（矩形）对称增强。

---

## 2. 快速开始（本地）

```bash
# Python 3.11+，CPU 即可跑通小棋盘 smoke test
pip install -r requirements.txt
pytest -q

# 端到端 smoke：9x9、2 个 worker、6 局、小网络，约 2-3 分钟（CPU）
python -m sakura.orchestrator --config configs/smoke_9x9.yaml --device cpu --iterations 1
```

产物：

```
runs/smoke/
  data/manifest.json          # shard 清单
  data/shard_i00000_00000/    # feat.npy, p_idx.npy, ...
  models/best.pt             # 门控通过的最强网络
  models/train_latest.pt     # 训练断点（含 optimizer/EMA）
  models/candidate.pt        # 候选（EMA）网络
  logs/train.csv             # 逐步损失
  logs/gate.jsonl            # 门控结果
  logs/iterations.jsonl      # 每轮汇总
```

### GTP 对弈（引擎）

`python -m sakura.gtp` 就是可对弈的引擎进程：加载 FP16 权重，搜索走 **C++ 核**，不依赖训练时的 GPU inference server。TensorRT INT8 engine 的目标是替换这里的本地推理；在接入前 GTP 仍是 FP16。

```bash
# 安装为命令（可选），之后可直接用 sakurago
pip install -e .
sakurago --visits 800

# 或用脚本
bash scripts/engine.sh --visits 800

# 手动指定
python -m sakura.gtp --config configs/sakura_19x19.yaml \
  --checkpoint runs/sakura19/models/best.pt --visits 800 --device cuda
```

- 支持 `boardsize`、`komi`、`play B D4`、`genmove W`、`undo`、`showboard`、`final_score` 等。
- 矩形棋盘扩展：`boardsize 13 9`，坐标按 13×9 处理。
- 可直接接 Sabaki / GoGui / gogui-twogtp 等 GTP 前端。
- 19×19 建议 `--visits 800+`；9×9 可用 200–400。
- 引擎与训练共用同一套 `cpp/sakura_fast.cpp` 搜索核；训练时只是把 NN 评估换成共享内存 GPU server，搜索逻辑完全相同。
- Windows 本地若没有 C++ 编译器/ninja，会自动回退 Python 搜索（可对弈但慢）；云端/Linux 使用 C++ 核。

### 搜索与模型基准

```bash
python scripts/bench_search.py
python scripts/bench_fast_tt.py
python -m sakura.bench --config configs/sakura_19x19.yaml --device cuda \
  --batches 1,16,32,64,96 --train-batch 256 --train-steps 5
```

---

## 3. 云端训练（AutoDL）

代码在本地开发，训练在 AutoDL 容器（RTX 4080 SUPER 32GB、128 vCPU、torch 2.12+cu130）上执行。所有同步/启动脚本在 `scripts/`。

### 3.1 配置 SSH

```bash
# 凭据放在 tools/cloud.json（已 gitignore），或使用环境变量
export SAKURA_SSH_HOST=connect.westc.seetacloud.com
export SAKURA_SSH_PORT=13535
export SAKURA_SSH_USER=root
export SAKURA_SSH_PASSWORD='...'
```

### 3.2 同步与启动

```bash
python scripts/sync_up.py                      # 打包并上传代码
python scripts/remote.py "cd /root/SakuraGo && nvidia-smi"
bash scripts/launch.sh configs/sakura_9x9.yaml runs/sakura9/orch.log --iterations 6
```

`launch.sh` 用 `setsid` 脱离 SSH 会话，日志写到 `runs/<name>/orch.log`。

### 3.3 监控

```bash
python scripts/remote.py "tail -40 /root/SakuraGo/runs/sakura19/orch.log"
python scripts/remote.py "tail -20 /root/SakuraGo/runs/sakura19/logs/gate.jsonl"
python scripts/remote.py "nvidia-smi"
```

### 3.4 云端环境

镜像自带 `torch 2.12.1+cu130`；仅需：

```bash
/root/miniconda3/bin/pip install pyyaml tensorboard pytest ninja
```

`ninja` 用于首次编译 C++ 搜索核（`torch.utils.cpp_extension.load`，约 30–60 秒，之后缓存）。`launch.sh` 已把 conda 的 bin 加入 PATH。云端训练数据放在数据盘：`/root/autodl-tmp/SakuraGo/runs/sakura19/data`，仓库内 `runs/sakura19/data` 是软链接；系统盘只保留代码、模型和日志。

---

## 4. 代码结构

```
sakura/
  go.py           # 矩形位棋盘规则、气/提子/劫、area/territory、tax/button/friendlyPass
  features.py     # 15 平面 + 14 全局特征
  net.py          # b20c256 / b6c96 网络、global pooling bias、score belief、损失
  mcts.py         # Python PUCT/FPU/forced playouts/target pruning/top-K（矩形 fallback）
  fast.py         # C++ 核的加载与 FastSearcher 包装
  augment.py      # 8 重（方形）/4 重（矩形）对称增强
  sgf.py          # SGF 导出（矩形 SZ[w:h]）
  sgf_io.py       # SGF 解析/回放校验
  evaluator.py    # 模型加载、共享内存批处理、CUDA Graph 推理服务
  selfplay.py     # 多尺寸/多规则自对弈、SGF、数据写入调度
  data.py         # shard 写入、manifest、mmap Dataset、稀疏策略
  train.py        # FP16 混合精度训练、EMA、checkpoint
  gate.py         # 候选 vs best 多尺寸门控
  orchestrator.py # 自对弈→训练→门控→晋升→清理 主循环
  gtp.py          # GTP 前端
  bench.py        # 模型/训练/搜索微基准
  probe_infer.py  # 推理服务吞吐探针
cpp/
  sakura_fast.cpp # C++ 矩形位棋盘/规则/特征/PUCT/置换表/pybind11
configs/
  sakura_19x19.yaml
  sakura_9x9.yaml
  smoke_9x9.yaml
scripts/
  sync_up.py      # SFTP 打包上传
  remote.py       # 远程执行命令
  launch.sh       # setsid 后台启动
  engine.sh       # GTP 引擎启动器
  bench_search.py
  bench_fast.py
  bench_fast_tt.py
  validate_sgf.py
tests/            # 规则/网络/FP16/INT8/MCTS/C++ 一致性测试
tools/            # 论文提取、调试脚本（cloud.json 不入库）
```

---

## 5. 数据格式

每个 shard 目录包含：

| 文件 | dtype / shape | 含义 |
|---|---|---|
| `feat.npy` | uint8 `[N,15,19,19]` | 网络输入平面（矩形棋盘放在左上角 w×h，mask 区分） |
| `glob.npy` | float16 `[N,14]` | 全局特征 |
| `p_idx/p_val/p_n` | uint16 `[N,64]` / uint8 `[N]` | 策略目标（稀疏，值归一化到 65535） |
| `o_idx/o_val/o_n` | 同上 | 下一手对手策略辅助目标 |
| `value.npy` | int8 `[N]` | 0=负/1=胜/2=和（当前行棋方视角） |
| `own.npy` | int8 `[N,361]` | 终局归属（当前行棋方视角，+1 己方） |
| `score.npy` | float16 `[N]` | 终局目差（当前行棋方视角） |
| `meta.npy` | uint16 `[N,4]` | (player, move_number, width, height) |
| `weight.npy` | float16 `[N]` | 该手训练权重 = visits/(M+R) |

> 表中的 `uint8/int8` 是特征/策略索引/价值标签的存储类型，不是网络权重；网络权重统一为 FP16。

样本在每个非 opening 手数记录，`weight = visits/(M+R)`；低访问手数仍参与训练但权重更低，不再区分 full/quick。

每个 SGF collection 文件包含多局（默认 100 局/文件，`selfplay.sgf_games_per_file` 可配；矩形棋盘用 `SZ[w:h]`）：

```
runs/sakura19/data/sgfs/it00000/part_00000.sgf
(;GM[1]FF[4]...SZ[9:13]KM[0.5]RU[]HA[2]AB[cc][qc]
 C[ko=simple;scoring=area;tax=none;multiSuicide=1;button=1;friendlyPass=1]
 ;W[er]C[BW=52.5;WW=47.5;SC=+3.5;V=410;N=600;W=0.68]
 ;B[cf]C[BW=51.8;WW=48.2;SC=+3.5;V=95;N=100;W=0.16]...;RE[B+3.5])
(;GM[1]FF[4]...SZ[19]...)
```

训练时所有尺寸共用同一 19×19 输入（棋盘放在左上角，mask 区分）；`meta` 的 width/height 用于对称增强与统计。

自对弈域随机化配置（`selfplay` 段）：

```yaml
board_sizes: {"19x19": 0.45, "13x13": 0.15, "9x9": 0.15, "13x9": 0.1, "9x13": 0.1, "19x9": 0.05}
komi_mean: 7.0
komi_std: 1.0
komi_extreme_prob: 0.05
komi_extreme_std: 10.0
ko_rules: {"positional": 0.45, "situational": 0.45, "simple": 0.1}
scoring_rules: {"area": 0.85, "territory": 0.15}
tax_rules: {"none": 0.8, "seki": 0.1, "all": 0.1}
multi_stone_suicide_prob: 0.5
button_prob: 0.5
friendly_pass_prob: 0.5
handicap_prob: 0.05
handicap_mode: stones
handicap_search_min: 0.125
handicap_search_max: 0.25
handicap_max: 3
```

---

## 6. 当前结果

### 6.0 当前 b6c96（2026-11-30 起）

```text
blocks       6
channels     96
params       1,081,794
初始化       随机
训练精度     FP16（autocast，FP32 master）
推理目标     TensorRT INT8（b20c256 基准；b6c96 不划算）
当前自对弈   FP16 PyTorch
训练 batch   256
自对弈       96 workers / 1 NN server / max_batch 128
搜索         每手 visits ~ 350±250，decay=2.0 偏向低访问
局数         1000 局/轮
数据          data/sgfs 为 SGF collection；shard 在数据盘
状态          iteration 0 进行中
```

当前 1 个 NN server、batch≈90–96；b6c96 端到端实测约 **16k evals/s**，1000 局预计约 1 小时。目标是先跑通“随机初始化 → 自对弈 → 训练 → 门控晋升”的可证明学习闭环。

### 附：b20c256 线程 benchmark（历史）

同一套 C++ 搜索，每个 worker 只跑 1 局，wall time 包含启动：

| workers | servers | max_batch | games/s |
|---:|---:|---:|---:|
| 32 | 4 | 16 | 0.122 |
| 64 | 4 | 16 | 0.144 |
| 128 | 4 | 16 | 0.140 |
| 64 | 2 | 32 | 0.194 |
| 128 | 2 | 64 | 0.200 |
| 96 | 1 | 96 | 0.220 |
| **128** | **1** | **128** | **0.237** |

结论：**games/s 口径下 128 workers + 1 server + batch128 最优**，比 32×4 约快 1.9×。原始数据见 [benchmarks/bench_threads.csv](benchmarks/bench_threads.csv)。

### b6c96 evals/s benchmark（19×19，10000 evals × 10 trials）

每个配置 10 轮，每轮 10000 次 NN 评估；steady 去掉第一轮预热：

| workers | steady evals/s |
|---:|---:|
| 64 | 8265 |
| **96** | **8425** |
| 128 | 7679 |
| 160 | 7208 |
| 192 | 7716 |
| 256 | 4583 |

结论：**b6c96 的最优并发仍是 96 workers + 1 server / max_batch 128**；64 很接近，128 以上开始下降，256 明显过订。1000 局/轮的训练配置已切到 96。

### 附：b20c256 evals/s benchmark（历史）

用真实 19×19 输入、1 个 NN server，每个配置做 10 轮，每轮正好 5000 次 NN 评估；表中 steady 为去掉第一轮预热后的平均：

| workers | steady evals/s |
|---:|---:|
| 16 | 1897 |
| 32 | 2852 |
| 64 | 3074 |
| 80 | 3024 |
| **96** | **3569** |
| 112 | 3165 |
| 128 | 3529 |
| 160 | 2355 |

结论：**纯 evals/s 最优是 96 workers + 1 server + batch 96–128**；112/128 反而因批处理/同步抖动下降，160 明显过订。最终训练配置切到 **96 workers / 1 server / max_batch 128**。

### 6.1 9×9 课程学习（历史）

> 这一节是早期 b6c96 的 9×9 课程实验，不是当前 b20c256 的结果。

> 实时结果见云端 `runs/sakura9/logs/`。以下数据在训练过程中更新。

| iteration | self-play games | samples | train loss | gate wins | winrate | promoted |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 500 | 12,531 | 4.22 | 61/100 | 61.0% | ✅ (+78 Elo) |
| 1 | 500 | ~20k | 3.87 | 47/100 | 47.0% | ❌ |
| 2 | 1000 | 13,350 | 3.83 | 111/200 | 55.5% | ✅ (+38 Elo) |
| 3 | 1500 | 34,500 | 3.87 | 101/200 | 50.5% | ❌ |

- 第 0 轮候选（训练 800 步）对随机初始网络 61% 胜率，晋升；说明策略/价值目标已开始提供有效学习信号。
- 第 1 轮门控 47%，未晋升；训练 loss 继续下降（policy 3.15、value 0.10），但 100 局门控的标准差约 5%，存在过拟合与噪声。
- 第 2 轮 200 局门控 55.5%（+38 Elo）晋升；同时把门控扩展到 200 局、阈值 53%，降低噪声。
- 第 3 轮 50.5% 未晋升，9×9 上出现平台；随后把 9×9 best 迁移到 19×19 继续训练。
- 发现早期 pass 导致对局过短（仅 ~13 个训练样本/局），已加入 `min_pass_move` 自对弈约束（9×9 = 90，19×19 = 250）以增加有效手数和价值样本。

（C++ 搜索上线后，9×9 自对弈服务 9.5–10k evals/s，1500 局约 8 分钟；门控 200 局约 2.8 分钟。）

### 6.2 多域 5000 局训练（b6c96 历史基线）

9×9 best 迁移到多域后，使用 **128 个并发对局、5000 局/训练循环**：

| 项目 | 数值 |
|---|---|
| 并发对局 | 128 |
| GPU batch | ≈100–124 |
| 端到端 | 6–9k evals/s（矩形局面走 Python 搜索，正方形走 C++） |
| 棋盘分布 | 19×19 45%、13×13 15%、9×9 15%、13×9/9×13 20%、19×9 5% |
| 贴目 | N(7,1)，5% σ=10，round 0.5 |
| ko | positional/situational/simple = 45/45/10% |
| 数子 | area 85% / territory 15% |
| 征税 | none 80% / seki 10% / all 10% |
| 自杀 | 多子自杀 50%；单子自杀始终非法 |
| button / friendlyPass | 各 50% |
| 让子 | 5%，2–9 子，贴目 0.5，固定 3-3 点；黑方搜索 ×1/8–1/4 |
| SGF | `runs/sakura19/data/sgfs/it00000/part_*.sgf`，每个文件 100 局 |
| 每轮 | 5000 局自对弈 + 3000 步训练 + 100 局多尺寸门控 |

实际 SGF 中可观察到 `SZ[9:13]`、`SZ[13:9]`、`KM[0.5..14.5]`、`HA[2]AB[...]`（固定 3-3 让子），以及 ko/scoring/tax/multiSuicide/button/friendlyPass 组合和每一手的 `BW/WW/SC/V/N/W` 标签。

SGF 可用规则引擎回放校验（对已保存棋谱抽样验证：全部合法，`RE` 与数子结果一致）：

```bash
python scripts/validate_sgf.py "runs/sakura19/data/sgfs/it00000/*.sgf" 100
```

### 6.3 FP16 / 吞吐（b6c96 历史基线）

| 项目 | 数值 |
|---|---:|
| 模型参数 | 1,066,329 |
| FP16 GraphRunner batch=128（含 H2D/回拷） | 3.0 ms，41k evals/s |
| 自对弈服务端到端（128 workers） | 14.8–16.6k evals/s，batch≈120，GPU 38% |
| 第一轮 5000 局 | 2172 秒（36.2 分钟） |
| 训练 3000 步 | 227 秒，约 3.4k samples/s，FP16 autocast |
| 门控 100 局 | 129 秒 |

纯网络推理 41k evals/s；自对弈端到端受每局搜索/批处理同步限制约 15k。再往上需要 C++ 游戏线程 + 单进程多 stream NN server + NN cache。

### 6.4 TensorRT INT8 实验（2026-11-29）

已安装 **TensorRT 10.16.1.11（Linux CUDA 13.2）**，导出 ONNX 并构建 engine，batch=128、RTX 4080 SUPER：

| engine | GPU compute | 等效 evals/s |
|---|---:|---:|
| TensorRT FP16 | 1.378 ms | **92.9k** |
| TensorRT INT8（entropy 校准） | 1.422 ms | 90.0k |
| TensorRT INT8-only（无 FP16 fallback） | 1.533 ms | 83.5k |
| PyTorch FP16 GraphRunner | 3.0 ms | 41k |

INT8 vs FP16 输出：

```text
policy top1 agree 99.2%
value agree       99.2%
ownership MSE     4.9e-7
score MAE         0.185
```

结论：**b6c96 上 INT8 没有明显快过 FP16**，即使使用 TensorRT；模型太小/通道数只有 96，INT8 的量化/内存开销抵消了 Tensor Core 收益。TensorRT FP16 本身比 PyTorch GraphRunner 快约 2.2 倍，是更实际的优化路径。

不同深度/宽度的实测（batch=128，19×19，TensorRT GPU compute；原始数据见 [benchmarks/trt_int8_shapes.csv](benchmarks/trt_int8_shapes.csv)）：

| blocks | C | params | FP16 ms | INT8 ms | INT8 加速 |
|---:|---:|---:|---:|---:|---:|
| 6 | 96 | 1.07M | 1.372 | 1.333 | **1.03×** |
| 6 | 128 | 1.86M | 1.804 | 1.768 | 1.02× |
| 6 | 192 | 4.12M | 3.233 | 2.626 | 1.23× |
| 6 | 256 | 7.26M | 5.342 | 3.897 | **1.37×** |
| 6 | 384 | 16.19M | 10.909 | 7.450 | **1.46×** |
| 12 | 96 | 2.07M | 2.436 | 2.398 | 1.02× |
| 12 | 256 | 14.34M | 10.024 | 7.172 | 1.40× |
| 12 | 384 | 32.13M | 20.641 | 13.722 | 1.50× |
| 18 | 96 | 3.06M | 3.445 | 3.472 | 0.99× |
| 18 | 256 | 21.43M | 14.715 | 10.440 | 1.41× |
| 18 | 384 | 48.07M | 30.306 | 20.003 | **1.52×** |

规律：

- **深度本身不带来 INT8 收益**：C=96 时 6/12/18 block 都是 1.0× 左右；
- **通道宽度是关键**：C=256 开始约 1.4×，C=384 约 1.5×；
- 绝对吞吐仍随模型变大而下降：b18c384 INT8 只有约 6.4k evals/s，b6c384 约 17k，b6c256 约 33k；
- 所以“INT8 明显快”的最小实用宽度是 **C≥256**，不是加 block。

工具：

```bash
python tools/export_onnx.py
python tools/make_calib.py
python tools/build_trt_int8.py [--no-fp16]
python tools/trt_compare.py
python tools/bench_trt_shapes.py
```

TensorRT 安装位置：`/root/autodl-tmp/TensorRT-10.16.1.11`。

### 6.5 论文技术覆盖

| KataGo 论文技术 | SakuraGo 状态 |
|---|---|
| PUCT + FPU reduction | ✅ |
| Playout 随机化 | ✅ 每手 visits 350±250，decay=2 偏向低访问，按访问量加权 |
| Forced playouts + policy target pruning | ✅ |
| Global pooling bias | ✅ 残差块与 policy/value head |
| Auxiliary opponent policy target | ✅ |
| Ownership target / head | ✅ |
| Score target / head | ✅ 标量目差 + 201-bin score belief（CE+CDF，`score_bins` 可配） |
| Game-specific features | ✅ 气/劫/最近 8 手/贴目/矩形尺寸/规则；ladder/pass-alive 未实现 |
| Multi-size (矩形) / multi-komi / multi-ko / scoring / tax / suicide / button / friendlyPass / handicap | ✅（SEKI 征税暂按 NONE 计分） |
| SWA / EMA、moving window、gating | ✅ |
| 8-fold dihedral augmentation | ✅ `train.augment: true`（矩形为 4 重） |
| Score belief distribution | ✅ 201-bin，CE+CDF |
| 自对弈 SGF | ✅（额外） |
| 128 局并发 + FP16 + CUDA Graph + C++ 搜索 | ✅（工程增强） |
| Transposition table 节点合并 | ✅ 可选，默认关闭（200 visits 下约 20% 开销） |

---

## 7. 已知限制与后续路线

- 当前 Python 规则/搜索易读但非极致性能；C++ 核已覆盖所有尺寸的位棋盘/规则/特征/PUCT。后续可把自对弈调度也下沉到 C++。
- 未实现 ladder / pass-alive 等高级输入特征；b20c256 仍小于 KataGo 的 transformer 网络，19×19 从零训练需要大量算力。
- `taxRule=SEKI` 暂按 NONE 计分；`friendlyPassOk` 为近似实现（有棋块仅剩 1 气时禁 pass，除非无合法落子）。这两项需要完整 seki/死活分析才能严格对齐 KataGo。
- 门控混合 19/13/9 路，暂不含矩形；后续可加入矩形门控、SPRT、按尺寸维护 best。
- 后续：SPRT 门控、ladder/pass-alive 特征、C++ 自对弈端到端、更高效的多 stream NN server。

---

## 8. 参考

- David J. Wu, *Accelerating Self-Play Learning in Go*, arXiv:1902.10565.
- KataGo: https://github.com/lightvector/KataGo （仅参考架构与训练思想，未使用其权重）。

## 9. 许可证

MIT License，见 [LICENSE](LICENSE)。
