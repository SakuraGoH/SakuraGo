# SakuraGo Test Report

日期：2026-11-30  
代码版本：本地 `main`（b6c96，FP16 训练；b20c256/INT8 保留为架构基准）  
许可证：MIT

## 1. 环境

| 环境 | 配置 |
|---|---|
| 本地 | Windows 11，Python 3.11，MSVC 2026，PyTorch XPU/CPU |
| 云端 | AutoDL，RTX 4080 SUPER 16GB，Python 3.12，PyTorch 2.12.1+cu130，驱动 595.71.05 |
| 搜索 | C++ pybind11 扩展 `cpp/sakura_fast.cpp` |
| 推理 | FP16（CUDA），CPU 回退 FP32 |

## 2. 单元测试

命令：

```bash
python -m pytest tests -q
```

结果：

```text
46 passed in 9.5s
```

覆盖：

- 围棋规则：提子、劫、自杀、area/territory、tax、button、friendlyPass、矩形棋盘
- 特征编码：15 平面 + 14 全局特征，C++ 与 Python 逐位一致
- 网络：前向形状、损失反传、score belief
- MCTS：PUCT、FPU、forced playouts、tree reuse、policy target
- C++：棋盘/规则/搜索与 Python 对齐（含 9×13、13×9）
- 数据：shard 格式、mmap、meta `(player, move, w, h)`、augment
- SGF：导出/解析/回放校验、矩形 `SZ[w:h]`、SGF collection 拆分
- 门控/自对弈 smoke：6 局端到端
- 让子：固定 3-3、最多 9 子、被让子方 1/8–1/4 搜索
- 每手 visits 350±250、decay=2；weight=visits/(M+R) 写入 shard 并加权训练

## 3. SGF collection 验证

自对弈 SGF 每 100 局合并为一个 collection 文件：

```text
data/sgfs/itXXXXX/part_00000.sgf
```

云端抽样：

```text
python scripts/validate_sgf.py "runs/sakura19/data/sgfs/it00001/*.sgf" 3
```

结果：

```text
300/300 games validated in 3 files
```

说明：`split_collection` 能正确拆分连续 SGF game tree，逐局回放合法，`RE` 与规则引擎一致。

## 4. 端到端训练循环（b6c96 历史基线）

| 阶段 | 结果 |
|---|---:|
| 自对弈 | 5000 局，2172 秒（36.2 分钟） |
| 样本 | 366,238 |
| 训练 | 3000 步，227 秒 |
| 门控 | 100 局，53%，未晋升 |
| 自对弈吞吐 | 14.8–16.6k evals/s |

第二轮 5000 局 + 训练 + 门控（50%，未晋升）也完整跑通。  
这些是早期 b6c96 基线；当前已回到 b6c96 重新训练，先证明可学习性。

## 5. TensorRT FP16 / INT8 benchmark

条件：TensorRT 10.16.1.11（Linux CUDA 13.2），batch=128，19×19，RTX 4080 SUPER，GPU compute time。

| blocks | C | params | FP16 ms | INT8 ms | INT8 加速 |
|---:|---:|---:|---:|---:|---:|
| 6 | 96 | 1.07M | 1.372 | 1.333 | 1.03× |
| 6 | 128 | 1.86M | 1.804 | 1.768 | 1.02× |
| 6 | 192 | 4.12M | 3.233 | 2.626 | 1.23× |
| 6 | 256 | 7.26M | 5.342 | 3.897 | 1.37× |
| 6 | 384 | 16.19M | 10.909 | 7.450 | 1.46× |
| 12 | 96 | 2.07M | 2.436 | 2.398 | 1.02× |
| 12 | 256 | 14.34M | 10.024 | 7.172 | 1.40× |
| 12 | 384 | 32.13M | 20.641 | 13.722 | 1.50× |
| 18 | 96 | 3.06M | 3.445 | 3.472 | 0.99× |
| 18 | 256 | 21.43M | 14.715 | 10.440 | 1.41× |
| 18 | 384 | 48.07M | 30.306 | 20.003 | 1.52× |

完整 CSV：[benchmarks/trt_int8_shapes.csv](benchmarks/trt_int8_shapes.csv)。

b6c96 INT8 vs FP16 精度：

```text
policy top1 agree 99.2%
value agree       99.2%
ownership MSE     4.9e-7
score MAE         0.185
```

结论：

- b6c96 上 INT8 只快约 3%，不值得；
- INT8 的明显收益从 C=256 开始（约 1.37–1.41×），C=384 约 1.5×；
- 深度本身不带来 INT8 收益，宽度才是关键；
- TensorRT FP16 b6c96 约 92.9k evals/s，明显快于 PyTorch GraphRunner 的 41k。

## 6. 当前 b20c256

| 项 | 值 |
|---|---:|
| blocks / channels | 20 / 256 |
| 参数 | 24,146,162 |
| 初始化 | 随机 |
| 训练 batch | 64 |
| 自对弈 | 96 workers / 1 server / batch128 |
| 状态 | iteration 0 运行中 |

b6c96（1,081,794 参数）；搜索 每手 visits 350±250，decay=2，按访问量加权；1 server 端到端约 16k evals/s；单轮 1000 局需要数小时。TensorRT INT8 engine 已构建（C=256 预计 1.37–1.41×），但当前 self-play 仍用 FP16 生成数据。19×19 5000 evals×10 的 evals/s benchmark 最优为 96 workers / 1 server（steady 3569 evals/s；128 为 3529；160 为 2355）。当前没有 b20c256 的门控/棋力结论。

## 7. 复现命令

```bash
pip install -r requirements.txt
python -m pytest tests -q

# 本地 smoke
python -m sakura.orchestrator --config configs/smoke_9x9.yaml --device cpu --iterations 1

# 云端训练
bash scripts/launch.sh configs/sakura_19x19.yaml runs/sakura19/orch.log --iterations 4

# TensorRT 实验
python tools/export_onnx.py
python tools/make_calib.py
python tools/build_trt_int8.py
python tools/trt_compare.py
python tools/bench_trt_shapes.py
```

## 8. 已知限制

- `taxRule=SEKI` 暂按 NONE 计分；
- `friendlyPassOk` 为近似实现；
- 未实现 ladder/pass-alive 特征；
- b20c256 从随机开始，尚无可报告棋力；
- SGF collection 需要支持 collection 的查看器/脚本。
