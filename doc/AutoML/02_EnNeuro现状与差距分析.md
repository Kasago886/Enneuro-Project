# EnNeuro 现状盘点与 AutoML 差距分析

> 分析日期：2026-11-04
> 文档版本：v1.0
> 分析对象：`code/eneuro`（框架核心，约 9.6k 行）、`code/web_server`（FastAPI 服务）、`frontend_static/index.html`（单页前端）
> 分析方法：逐文件阅读源码，抽取可复用的接口契约（签名级），并验证关键行为（含运行时验证）

---

## 一、结论速览

| 结论 | 说明 |
|---|---|
| **可行** | EnNeuro 的模型构建是**纯 JSON 配置驱动**（`preset` / `type` / `layers`），优化器、损失、数据管道都有清晰的构造签名，具备把「配置 → 训练 → 指标」包成一个可搜索目标函数的最小闭环 |
| **主要阻碍** | 训练器（`Trainer`）不返回指标、早期停止路径存在**运行时崩溃 Bug**、缺少 Dropout / 学习率调度 / 种子管理 / 参数量与延迟度量，这些必须先补齐才能承载大规模试验 |
| **推荐路线** | 先做「低依赖、纯 NumPy 实现」的 HPO（Random → TPE → Hyperband/ASHA），再做「配置级 NAS（进化搜索 + 零成本代理）」，最后接入 Web 控制台 |
| **不建议** | DARTS 类可微 NAS（需二阶梯度/卷积权重共享，框架缺少 `Tensor` 级 autograd 泛化能力与显存管理）、大规模分布式搜索（Web 层是单进程线程模型） |

---

## 二、框架能力矩阵

### 2.1 核心运行链路

```
Dataset ──► DataLoader ──► Trainer.fit ──► model(Xb) ──► loss_fn ──► loss.backward() ──► optimizer.step()
                │              │
                │              └─► on_batch_end / on_epoch_end / on_train_end 回调
                └─► (Xb, yb) Tensor 批次
```

| 模块 | 关键文件 | 现状 | 对 AutoML 的意义 |
|---|---|---|---|
| 自动微分 / Tensor | [core.py](../../code/eneuro/base/core.py) | `Tensor` + `Function` 定义式反传（define-by-run），`Config.using_config('train' / 'enable_backprop', ...)` 控制模式 | 可以直接跑任意试验；但无 `no_grad` 的轻量推理 API，评估阶段靠上下文管理器 |
| 算子 | [functions.py](../../code/eneuro/base/functions.py)（2.5k+ 行） | conv/pooling/relu/sigmoid/softmax/flatten 等；部分带 CUDA C 快路径 | 影响单试验耗时，进而影响搜索预算 |
| 层与模型 | [module.py](../../code/eneuro/nn/module.py) | `Linear` `Conv2d` `Deconv2d` `BatchNorm` `BatchNorm2d` `FusedConvReLU` `FusedConvBNReLU` + 组合体 `Sequential` `MLP` `CNNWithPooling` `LeNet` `AlexNet` `VGG` `ResNet18` `ResidualBlock` | **搜索空间可直接映射到这些构造参数**；但缺少可参数化的通用 CNN 构建器 |
| 损失 | [loss.py](../../code/eneuro/nn/loss.py) | `MSELoss` `SoftmaxWithLoss` `SigmoidWithLoss` `CrossEntropyLoss` | 目标函数可用分类损失/准确率；无 label smoothing |
| 优化器 | [optim.py](../../code/eneuro/nn/optim.py) | `SGD` `MomentumSGD` `Adam`，统一签名 `(params, lr=0.01, l2_lambda=0., l1_lambda=0., ...)` | 可直接作为搜索维度；**权重衰减参数并未命名为 weight_decay**，且只对 `name == 'W'` 生效 |
| 训练器 | [trainer.py](../../code/eneuro/train/trainer.py) | `Trainer(model, loss_fn, optimizer, ..., on_epoch_end, on_batch_end, on_train_end)`、`init_early_stop()`、`request_stop()`；`Evaluator` 独立存在 | 是 AutoML 的**唯一训练入口**，但存在多处契约缺口（见 §4） |
| 指标 | [metrics.py](../../code/eneuro/train/metrics.py) | `accuracy(topk)` `confusion_matrix` `precision_recall_f1` `ClassificationReport` | 目标函数可直接用；支持 Top-K 与 macro/micro F1 |
| 数据 | [dataset.py](../../code/eneuro/data/dataset.py)、[dataloader.py](../../code/eneuro/data/dataloader.py)、[transform.py](../../code/eneuro/data/transform.py) | `Dataset` 基类 + `DataLoader(num_workers, prefetch_factor)`；transform 提供 flip/rotate/crop/noise 等函数（**函数式，非可组合策略对象**） | DataLoader 支持多进程；但 Windows 下 `mp.Process` + 试验级并发有冲突风险 |
| 序列化 | [serializer.py](../../code/eneuro/utils/serializer.py) | `save/load`（JSON）、`save_checkpoint/load_checkpoint`（含 optimizer 状态）、二进制版本 | **Hyperband / PBT 需要的「训练中断 → 续训」能力已具备** |
| 图优化（AO） | [ao/](../../code/eneuro/ao/__init__.py) | `auto_optimize`（算子融合）、`AutoCastManager`/`GradScaler`（混合精度）、`QuantizeManager`（量化） | AutoML 的**协同维度**：可把「融合开关 / 精度策略 / 量化位宽」纳入联合搜索 |
| Web 服务 | [web_server/](../../code/web_server/main.py) | FastAPI + 4 个业务路由；训练任务用 `threading.Thread` + `queue.Queue` + SSE 推送 | AutoML 的交互层范式已确定，可直接复用「线程 + 队列 + SSE」模式 |
| 前端 | [frontend_static/index.html](../../frontend_static/index.html)（1508 行单页） | 原生 HTML/JS + ECharts，`nav` 切换卡片式面板 | 新增「自动调参」页签成本低 |
| Web 模型注册表 | [model_registry.py](../../code/web_server/services/model_registry.py) | `LAYER_REGISTRY` 白名单 + `PRESET_MODELS` 12 个预置 + `build_model_from_config(config) -> (model_id, model)` | **AutoML 的试验产物天然可序列化**：搜索空间的一个点就是一份 model config JSON |

### 2.2 关键接口契约（AutoML 目标函数必须遵守）

```python
# 1) 模型构建（Web 侧统一入口，纯 JSON）
model_id, model = build_model_from_config({
    "preset": "LeNet",                                    # 或者
    # "type": "VGG", "params": {"cfg": "VGG11", ...},     # 或者
    # "layers": [{"type": "Conv2d", "params": {...}}, ...]
})

# 2) 数据
train_loader, val_loader = load_dataset_for_training(dataset_id, batch_size, val_split)

# 3) 优化器 / 损失
optimizer = Adam(model.params(), lr=cfg["lr"], l2_lambda=cfg.get("l2_lambda", 0.0))
loss_fn = SoftmaxWithLoss()

# 4) 训练（无返回值；只能通过回调采集指标）
trainer = Trainer(model, loss_fn, optimizer,
                  on_epoch_end=on_epoch_end, on_batch_end=on_batch_end)
trainer.fit(train_loader, val_loader, epochs=E, batch_size=B, device="cpu", verbose=False)
```

三个必须注意的隐含契约：

1. **参数是惰性初始化的**：`Linear.W` / `Conv2d.W` 在首次 `forward` 时才根据输入形状创建（[module.py:108](../../code/eneuro/nn/module.py:108)、[module.py:157](../../code/eneuro/nn/module.py:157)）。因此「参数量统计」必须发生在一次 dummy forward 之后。
2. **设备切换靠 `Layer.to(device)` 递归转换参数**，训练前 `Trainer.fit` 内部会调用 `model.to(device)`；`Tensor.to()` 对已有计算图的对象会重建数据。
3. **训练/推理模式靠全局 `Config.train` 而非 `model.train()/eval()`**（[core.py:39](../../code/eneuro/base/core.py:39)）。这一全局状态在并发试验中会互相污染 —— 这是并发设计的硬约束。

---

## 三、现有能力中「可直接复用」的部分

| 复用点 | 复用方式 |
|---|---|
| `build_model_from_config` | NAS 与 HPO 的「配置 → 实例」翻译器；搜索空间建议直接输出同构 JSON |
| `Serializer.save_checkpoint / load_checkpoint` | 多保真度搜索的分支续训、PBT 的权重继承、最佳试验落盘到 `saved_models/` |
| `Trainer` 的三个回调 | 指标采集点：`on_epoch_end` 给出 `{epoch, train_loss, val_loss, train_acc, val_acc}`；`on_batch_end` 给出批级 loss/acc |
| `Trainer.request_stop()` | 剪枝信号：回调里调用它即可在 epoch 边界安全退出（`fit` 每 epoch 检查 `_stop_requested`） |
| `train.metrics` | 目标值计算（accuracy / macro-F1 / 混淆矩阵派生的 balanced accuracy） |
| `task_manager.py` 的线程+队列范式 | AutoML 试验执行器的并发骨架与 SSE 推送格式 |
| `ao.auto_optimize` / `AutoCastManager` | 作为联合搜索空间中的布尔/枚举维度 |

---

## 四、差距清单（Gap Analysis）

按「是否阻塞 AutoML 落地」分为 **P0（阻塞）**、**P1（影响效果）**、**P2（体验/工程性）**。

### P0 — 阻塞项

| 编号 | 差距 | 证据 | 影响 | 建议补齐方式 |
|---|---|---|---|---|
| **G1** | 早停触发时格式化字符串崩溃 | [trainer.py:164](../../code/eneuro/train/trainer.py:164)：`f"{self.best_val_loss:.4f if self.mode == 'loss' else self.best_val_acc:.4f}"`，实测抛 `ValueError: Invalid format specifier ...`（已用 Python 复现） | **任何依赖早停/剪枝的搜索都会在命中时直接崩掉** | 改为 `f"{(a if cond else b):.4f}"`；属 1 行修复，但必须先做 |
| **G2** | `best_val_loss` / `best_val_acc` 只在对应 `mode` 下更新 | [trainer.py:138-149](../../code/eneuro/train/trainer.py:138)（`mode='loss'` 时 `best_val_acc` 恒为 0.0） | AutoML 目标值无法从 trainer 读取「历史最优」，只能自行跟踪 | 目标函数自带 `best_metric` 跟踪（AutoML 侧解决）；同时建议 trainer 两个指标都无条件更新 |
| **G3** | `Trainer.fit` 无返回值 | [trainer.py:179](../../code/eneuro/train/trainer.py:179) `def fit(...)` 结尾无 `return` | 无法 `metric = trainer.fit(...)`，每个试验都要写回调闭包 | AutoML 侧用 `TrialRecorder` 统一采集；建议后续返回 `history` 字典 |
| **G4** | `on_epoch_end` 里的 `train_loss/train_acc` 实际是验证集指标 | [trainer.py:227-238](../../code/eneuro/train/trainer.py:227) 注释「不重复跑训练集，用 val 指标近似」 | AutoML 报告里「训练/验证曲线」重合，无法诊断过拟合；多保真度剪枝只能用 val 指标（可接受，但需文档化） | 建议 M0 阶段修正为累积训练指标（`_one_step(training=True)` 内已累计 `loss_sum/acc_sum`，可顺手导出） |
| **G5** | 无全局种子管理 | 全仓库 `grep seed` 无命中；`DataLoader` 用 `random.shuffle`，`Linear._init_W` 用 `xp.random.randn` | **试验不可复现**，搜索结论不可信 | 新增 `eneuro/utils/seeding.py`：`set_seed(seed)` 统一设置 `random` / `numpy` / `cupy` |
| **G6** | 无 Dropout 层 | [module.py](../../code/eneuro/nn/module.py) 无 `class Dropout`；`functions.py` 亦无 `dropout` | 搜索空间缺少最常用的正则化维度；小数据集上精度上限受限 | 新增 `F.dropout(x, ratio, mask)` + `nn.Dropout`（依赖 `Config.train` 开关） |
| **G7** | 无学习率调度器 | `grep Scheduler` 无命中；`Adam.step` 直接读 `self._state['lr']` | 无法搜索 cosine/warmup 等策略；且**搜索出的 lr 若不衰减，会系统性偏向小 lr**，搜索结论失真 | 新增 `nn/optim.py` 内的 `LRScheduler`（StepLR / CosineAnnealingLR / Warmup+Cosine），并在 `Trainer` 每 epoch 调用 |

### P1 — 影响搜索质量

| 编号 | 差距 | 影响 | 建议 |
|---|---|---|---|
| **G8** | 权重衰减语义不直观：只有 `l2_lambda`，且 [optim.py:105](../../code/eneuro/nn/optim.py:105) 中 `if param.name != 'W': return grad_data`，偏置/BatchNorm 参数被跳过 | 搜索 `l2_lambda` 时的最优值与其他框架（PyTorch `weight_decay`）不可比 | 文档明确语义；可增加 `weight_decay` 别名参数 |
| **G9** | 无参数量 / FLOPs / 推理延迟度量 | 多目标优化（精度 vs 体积 vs 延迟）缺少客观量 | 新增 `eneuro/utils/model_stats.py`：`count_params(model)`（首次 forward 后调用）、`measure_latency(model, input_shape, device, warmup, repeat)` |
| **G10** | 无模型深拷贝 | 试验需要「保存最佳权重快照」时无法 `copy.deepcopy(model)`（Tensor 持有计算图弱引用） | 用 `to_dict()/from_dict()` 做权重快照（`Module` 已实现），或重建模型 + `Serializer` |
| **G11** | 数据增强是函数式 API（`compose(hflip, rotate, ...)`），非可配置策略对象 | 无法把「增强策略」作为搜索维度（AutoAugment 类） | M3 后再做；先用固定增强 + 搜索 `dropout` / `l2` |
| **G12** | `Layer` 无 `train()/eval()` | 并发试验共享全局 `Config.train`，互相污染 | AutoML 侧强制串行训练（线程数=1 执行训练），或用进程隔离 |

### P2 — 工程性

| 编号 | 差距 | 建议 |
|---|---|---|
| **G13** | Web 层无任务队列/并发配额，`_tasks` 是进程内字典 | AutoML 服务复用同一模式，但需增加 `max_concurrent` 与资源锁（GPU 独占） |
| **G14** | 无实验记录持久化（训练指标只在内存与 SSE 流里） | AutoML 的 `storage.py` 用 SQLite 落盘，顺带给训练任务补 `runs` 表 |
| **G15** | `DataLoader(num_workers>0)` 用 `mp.Process`，Windows 下与「试验级并发」叠加易死锁 | AutoML 默认 `num_workers=0`；多试验并行推荐多进程 + 每进程 1 GPU/无 GPU |
| **G16** | `requirements.txt` 只声明 numpy/opencv，但代码依赖 matplotlib/seaborn/scipy/fastapi | 文档中标注实际依赖；AutoML 建议**零新增依赖**（纯 numpy + stdlib sqlite3） |
| **G17** | README 中 `Trainer(model, optimizer, loss_fn)` 的参数顺序与实现相反 | 文档纠偏（实现为 `Trainer(model, loss_fn, optimizer)`） |

---

## 五、AutoML 在本项目中的现实边界

### 5.1 现实可行的部分

| 能力 | 可行性 | 依据 |
|---|---|---|
| 超参数搜索（lr、batch、l2、optimizer、dropout） | ★★★★★ | 目标函数是「构建→训练→读指标」的纯 Python 函数，无框架侵入 |
| 多保真度搜索（Hyperband / ASHA） | ★★★★☆ | `request_stop()` + `Serializer` 已能支持 epoch 粒度的中断/续训 |
| 早停剪枝（Median / SuccessiveHalving） | ★★★★☆ | 同上，但需先修 G1 |
| 配置级 NAS（选择预置网络 + 通道/深度参数） | ★★★★☆ | `PRESET_MODELS` + `layers` JSON 已是现成编码方式 |
| 进化式 NAS（Regularized Evolution） | ★★★☆☆ | 需新增可参数化的动态 CNN 构建器与变异算子 |
| 零成本代理（params / NASWOT / grad_norm） | ★★★☆☆ | 需要一次前向 + 若干次反向，CPU 上可接受；SynFlow 需迭代多轮，代价略高 |
| 与 AO 联动的「精度-性能」联合搜索 | ★★★☆☆ | `auto_optimize` / `AutoCastManager` / `QuantizeManager` 可作枚举维度，但 latency 测量噪声大 |
| Web 端可视化（试验表格 + 平行坐标 + 重要性） | ★★★★☆ | 现有 SSE + ECharts 范式可直接扩展 |
| DARTS / 权重共享 supernet | ★☆☆☆☆ | 需要可微架构参数、二阶梯度、显存复用；`Tensor` 反传按 `Function` 定义，改造成本高 |
| 分布式并行搜索 | ★☆☆☆☆ | Web 层单进程；CUDA 侧有显存池与全局状态，跨进程共享困难 |

### 5.2 明确不做（当前阶段）

- 分布式 / 多机调度（Ray 风格）
- 自动特征工程、AutoAugment、自动损失函数搜索
- 可微 NAS、Transformer 结构搜索
- 端到端「上传数据 → 自动出最佳模型」的黑盒服务（保留人类可读的搜索报告）

---

## 六、与既有三个「自动」特性的关系

项目已有三条自动化主线，AutoML 是第四条，且可与前三条叠加成联合搜索：

| 自动化能力 | 模块 | 自动化对象 | 与 AutoML 的关系 |
|---|---|---|---|
| 自动混合精度（AMP） | `ao/cast.py` | 数值精度策略 | 搜索维度：`dtype ∈ {fp32, fp16+loss_scale, bf16}`，目标可含「吞吐」 |
| 自动融合算子 | `ao/graphoptimizer.py` | 计算图算子融合 | 搜索维度：`fusion ∈ {on, off}`；同时是**加速单试验的手段**（让搜索更快） |
| 自动量化 | `ao/quantize.py` | 权重量化位宽 | 搜索维度：`bits ∈ {8, 16, 32}`，多目标：精度 vs 模型体积 |
| **AutoML** | 新增 `automl/` | **超参数 + 网络结构** | 上层调度器：把前三条的开关作为搜索空间的一部分 |

> 建议在文档与汇报中统一表述为「**四层自动优化栈**：AutoML（搜索层）→ 自动融合（图优化层）→ 自动混合精度（数值层）→ 自动量化（压缩层）」。

---

## 七、下一步

- 技术选型与算法细节见 [01_AutoML技术调研.md](./01_AutoML技术调研.md)
- 架构与实现方案见 [03_AutoML实现方案.md](./03_AutoML实现方案.md)
- 排期、任务拆解与验收标准见 [04_实施计划与验收标准.md](./04_实施计划与验收标准.md)
