# AutoML 技术调研报告

> 调研日期：2026-11-04
> 文档版本：v1.0
> 调研目标：为 EnNeuro（纯 NumPy + 可选 CuPy/CUDA C 后端的轻量 CNN 框架）选出一套**单机可落地、零新增依赖可接受、能在 MNIST / FashionMNIST / CIFAR-10 规模上产生可见收益**的 AutoML 方案
> 调研方式：检索并阅读原始论文（JMLR / NeurIPS / ICML / AAAI / MLSys / ICLR）与主流框架官方文档（Optuna / Ray Tune / NNI / AutoKeras / auto-sklearn），所有结论均标注可核验来源

---

## 一、AutoML 的问题边界与本项目取舍

学术上的 AutoML 通常包含四个子问题：

| 子领域 | 优化对象 | 典型方法 | 本项目是否做 |
|---|---|---|---|
| **HPO**（超参数优化） | lr、batch size、正则强度、优化器、dropout… | Grid / Random / BO(TPE, GP-EI) / Hyperband / BOHB / PBT | ✅ **主战场** |
| **NAS**（网络结构搜索） | 层类型、通道数、深度、连接方式 | RL-NAS / DARTS / 进化 / 权重共享 / 零成本代理 | ✅ **做 NAS-lite**（离散、小空间、代理预筛） |
| **Meta-Learning** | 从历史任务迁移「好的初始配置」 | Auto-sklearn 的 meta-features | ⚠️ 只做「配置模板 + 区间迁移」，不做学习器 |
| **Data Augmentation Search** | 增强策略组合与强度 | AutoAugment / RandAugment | ❌ 当前不做（框架的 transform 是函数式，无策略对象） |

**范围裁剪原则**：可解释、可复现、可单机跑完、能与现有 `Trainer` / `build_model_from_config` / AO 模块组合。因此在「算法先进程度」与「工程可控性」之间一律选择后者。

---

## 二、HPO 算法族

### 2.1 Grid Search

- 复杂度 `O(∏|G_i|)`，维度一高就不可行。
- Bergstra & Bengio 用高斯过程分析指出：多数数据集上**只有少数超参真正重要**，而网格搜索恰恰把预算浪费在无关维度上，因此是最差的默认选择（[JMLR v13, 2012](https://www.jmlr.org/papers/v13/bergstra12a.html)）。
- 适用：≤3 维、需要「完整热力图」的演示场景。

### 2.2 Random Search

```
for i in range(N):
    cfg = {k: dist[k].sample() for k in space}
    score[cfg] = train_and_eval(cfg)
```

- 论文核心结论：在**同等算力**下，随机搜索「用很小一部分时间就能找到与网格搜索相当或更好的模型」（[JMLR v13](https://www.jmlr.org/papers/v13/bergstra12a.html)）。
- 直觉：若只有 k 个维度有效，随机采样在有效子空间的覆盖密度远高于网格。
- 论文明确把随机搜索定位为「评判自适应算法的自然基线」——**本项目的所有后续算法都必须与它对比才有说服力**。

### 2.3 贝叶斯优化：GP-EI 与 TPE

**GP-EI**（Snoek et al., [arXiv:1206.2944](https://arxiv.org/abs/1206.2944)）：高斯过程后验 + Expected Improvement 采集函数；实现需要核函数、`numpy.linalg.cholesky`（O(n³)）与 EI 闭式解。适合 ≤8 维、每次评估昂贵、噪声小的串行场景。

**TPE**（Bergstra et al., [NeurIPS 2011](https://papers.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html)）：

```
D = []
while budget:
    if len(D) < n_startup_trials:
        x = random_sample()
    else:
        y_star = quantile([y for _, y in D], gamma)     # 分位阈值
        l(x) = KDE({x_i : y_i <= y_star})               # "good" 组密度
        g(x) = KDE({x_i : y_i >  y_star})               # "bad" 组密度
        x = argmax_{x in candidates} l(x) / g(x)        # 等价于最大化 EI
    y = train(x); D.append((x, y))
```

- 原始动机：构造 `P(y|x)` 的响应面，其中很多超参在其他超参给定时是无关的，从而天然适配**条件搜索空间**。
- Optuna 的工程默认值可直接照抄：`n_startup_trials=10`（前 10 个 trial 纯随机）、`n_ei_candidates=24`（每次采 24 个候选算 EI 取最优）、`multivariate`、`constant_liar=True`（并行时对未完成 trial 做虚拟填充）（[TPESampler 文档](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)）。
- **一维 KDE 纯 NumPy 可实现**：数值维度用截断高斯（Scott 规则或「magic clipping」自适应带宽），离散维度用带权重的类别分布。这是 TPE 能在本项目中落地的关键。

### 2.4 多保真度：SHA / Hyperband / ASHA

**Successive Halving**：给定 n 个配置与总资源，按 `n → n/η`、`r → r·η` 迭代淘汰。

**Hyperband**（Li et al., [arXiv:1603.06560](https://arxiv.org/abs/1603.06560)）：

```
s_max = floor(log_eta(R))            # R: 单配置最大资源
B     = (s_max + 1) * R              # 单次 Hyperband 总预算
for s in reversed(range(s_max + 1)):
    n = ceil( (B / R) * eta**s / (s + 1) )
    r = R * eta**(-s)
    successive_halving(sample(n), resource=r, eta=eta)
```

- 论文卖点：内层 SHA 的 `n` 与 `B/n` 是一个权衡，Hyperband 通过外层遍历 `s` 自动探索这个权衡，并**重复执行整个 bracket 序列**直至预算耗尽。论文报告相对主流 BO **5×–30× 加速**。
- 关键工程参数：`η = 3`（业界默认）、资源轴用 **epoch 数或已见样本数**。

**ASHA**（Li et al., [arXiv:1810.05934](https://arxiv.org/abs/1810.05934)）：把 SHA 改成**异步 rung 提升**——rung 满 `η` 个就把 top `1/η` 提升到下一 rung，不必等最慢的 trial；成本随 worker 数线性下降（论文在 500 worker 规模验证）。Ray Tune 官方建议：**优先 ASHA 而非标准 Hyperband**，因为并行性更好、没有 straggler 问题（[Ray schedulers](https://docs.ray.io/en/latest/tune/api/schedulers.html)），默认 `grace_period=10, reduction_factor=3`。

**BOHB**（Falkner et al., [arXiv:1807.01774](https://arxiv.org/abs/1807.01774)）= Hyperband 的 bracket 调度 + TPE 式的 KDE 建议器（按 budget 分层建模）。Ray 的实现依赖 `HpBandSter` + `ConfigSpace` 两个外部包，**说明其成本 ≈ TPE + Hyperband 的组合**；自研时不必引依赖。

### 2.5 PBT（Population Based Training）

```
P = [spawn(cfg=random()) for _ in range(N)]
while not done:
    step_all(P)                                  # 各自训练 T 秒
    if t % T == 0:
        for w in bottom_quantile(P, 0.25):       # exploit
            donor = sample(top_quantile(P, 0.25))
            w.theta = donor.theta                # 复制权重
            w.h     = explore(donor.h)           # explore：×1.2 / ×0.8 / 重采样
```

- 论文洞察：PBT 发现的是超参的**调度（schedule）**，而不是一组固定超参（[arXiv:1711.09846](https://arxiv.org/abs/1711.09846)）。
- Ray 默认值：`quantile_fraction=0.25`、`resample_probability=0.25`、`perturbation_factors=(1.2, 0.8)`、`perturbation_interval=60s`（[PBT 文档](https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.PopulationBasedTraining.html)）。
- **硬前提：必须能保存/恢复模型与优化器状态**（Ray 文档明确「Checkpoint saving and loading is required for PBT」）。EnNeuro 的 `Serializer.save_checkpoint/load_checkpoint` 已支持（含 optimizer 状态），具备落地条件。
- 现实判断：对 5–30 epoch 的小数据集小模型，PBT 收益通常不如「Random + 早停」，**列为可选**。

### 2.6 进化搜索（作为 HPO 与 NAS 的桥梁）

```
pop = [random_cfg() for _ in range(N)]
for gen in range(G):
    fit = [train(c) for c in pop]
    parents  = tournament_select(pop, fit, k=3)
    children = [mutate(c) for c in parents]        # 改 1~2 个基因
    pop = elites(pop, fit, n_elite) + children
```

NNI 的 `Evolution` tuner 即此类：灵感来自 *Large-Scale Evolution of Image Classifiers*，擅长**离散/结构化空间**（层数、kernel size、通道数）（[NNI tuners](https://nni.readthedocs.io/en/stable/hpo/tuners.html)）。这正是 NAS 的入口。

### 表 1：HPO 算法对比

| 算法 | 采样效率 | 并行友好度 | 单 trial 成本 | 需实现的组件 | 在 EnNeuro 的定位 |
|---|---|---|---|---|---|
| Grid | 低（维度灾难） | 完美 | 满预算 | 无 | ≤3 维演示 |
| **Random** | 中（高维下常最优基线） | 完美 | 满预算 | 无 | ✅ **P0 必须先行** |
| GP-EI | 高（低维/平滑/低噪） | 差 | 满预算 | 核函数 + Cholesky + EI | 可选（P4） |
| **TPE** | 高（混合/条件空间） | 好 | 满预算 | 一维 KDE | ✅ **P2 主力** |
| SHA | 中 | 好（同步） | 1/η … 1/η^k | 资源调度器 | ✅ P1 |
| Hyperband | 高 | 中（bracket 同步） | `(s_max+1)·B` 摊薄 | SHA + bracket 生成 | ✅ P2 |
| **ASHA** | 高 | **最好** | 同上、异步 | rung + 提升队列 | ✅ P2（多 worker） |
| BOHB | 最高 | 中 | 同上 | TPE + Hyperband | ⭕ 由 TPE+HB 组合即可 |
| PBT | 高（但吃算力） | 需 N 个并行 worker | N×T | checkpoint/restore | ⭕ P4 可选 |
| Evolution | 中 | 好 | 满预算 | 选择/变异算子 | ✅ P3（转 NAS） |

---

## 三、NAS 方法族与真实成本

| 方法 | 机制 | 已核验成本 | 可行性 |
|---|---|---|---|
| RL-NAS（Zoph & Le, [arXiv:1611.01578](https://arxiv.org/abs/1611.01578)） | RNN controller + REINFORCE | 分布式时 800 张 GPU 并发训练 800 个网络；NASNet 量级 **≈2000 GPU-days** | ❌ |
| 进化 NAS / AmoebaNet（Real et al., [arXiv:1802.01548](https://arxiv.org/abs/1802.01548)） | tournament 选择 + mutate，用 **age property** 抑制早期个体长期统治 | **3150 GPU-days** | ✅ 算法本身只需 ~100 行 |
| DARTS（Liu et al., [arXiv:1806.09055](https://arxiv.org/abs/1806.09055)） | softmax 松弛 + 双层优化 | **4 GPU-days**（CIFAR-10） | △ 自研 autograd 上二阶近似风险高 |
| ENAS（[arXiv:1802.03268](https://arxiv.org/abs/1802.03268)） | 权重共享 supernet + RL | 比标准 NAS 便宜 ~1000× | △ 借「共享」思想 |
| OFA（[arXiv:1908.09791](https://arxiv.org/abs/1908.09791)） | 弹性网络（depth/width/kernel/res）+ 事后选子网 | ≈**1200 GPU-hours**（一次性） | △ 只借「弹性模型」 |
| **零成本代理 + Random/Evolution** | 用未训练/单步的反向信号打分 | proxy 阶段**秒级** | ✅✅ **首选** |

成本数据来源：DARTS 论文 HTML 版 Table 3（NASNet 2000 / AmoebaNet 3150 / PNAS ≈225 / DARTS 4 GPU-days）（[arxiv HTML](https://arxiv.org/html/1806.09055v2)）。

### 3.1 零成本 / 低成本代理（让 NAS 在单卡可行）

| Proxy | 计算方式 | 成本 | 证据 |
|---|---|---|---|
| **NASWOT** | 未训练网络，对一小批输入取 ReLU 后 0/1 激活码，统计不同样本激活码的 Hamming 距离核矩阵行列式（log-det），越大越好 | 单 GPU 数秒 | [arXiv:2006.04647](https://arxiv.org/abs/2006.04647) |
| **SynFlow** | 迭代式「突触流」：`R = Σ|θ ⊙ ∂R/∂θ|`，输入全 1，**data-agnostic**，避免 layer collapse | 一次前反向（迭代数次） | [arXiv:2006.05467](https://arxiv.org/abs/2006.05467) |
| **Zen-Score** | 随机初始化 + Gaussian 输入的「表达力」指数（近似线性区域计数） | 若干次前向 | [arXiv:2102.01063](https://arxiv.org/abs/2102.01063) |
| **grad_norm / SNIP / Fisher** | 单 minibatch 的梯度范数/显著性之和 | 一次反向 | [arXiv:2101.08134](https://arxiv.org/abs/2101.08134) |
| 参数量 / FLOPs | 直接统计 | 免费 | — |

**可靠性边界**：NAS-Bench-201 上最佳零成本代理与最终精度的 Spearman 仅 **0.82**（EcoNAS 为 0.61），31 种预测器的系统评测显示不同家族各有适用面、可组合使用（[arXiv:2104.01177](https://arxiv.org/abs/2104.01177)）。因此 proxy **只能用于粗筛**（淘汰底部 50%–70%），不能替代真实训练。

### 3.2 验证手段：离线查表

- NAS-Bench-101：423k 唯一架构 / 5M+ 训练记录（[arXiv:1902.09635](https://arxiv.org/abs/1902.09635)）
- NAS-Bench-201：4 节点 × 5 算子 = **15,625** 个候选，覆盖 CIFAR-10/100/ImageNet16-120（[arXiv:2001.00326](https://arxiv.org/abs/2001.00326)）

**对本项目的用法**：先用手工构造的「假目标函数」（如 2D 二次函数、或固定 seed 的模拟查表）验证 `Sampler` 是否真的优于随机搜索，再接入真实训练。这是零成本验证研究结论的标准做法，也是最重要的**单元测试设计依据**。

---

## 四、超参重要性与搜索空间设计

### 4.1 重要性理论

- **fANOVA**（Hutter, Hoos, Leyton-Brown, [ICML 2014](https://proceedings.mlr.press/v32/hutter14.html)）：用随机森林的边缘化预测 + functional ANOVA 量化单参数与**参数交互**的重要性；结论是「即使维度很高，性能方差也主要由少数超参解释」。
- Optuna 的现行默认已不是 fANOVA，而是 **PED-ANOVA**，另提供 `FanovaImportanceEvaluator` 与 `MeanDecreaseImpurityImportanceEvaluator`（[importance 文档](https://optuna.readthedocs.io/en/stable/reference/importance.html)）。文档中若写「fANOVA」，需注明是显式选择。
- **本项目实现建议**：零依赖版本用「单参数分箱方差分解」`R² = SS_between / SS_total`，两两组合可近似交互项；若有 sklearn 则升级为随机森林 MDI。

### 4.2 分布选择（对齐 Ray Tune 事实标准）

Ray Tune 的分布族：`uniform / quniform / loguniform / qloguniform / randn / randint / lograndint / choice / sample_from / grid_search`（[search space API](https://docs.ray.io/en/latest/tune/api/search_space.html)）。

必须遵守的三条：

1. **学习率必须 log-uniform**（跨数量级）；Adam 的上限要显著低于 SGD。
2. **weight decay / l2 用 log-uniform 且允许 0**。
3. **条件空间**（define-by-run）：只有 `optimizer == "Adam"` 时才建议 `beta1/beta2`；只有 `scheduler == "step"` 时才建议 `step_size/gamma`。这正是 Optuna 论文的第一设计准则（[arXiv:1907.10902](https://arxiv.org/abs/1907.10902)）。

### 表 2：CNN 小数据集推荐搜索空间

> 分布类型有文档依据；**具体数值区间为工程建议**，需用 pilot study 校准。

| 超参 | 分布 | 建议范围 | 备注 |
|---|---|---|---|
| `lr`（SGD / MomentumSGD） | log-uniform | `[1e-3, 1.0]` | Ray 的 PBT-MNIST 示例用 `uniform(1e-4, 1)` |
| `lr`（Adam） | log-uniform | `[1e-5, 1e-2]` | Adam 对 lr 更敏感 |
| `momentum` | choice | `{0.8, 0.9, 0.99}` | 与 Ray 示例一致 |
| `batch_size` | choice(2^k) | `{16, 32, 64, 128}` | CPU 内存受限时 ≤64 |
| `l2_lambda`（权重衰减） | log-uniform + 0 | `0` 或 `[1e-6, 1e-2]` | EnNeuro 中对应 `l2_lambda` |
| `dropout` | uniform | `[0.0, 0.5]` | >0.5 在小网络常欠拟合 |
| `optimizer` | choice | `{sgd, momentum_sgd, adam}` | 框架已支持 |
| `lr_scheduler` | choice | `{none, step, cosine}` | **需先补齐 Scheduler** |
| `epochs` | SHA 资源轴 | `[5, 30]`，SHA 起始 1–3 | 更适合当预算轴而非搜索维 |
| `augmentation` | choice（预设集合） | `{none, hflip, hflip+rotate, hflip+rotate+noise}` | 用离散预设降维 |
| `activation` | choice | `{relu, sigmoid}` | 框架已支持 |
| NAS 基因 | choice | `kernel ∈ {3,5}`、`width_mult ∈ {0.5,1.0}`、`n_blocks ∈ {2,3,4}` | 空间 ≤ 数百，适合进化/随机 |

### 4.3 跨数据集迁移

Auto-sklearn 用 meta-learning 选择初始配置（[arXiv:2007.04074](https://arxiv.org/abs/2007.04074)）；但 Bergstra 的结论（重要超参随数据集变化）意味着：**迁移「区间」而不是「最优点」**。MNIST → FashionMNIST 可复用 lr/wd 区间；→ CIFAR-10 需重调增强与 wd。

---

## 五、主流框架的 API 结构（可借鉴点）

| 库 | 核心抽象 | 空间定义 | 剪枝/调度 | 持久化 |
|---|---|---|---|---|
| **Optuna** | `Study` → `Trial`（define-by-run） | `trial.suggest_float(name, lo, hi, log=True)` 在 `objective(trial)` 内动态构造 | `MedianPruner` / `SuccessiveHalvingPruner` / `HyperbandPruner` / `PercentilePruner` / `PatientPruner`；`trial.report(v, step)` + `trial.should_prune()` | `sqlite:///x.db`，`load_if_exists=True` |
| **Ray Tune** | `Tuner(trainable, param_space, tune_config)` | `tune.uniform / loguniform / choice / grid_search` 字典 | `scheduler=`：`ASHAScheduler` / `HyperBandScheduler` / `PopulationBasedTraining` | `RunConfig(storage_path=...)` |
| **NNI** | experiment + `config.search_space` | `{'x': {'_type': 'uniform', '_value': [0,1]}}` | `config.tuner.name` + assessor | `nnictl` |
| **AutoKeras** | `ak.ImageClassifier()`，`fit/predict` | 隐式 | 内部 | 模型目录 |
| **auto-sklearn** | `AutoSklearnClassifier`，sklearn drop-in | 隐式流水线空间 | BO + meta-learning + ensemble | `tmp_folder` |

可借鉴的四条工程结论：

1. **Optuna 的 pruner 语义**：*prune if the trial's best intermediate result is worse than median of intermediate results of previous trials at the same step*，`MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1, n_min_trials=1)`（[MedianPruner](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html)）；`HyperbandPruner(min_resource=1, max_resource='auto', reduction_factor=3, bootstrap_count=0)`，且 Optuna 用 **TPE 而非 Random** 作为 Hyperband 的采样器（[HyperbandPruner](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.HyperbandPruner.html)）。
2. **持久化的坑**：Optuna 的 RDB storage **不保存 sampler / pruner 的实例状态**，resume 时必须用相同 `study_name` + `storage` + `load_if_exists=True` 并显式重建 sampler/pruner（必要时固定 `seed`）（[RDB 教程](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html)）。→ 本项目应把这部分**显式写入 study 元数据**，一并序列化。
3. **NNI 对 TPE 的自我评价**：轻量无依赖、支持所有空间类型，但「无法发现不同超参之间的关系」（[NNI tuners](https://nni.readthedocs.io/en/stable/hpo/tuners.html)）——这正是 Optuna `multivariate=True` 要解决的问题，说明**单变量 TPE 是合理的最小实现**。
4. **AutoKeras 的 API 极简主义**可作交互层参照（三行 `fit/predict`），但它依赖 TensorFlow ≥2.8，与纯 NumPy 的 EnNeuro 无集成可能（[autokeras.com](https://autokeras.com/)）。

---

## 六、评估、报告与可视化规范

Optuna 的 `optuna.visualization` 清单可直接作为本项目报告模块的功能规范（[文档](https://optuna.readthedocs.io/en/stable/reference/visualization/index.html)）：

| 图 | 用途 | 本项目实现要点 |
|---|---|---|
| `optimization_history` | 目标值随 trial 序号 + 最优阶梯线 | 直接由 `trials` 表绘制 |
| `parallel_coordinate` | **超参–目标关系主视图**，高亮 top-k | 每维独立归一化（log 维先取 log），ECharts `parallel` 原生支持 |
| `param_importances` | 重要性条形图 | 方差分解（零依赖）或 MDI |
| `contour` / `slice` | 二维交互 / 单参数边际 | 散点 + 低值着色 |
| `intermediate_values` | 学习曲线（剪枝诊断必备） | 来自 `trial_intermediate` 表 |
| `edf` | 「多少 trial 达到某精度」 | 累积分布 |
| `pareto_front` | 多目标 | 仅多目标 study 生成 |
| `timeline` | 并发/耗时诊断 | 可选 |

**固定四图模板**：优化历史 + 平行坐标（top-10 高亮）+ 参数重要性 + 中间值曲线，再附一张「单 trial 成本 vs 精度」散点（用于论证搜索性价比）。

---

## 七、风险与陷阱

1. **过拟合验证集（最容易被质疑的一点）**
   - Cawley & Talbot（[JMLR v11, 2010](https://www.jmlr.org/papers/v11/cawley10a.html)）：模型选择准则的方差会导致「在选择阶段过拟合」，影响量级常与算法间差异相当。
   - scikit-learn 的表述可直接引用：「Choosing the parameters that maximize non-nested CV biases the model to the dataset, yielding an overly-optimistic score.」（[nested CV 示例](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)）
   - → 报告中的「AutoML 后的 test accuracy」必须来自**未参与搜索**的折/切分；建议 5-fold 外层 + 每折内部 30–50 trials。
2. **预算必须双闸门**：`max_trials` + `timeout`；报告中给出总 CPU/GPU 小时。
3. **可复现性三层种子**：`study.seed`（采样器）、`trial 数据顺序种子`、后端（CuPy/CUDA）确定性。EnNeuro 目前**完全无种子管理**（全仓库无 `seed` 命中），必须先补 `set_seed()`。
4. **剪枝假阴性**：lr 过大时前 2 个 epoch 可能暂时更差而后反超，Median/SHA 会误杀 → `n_warmup_steps ≥ 1~2`。
5. **proxy 只作粗筛**：Spearman ≈0.82 意味着约 1/5 的排序信息是错的。
6. **不要过度设计**：DARTS 论文自己的数据显示，在其搜索空间内 **random search 只差 0.5 个点**（3.29 vs 2.76）。先把 Random + SHA 做到极致，再上 TPE/BOHB。
7. **重复实验**：DARTS 官方 README 明确「不同 seed 会收敛到不同局部最优」「只报告单次结果会产生误导」（10 次重训 2.76 ± 0.09%）。小数据集上必须报告均值 ± 标准差。

---

## 八、对 EnNeuro 的选型结论

| 层级 | 选定方案 | 理由 |
|---|---|---|
| 采样器 P0 | **Random**（+ Grid 用于演示） | 20 行代码；是所有算法的对照基线 |
| 采样器 P2 | **TPE**（单变量 KDE，`gamma=0.25`、`n_startup_trials=10`、`n_ei_candidates=24`） | 支持混合/条件空间；纯 NumPy 可实现；小预算（20–100 trials）最稳 |
| 调度器 P1 | **SuccessiveHalving + Median 剪枝** | 只需 `request_stop()`，改造量最小 |
| 调度器 P2 | **ASHA（同步实现）+ Hyperband bracket 生成** | epoch 是天然资源轴；EnNeuro 用线程/进程 worker，ASHA 语义最贴合 |
| NAS P3 | **Regularized Evolution + 零成本代理（params / NASWOT / grad_norm）** | 参考成本最低；离散 JSON 配置天然是「基因」 |
| 多目标 P4 | 主目标 + 约束（params/latency 上限）；真 Pareto 仅部署选型阶段 | 剪枝与 Pareto 支配不兼容（Ray 文档亦警告复杂 scheduler 在多目标下不可用） |
| 不做 | RL-NAS、DARTS、OFA、AutoAugment、分布式 | 成本/工程量与项目体量不匹配 |

---

## 九、参考文献

**HPO 原始论文**

1. Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 13, 2012 — https://www.jmlr.org/papers/v13/bergstra12a.html
2. Bergstra et al., *Algorithms for Hyper-Parameter Optimization* (TPE), NeurIPS 2011 — https://papers.nips.cc/paper_files/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html
3. Snoek et al., *Practical Bayesian Optimization of Machine Learning Algorithms*, NeurIPS 2012 — https://arxiv.org/abs/1206.2944
4. Li et al., *Hyperband*, JMLR 18, 2018 — https://arxiv.org/abs/1603.06560
5. Falkner et al., *BOHB*, ICML 2018 — https://arxiv.org/abs/1807.01774
6. Li et al., *A System for Massively Parallel Hyperparameter Tuning* (ASHA), MLSys 2020 — https://arxiv.org/abs/1810.05934
7. Jaderberg et al., *Population Based Training of Neural Networks*, 2017 — https://arxiv.org/abs/1711.09846
8. Hutter, Hoos, Leyton-Brown, *An Efficient Approach for Assessing Hyperparameter Importance* (fANOVA), ICML 2014 — https://proceedings.mlr.press/v32/hutter14.html
9. Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019 — https://arxiv.org/abs/1907.10902

**NAS 原始论文**

10. Zoph & Le, *Neural Architecture Search with Reinforcement Learning*, ICLR 2017 — https://arxiv.org/abs/1611.01578
11. Real et al., *Regularized Evolution for Image Classifier Architecture Search*, AAAI 2019 — https://arxiv.org/abs/1802.01548
12. Liu et al., *DARTS: Differentiable Architecture Search*, ICLR 2019 — https://arxiv.org/abs/1806.09055（成本表：https://arxiv.org/html/1806.09055v2）
13. Pham et al., *Efficient Neural Architecture Search via Parameter Sharing* (ENAS), 2018 — https://arxiv.org/abs/1802.03268
14. Cai et al., *Once-for-All*, ICLR 2020 — https://arxiv.org/abs/1908.09791（训练 1200 GPU-hours：https://arxiv.org/html/1908.09791v5）
15. Mellor et al., *Neural Architecture Search without Training* (NASWOT), ICML 2021 — https://arxiv.org/abs/2006.04647
16. Tanaka et al., *Pruning neural networks without any data by iteratively conserving synaptic flow* (SynFlow), NeurIPS 2020 — https://arxiv.org/abs/2006.05467
17. Lin et al., *Zen-NAS: A Zero-Shot NAS*, ICCV 2021 — https://arxiv.org/abs/2102.01063
18. Abdelfattah et al., *Zero-Cost Proxies for Lightweight NAS*, ICLR 2021 — https://arxiv.org/abs/2101.08134
19. White et al., *How Powerful are Performance Predictors in NAS?*, NeurIPS 2021 — https://arxiv.org/abs/2104.01177
20. Ying et al., *NAS-Bench-101*, ICML 2019 — https://arxiv.org/abs/1902.09635
21. Dong & Yang, *NAS-Bench-201*, ICLR 2020 — https://arxiv.org/abs/2001.00326

**框架文档（API / 默认值）**

22. Optuna 剪枝与高效优化概览 — https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html
23. Optuna Pruners — https://optuna.readthedocs.io/en/stable/reference/pruners.html
24. Optuna MedianPruner — https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.MedianPruner.html
25. Optuna HyperbandPruner — https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.HyperbandPruner.html
26. Optuna TPESampler（`n_startup_trials` / `n_ei_candidates` / `constant_liar`） — https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
27. Optuna 参数重要性（PED-ANOVA / fANOVA / MDI） — https://optuna.readthedocs.io/en/stable/reference/importance.html
28. Optuna Visualization — https://optuna.readthedocs.io/en/stable/reference/visualization/index.html
29. Optuna RDB 持久化与 resume — https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html
30. Ray Tune Schedulers（ASHA 默认值 / 建议优先 ASHA） — https://docs.ray.io/en/latest/tune/api/schedulers.html
31. Ray PopulationBasedTraining（签名默认值） — https://docs.ray.io/en/latest/tune/api/doc/ray.tune.schedulers.PopulationBasedTraining.html
32. Ray PBT 指南（MNIST 搜索空间示例） — https://docs.ray.io/en/latest/tune/examples/pbt_guide.html
33. Ray Tune 搜索空间分布 — https://docs.ray.io/en/latest/tune/api/search_space.html
34. Ray TuneBOHB（依赖 HpBandSter / ConfigSpace） — https://docs.ray.io/en/latest/tune/api/doc/ray.tune.search.bohb.TuneBOHB.html
35. Ray + Optuna 集成（多目标与 scheduler 限制） — https://docs.ray.io/en/latest/tune/examples/optuna_example.html
36. NNI Tuners（TPE / Evolution 说明） — https://nni.readthedocs.io/en/stable/hpo/tuners.html
37. AutoKeras — https://autokeras.com/
38. auto-sklearn — https://automl.github.io/auto-sklearn/master/ ；Auto-sklearn 2.0 — https://arxiv.org/abs/2007.04074

**评估方法学**

39. scikit-learn nested cross-validation — https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html
40. Cawley & Talbot, *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR 11, 2010 — https://www.jmlr.org/papers/v11/cawley10a.html

**时效性补充（可选，作为「未来工作」）**

41. Yang et al., *Large Language Models as Optimizers* (OPRO), ICLR 2024 — https://arxiv.org/abs/2309.03409

---

## 十、调研的已知不确定项

| 项 | 说明 |
|---|---|
| Zoph & Le「22 400 GPU-days」 | 本次仅核验到「800 网络并发于 800 张 GPU」；引用成本时改用 DARTS 表中的 NASNet 2000 / AmoebaNet 3150 GPU-days |
| BOHB 具体常数 | `top_n_percent` / `min_points_in_model` / `bandwidth_factor` 未逐一核验；本项目只借鉴「KDE + bracket」骨架 |
| 各库 `multivariate` 默认值 | 随版本变动（Optuna 4.x 有多处改动），文档只引用官方明确写出的参数名与默认值 |
| EnNeuro 单 epoch 实测耗时 | 仓库内无权威基准，需在 M0 阶段跑 micro-benchmark 得到 per-epoch 成本后，再用 `(s_max+1)·B` 反推预算 |
