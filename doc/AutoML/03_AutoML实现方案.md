# EnNeuro AutoML 实现方案

> 编写日期：2026-11-04
> 文档版本：v1.0
> 依赖文档：[01_AutoML技术调研.md](./01_AutoML技术调研.md)（算法选型依据）、[02_EnNeuro现状与差距分析.md](./02_EnNeuro现状与差距分析.md)（接口契约与缺口编号）

---

## 一、设计目标与约束

### 1.1 目标

1. **一条命令完成调参**：给定数据集与预算，自动搜索「超参数 + 轻量结构」，产出可复现的搜索报告与最佳模型。
2. **零新增硬依赖**：采样器 / 剪枝器 / 存储全部用 `numpy` + 标准库 `sqlite3` 实现（`matplotlib`/`ECharts` 仅用于出图，且为可选路径）。
3. **非侵入式集成**：不修改 `Tensor` / `Function` 自动微分核心；对 `Trainer` 仅做**向后兼容的扩展**（新增能力，不改变既有调用）。
4. **可复现**：`study.seed` 决定采样序列；每个 trial 的数据顺序与初始化都有独立种子；结果与配置可导出。
5. **可解释**：不只给「最优配置」，还给出参数重要性、搜索历史、平行坐标、每个 trial 的成本。
6. **可组合**：搜索空间可包含 AO 模块的开关（算子融合 / 混合精度 / 量化），形成「精度-性能」联合搜索。

### 1.2 硬约束（来自现状分析）

| 编号 | 约束 | 设计应对 |
|---|---|---|
| C1 | `Config.train` 是**全局**状态，非实例级 | 训练默认串行；线程并发仅在无 Dropout/BN 场景启用 |
| C2 | `Trainer.fit` 无返回值，且 `on_epoch_end` 的 train 指标实为 val 指标 | 目标函数自带 `MetricsRecorder`，不依赖回调里的 train 字段 |
| C3 | 早停在 `mode='loss'` 时不更新 `best_val_acc`，且触发即崩（G1） | M0 先修 G1；目标函数自行维护 `best_value` |
| C4 | 模型构建入口 `build_model_from_config` 会把模型**注册进全局 `_model_store`** | AutoML 走新入口 `build_model_only(config)`（不注册），避免长跑 study 内存泄漏 |
| C5 | 参数惰性初始化（首次 forward 才有形状） | 参数量/FLOPs/proxy 统计一律在 dummy forward 之后 |
| C6 | Windows + `mp.Process`（DataLoader 且试验并发）易死锁 | AutoML 默认 `num_workers=0`；进程并发时显式说明 |
| C7 | 无 Dropout / 无 LR Scheduler | M0 补齐（否则搜索空间缺两个关键维度，且 lr 搜索结论会偏移） |

---

## 二、总体架构

> 运行时的完整调用顺序（含 SSE 事件流、剪枝中断、断点恢复）已按阶段拆成 5 张时序子图，
> 入口：[06_流程图汇总.md](./06_流程图汇总.md)（内嵌 SVG，可直接预览）
>
> | 子图 | 内容 |
> |---|---|
> | [06_Flow_Overview.puml](./06_Flow_Overview.puml) | 五阶段总览导航 |
> | [06a_Flow_Submit_Init.puml](./06a_Flow_Submit_Init.puml) | 阶段一、二：提交请求 + Study 初始化/恢复 |
> | [06b_Flow_Search_Loop.puml](./06b_Flow_Search_Loop.puml) | 阶段三（编排层）：采样、资源准备、多保真度、落库 |
> | [06c_Flow_Trial_Epochs.puml](./06c_Flow_Trial_Epochs.puml) | 阶段三（epoch 层）：单 trial 的 epoch 循环与剪枝 |
> | [06d_Flow_Report_Reuse.puml](./06d_Flow_Report_Reuse.puml) | 阶段四、五：收尾报告与复用最佳模型 |
>
> 重新渲染（需 Java + plantuml.jar）：
> ```bash
> # 矢量图（随仓库提交）
> java -jar plantuml.jar -charset UTF-8 -tsvg doc/AutoML/06*.puml
> # 位图（2 倍分辨率，用于 Word/PPT；-scale 对 PNG 无效，需用 -Sdpi）
> java -DPLANTUML_LIMIT_SIZE=16384 -jar plantuml.jar -charset UTF-8 -Sdpi=192 -tpng doc/AutoML/06*.puml
> ```
> 注：仓库 `.gitignore` 忽略 `*.png`，故默认仅提交 `.puml`（源）与 `.svg`（矢量图）。

```
┌──────────────────────────────────────────────────────────────────────┐
│ 交互层  frontend_static（新「自动调参」页签）                          │
│         web_server/routers/automl.py  ──SSE──►  web 前端              │
├──────────────────────────────────────────────────────────────────────┤
│ 服务层  web_server/services/automl_service.py                        │
│         StudyRunner（线程 + queue，复用 task_manager 范式）            │
├──────────────────────────────────────────────────────────────────────┤
│ 搜索层  code/eneuro/automl/                                          │
│   space  ──►  sampler ──►  study ──►  pruner/调度  ──►  storage       │
│                          │                                          │
│                          └─► nas（基因/变异/代理/进化）                │
├──────────────────────────────────────────────────────────────────────┤
│ 执行层  automl/objective.py + automl/runner.py                        │
│   TrialExecution(model, optimizer, loaders) ──► Trainer.fit(逐epoch) │
├──────────────────────────────────────────────────────────────────────┤
│ 框架层  eneuro.nn / data / train / utils / ao                         │
└──────────────────────────────────────────────────────────────────────┘
```

**关键设计决策**：把「试验」建模为**长生命周期对象** `TrialExecution`，而不是「一次 `fit` 调用」。原因：

1. 多保真度搜索（SHA/Hyperband/ASHA）需要「同一配置先跑 1 epoch，晋级后再跑 3 epoch」——权重必须保留；
2. PBT 需要把 donor 的权重导入 receiver；
3. 这样 `Sampler`/`Pruner` 与「怎么训练」彻底解耦，NAS 与 HPO 共用同一套骨架（参考 Optuna 的 `Study/Trial` 语义）。

---

## 三、目录结构与文件职责

```
code/eneuro/automl/
├── __init__.py            # 对外导出：Study, Trial, TrialPruned, 采样器/剪枝器, 搜索空间
├── errors.py              # TrialPruned / TrialFailed / SearchSpaceError / BudgetExhausted（~50 行）
├── space.py               # 搜索空间：Float/Int/Categorical/Conditional/Constant（~260 行）
├── trial.py               # Trial：参数记录、中间值上报、剪枝判定、状态机（~200 行）
├── study.py               # Study：optimize 主循环、best_trial、可插拔 sampler/pruner（~280 行）
├── storage.py             # 存储：MemoryStorage / JsonStorage / SQLiteStorage（~320 行）
├── objective.py           # 目标函数适配：MetricsRecorder + CNNTrialObjective（~300 行）
├── execution.py           # TrialExecution：模型/优化器/数据生命周期 + run_until（~220 行）
├── runner.py              # StudyRunner：串行/线程/进程执行 + 事件回调（~260 行）
├── seed.py                # set_seed / derive_trial_seed（~50 行）
├── samplers/
│   ├── __init__.py
│   ├── base.py            # BaseSampler（~40 行）
│   ├── random.py          # RandomSampler / GridSampler（~120 行）
│   ├── tpe.py             # TPESampler：一维 KDE + EI 候选（~340 行）
│   └── evolution.py       # EvolutionSampler：tournament + mutate（~220 行）
├── pruners/
│   ├── __init__.py
│   ├── base.py            # BasePruner（~40 行）
│   ├── median.py          # MedianPruner / PercentilePruner（~110 行）
│   ├── successive_halving.py  # SuccessiveHalvingPruner（~140 行）
│   └── hyperband.py       # HyperbandPruner + bracket 生成（~180 行）
├── nas/
│   ├── __init__.py
│   ├── gene.py            # 基因编码 <-> model config JSON（~200 行）
│   ├── mutate.py          # 变异算子表（~160 行）
│   ├── proxy.py           # params / NASWOT / grad_norm / synflow（~260 行）
│   └── builder.py         # 由基因构建 Module（委托 eneuro.nn.dynamic）（~120 行）
├── report.py              # 汇总表、重要性、导出 CSV/Markdown/JSON（~280 行）
├── importance.py          # 方差分解重要性（fANOVA-lite）（~180 行）
└── cli.py                 # 命令行入口：python -m eneuro.automl.cli（~200 行）

code/eneuro/nn/dynamic.py   # 新增：DynamicCNN，可参数化构建（供 NAS 与 Web 复用，~280 行）
code/eneuro/utils/seeding.py# 新增：统一种子（~60 行）
code/eneuro/utils/model_stats.py # 新增：参数量 / FLOPs / latency（~160 行）

code/web_server/services/automl_service.py  # 新增（~280 行）
code/web_server/routers/automl.py           # 新增（~200 行）
frontend_static/index.html                  # 新增「自动调参」页签（+~450 行）
```

**模块依赖方向**（禁止反向依赖）：

```
space ← trial ← study ← runner ← automl_service
    ← sampler      ← pruner
    ← nas
objective → execution → (eneuro.nn / train / data)
```

---

## 四、搜索空间（`space.py`）

### 4.1 数据模型

```python
@dataclass(frozen=True)
class FloatParam:
    name: str
    low: float
    high: float
    log: bool = False
    step: float | None = None

@dataclass(frozen=True)
class IntParam:
    name: str
    low: int
    high: int
    log: bool = False
    step: int = 1

@dataclass(frozen=True)
class CategoricalParam:
    name: str
    choices: tuple           # 元素必须可 JSON 序列化

@dataclass(frozen=True)
class ConstantParam:
    name: str
    value: Any

@dataclass(frozen=True)
class ConditionalParam:
    """仅当 parent 取到指定值时才存在的参数（define-by-run 的声明式表达）"""
    parent: str
    when_in: tuple
    param: FloatParam | IntParam | CategoricalParam

class SearchSpace(Mapping[str, ParamSpec]):
    """不可变、可 JSON 往返、可网格展开、可校验"""
    def sample(self, rng: np.random.Generator, fixed: dict | None = None) -> dict
    def grid(self, max_points: int = 512) -> list[dict]
    def to_json(self) -> dict
    @classmethod
    def from_json(cls, obj: dict) -> "SearchSpace"
    def validate(self, params: dict) -> None
```

### 4.2 采样语义（必须严格定义，否则不可复现）

| 类型 | 采样规则 |
|---|---|
| `FloatParam(log=False)` | `low + (high-low) * rng.random()`；若 `step` 非空则四舍五入到 `step` 的整数倍，并裁剪到 `[low, high]` |
| `FloatParam(log=True)` | `exp(ln(low) + (ln(high)-ln(low)) * rng.random())`，要求 `low > 0` |
| `IntParam(log=False)` | `rng.integers(low, high+1)`，再按 `step` 取整（向下到步长网格） |
| `IntParam(log=True)` | 在对数空间均匀 → `round(exp(...))` → 裁剪 → 吸附到 `step` |
| `CategoricalParam` | `rng.choice(len(choices), p=uniform)` |
| `ConditionalParam` | 父参数先采样；命中 `when_in` 才采样自身，否则不写入 params（下游用 `.get(name, default)`） |

### 4.3 内置搜索空间预设

```python
from eneuro.automl.space import SearchSpace, FloatParam, IntParam, CategoricalParam

CNN_HPO = SearchSpace({
    "lr":            FloatParam("lr", 1e-4, 1e-1, log=True),
    "l2_lambda":     FloatParam("l2_lambda", 1e-6, 1e-2, log=True),
    "optimizer":     CategoricalParam("optimizer", ("sgd", "momentum_sgd", "adam")),
    "momentum":      ConditionalParam("optimizer", ("momentum_sgd",),
                                      FloatParam("momentum", 0.8, 0.99)),
    "beta1":         ConditionalParam("optimizer", ("adam",),
                                      FloatParam("beta1", 0.8, 0.95)),
    "batch_size":    CategoricalParam("batch_size", (16, 32, 64, 128)),
    "dropout":       FloatParam("dropout", 0.0, 0.5),
    "preset":        CategoricalParam("preset", ("LeNet", "SimpleCNN", "ResNet18_Gray")),
})

CNN_HPO_NAS = SearchSpace({**CNN_HPO, **_NAS_GENES})   # NAS 基因见 §八
```

> **重要**：`lr` 的分布必须与优化器族匹配。若把 `lr ∈ [1e-4, 1e-1]` 无条件用于 SGD，SGD 的可行动区（1e-3~1e0）会被过度压缩。因此 `objective.py` 提供 `lr_by_optimizer` 钩子：按采样到的 optimizer 重新解释 `lr_scale` 分位数（见 §七 的 `resolve_lr`）。

---

## 五、Trial / Study / 状态机

### 5.1 状态机

```
        ┌──────────► PRUNED
PENDING ─┤
        ├──────────► COMPLETE
        └──RUNNING─┼──► FAIL（异常）
                   └──► STOPPED（外部中断 / 预算耗尽）
```

### 5.2 Trial

```python
class Trial:
    number: int                 # study 内自增序号（从 0 开始）
    state: TrialState
    params: dict                # 采样结果（含条件参数）
    values: list[float]         # 多目标时的目标向量
    intermediate: dict[int, float]   # step -> value
    start_time: float
    duration: float
    artifacts: dict[str, str]   # 例如 {"weights": "..."} 

    # define-by-run API（供 Python 用户直接写目标函数）
    def suggest_float(self, name, low, high, log=False, step=None) -> float
    def suggest_int(self, name, low, high, log=False, step=1) -> int
    def suggest_categorical(self, name, choices) -> Any

    # 剪枝协议
    def report(self, value: float, step: int) -> None
    def should_prune(self) -> bool

    # 复现性
    def seed(self) -> int        # derive_trial_seed(study.seed, number)
```

**define-by-run 与声明式空间如何共存**：`Study.optimize(objective)` 支持两种目标函数签名。

| 签名 | 空间来源 | 适用 |
|---|---|---|
| `objective(trial) -> float` | 目标函数内部调用 `suggest_*` 动态构造 | Python 高级用户，条件空间最灵活 |
| `objective(params: dict) -> float` | `Study(space=...)` 声明式 | Web UI（搜索空间是 JSON）、可序列化、可网格展开 |

实现上：声明式时 `Study` 先 `space.sample(rng)` 得到 `params`，再构造 `trial.params` 并**冻结**（`trial.suggest_*` 变成从 `params` 读取并校验，缺失即报错）——两种模式共享同一份「参数记录」，因此存储、重要性分析、平行坐标全部通用。

### 5.3 Study 主循环

```python
class Study:
    def __init__(self, name, space=None, sampler=None, pruner=None,
                 storage=None, direction="maximize",
                 n_trials=50, timeout=None, seed=0, max_concurrent=1): ...

    def optimize(self, objective) -> "Study":
        rng = np.random.default_rng(self.seed)
        while not self._budget_exhausted():
            params, number = self._next_params(rng)          # sampler.sample(...)
            trial = Trial(number=number, params=params, ...)
            try:
                value = self._run_trial(trial, objective)    # 见 runner.py
            except TrialPruned:
                trial.state = TrialState.PRUNED
            except Exception as e:
                trial.state, trial.error = TrialState.FAIL, repr(e)
            else:
                trial.state, trial.values = TrialState.COMPLETE, [value]
            finally:
                self.storage.save_trial(trial)
                self._notify("trial_end", trial.summary())
        return self

    def best_trial(self) -> Trial | None
    def trials(self, states=None) -> list[Trial]
    def history(self) -> list[tuple[int, float]]      # 优化曲线
    def export(self, fmt="csv" | "json" | "markdown") -> str
```

**预算闸门**：`n_trials` 与 `timeout`（墙钟秒）双闸门，任一触发即停止并置 `STOPPED`。多保真度时 `n_trials` 指「配置数」而非「评估次数」。

---

## 六、采样器（`samplers/`）

### 6.1 接口

```python
class BaseSampler:
    def sample(self, study: "Study", trial: Trial, space: SearchSpace) -> dict:
        """返回完整参数字典（已处理条件参数）"""
    def after_trial(self, study, trial) -> None:
        """可选钩子：进化采样器在这里更新种群"""

    @property
    def needs_history(self) -> bool:
        """True 表示需要已完成 trial 的 (params, value) 历史"""
```

### 6.2 Random / Grid

- `RandomSampler(seed)`：`rng = np.random.default_rng(study.seed ^ (trial.number * 0x9E3779B1))` —— **种子由 (study.seed, trial.number) 派生**，保证「同样的 study 序号 → 同样的配置」，即使中途 resume。
- `GridSampler`：`space.grid()` 生成笛卡尔积（超过 `max_points` 时抛错并提示改用 Random），按序号取第 k 个点（`shuffle=True` 时先按 study.seed 打乱）。

### 6.3 TPE（`tpe.py`）

#### 数学形式

设已完成试验集合 `D = {(x_i, y_i)}`，统一转换为**最小化**（`direction == "maximize"` 时令 `y ← -y`）。

1. 排序取值，取 `gamma = max(0.05, min(0.25, 25 / n))`（Optuna 用 `min(ceil(0.1n), 25)`，此处用比例版更平滑）；
2. 阈值 `y* = quantile(y, gamma)`；`D_good = {y_i ≤ y*}`，`D_bad = D \ D_good`；
3. **数值参数**在（若 `log` 则 log）空间上做一维 KDE：
   - 带宽 `σ = max(σ_std, (hi - lo) / (n + 1))`，其中 `σ_std = std(obs)`（Scott 规则的简化 + 「magic clipping」防止过窄）；
   - 加 `p_prior = 0.1` 的均匀先验混合，避免「无观测区间永不采样」的死区；
   - `l(x) = 0.9 · KDE_good(x) + 0.1 / (hi - lo)`，`g(x)` 同理。
4. **类别参数**：`p_good(c) = (count_good(c) + α) / (n_good + α·|C|)`（`α = 1` 拉普拉斯平滑），`g` 同理。
5. **采集**：采样 `n_ei_candidates = 24` 个候选 `x`，取 `argmax [ln l(x) - ln g(x)]`（等价于最大化 EI 的贪心近似）。

#### 伪代码

```
def sample(study, trial, space):
    if n_completed < n_startup_trials:            # 默认 10
        return space.sample(self.rng)             # 冷启动：纯随机
    params = {}
    for name, spec in space.iter_resolved(self._peek_conditions()):
        if numeric(spec):
            obs_good, obs_bad = split(history[name], threshold)
            cands = uniform_candidates(spec, n=n_ei_candidates)
            scores = [log(kde_mix(cands_i, obs_good, spec)) - log(kde_mix(cands_i, obs_bad, spec))]
            params[name] = cands[argmax(scores)]
        else:
            params[name] = argmax_categorical(p_good, p_bad)
    return params
```

#### 关键细节（避免实现坑）

| 细节 | 处理 |
|---|---|
| `log` 参数 | 在 `ln` 空间做 KDE 与候选生成，最后 `exp` 还原 |
| `step` 参数 | 候选生成后吸附到步长网格再打分 |
| 条件参数 | 先在「父参数候选」上枚举，父参数已定后再采样子参数（两阶段） |
| 历史为空 / 全相同值 | `std = 0` 时退化为「在范围内均匀采样」 |
| 并行未完成 trial | 提供 `constant_liar=True`：把未完成 trial 的虚拟值设为当前中位数，避免所有 worker 采到同一点 |
| 复现性 | sampler 内部 `rng` 由 `study.seed + trial.number` 派生，不在 trial 之间共享状态 |

### 6.4 EvolutionSampler（NAS 用）

```
population = deque(maxlen=history_len)              # 默认 25
def sample(study, trial, space):
    if len(population) < init_size:                 # 默认 10
        return space.sample(rng)
    # age property：只在「最近的」history_len 个个体中做 tournament
    k = 3
    parents = rng.choice(list(population), size=k, replace=False)
    parent  = min(parents, key=lambda ind: ind.value)     # 最小化语义
    return mutate(parent.params, space, rng, n_mutations=rng.integers(1, 3))

def after_trial(study, trial):
    if trial.state is TrialState.COMPLETE:
        population.append(Individual(params=trial.params, value=trial.values[0]))
```

---

## 七、剪枝器与多保真度调度（`pruners/`）

### 7.1 接口

```python
class BasePruner:
    def should_prune(self, study, trial, step: int, value: float) -> bool
```

### 7.2 MedianPruner

```
should_prune(trial, step, value):
    if step < n_warmup_steps: return False           # 默认 1（避开「lr 大导致前期更差」的假阴性）
    done = study.trials(state=COMPLETE)
    if len(done) < n_startup_trials: return False    # 默认 5
    same_step = [t.intermediate[step] for t in done if step in t.intermediate]
    if len(same_step) < n_min_trials: return False   # 默认 1
    median = np.median(minimize(same_step))
    return minimize(value) > median
```

参数默认值对齐 Optuna：`n_startup_trials=5, n_warmup_steps=0（本项目取 1）, interval_steps=1, n_min_trials=1`。

### 7.3 Hyperband / SuccessiveHalving

资源轴 = **epoch 数**。`R = max_epochs`，`η = 3`。

```
s_max = floor(log_eta(R))
B     = (s_max + 1) * R
for s in reversed(range(s_max + 1)):
    n = ceil( (B / R) * eta**s / (s + 1) )
    r = R * eta**(-s)
    successive_halving(n_configs=n, resource=r, eta=eta)
```

以 `R = 27, η = 3` 为例（`s_max = 3`, `B = 108`）：

| bracket `s` | 配置数 `n` | 每配置资源 `r` | 该 bracket 总 epoch | 晋级轮次 |
|---|---|---|---|---|
| 3 | 27 | 1 | 27 | 27 → 9 → 3 → 1 |
| 2 | 12 | 3 | 36 | 12 → 4 → 2 → 1 |
| 1 | 6 | 9 | 54 | 6 → 2 |
| 0 | 4 | 27 | 108 | 4 → 1 |

合计 49 个配置、225 个 epoch 的预算。这比「49 个配置各跑 27 epoch（1323 epoch）」便宜 **5.9 倍**——这就是多保真度搜索在本项目的价值来源。

`SuccessiveHalvingPruner` 的实现要点：每个 trial 记录 `(当前资源, 当前最优值)`，当「同 bracket 同 rung 已完成数 ≥ η」时，按 1/η 比例晋级，未晋级者在下一次 `should_prune` 时返回 True。

### 7.4 ASHA（异步版）

在 `runner.py` 中以「任务队列 + rung 桶」实现者：

```
rungs[k] = []                       # 已完成 rung k 的 (execution, value)
worker 循环:
    exec = 从 ready 队列取（新配置 或 待晋级配置）
    value = exec.run_until(resource(rung_of(exec)))
    rungs[rung_of(exec)].append((exec, value))
    if len(rungs[k]) >= eta:
        promote(top 1/eta)  → ready 队列（rung k+1）
        kill(其余)
```

当 `max_concurrent == 1` 时退化为同步 SHA，语义一致。

---

## 八、目标函数适配层（`objective.py` + `execution.py`）

### 8.1 为什么需要独立的执行对象

`Trainer.fit` 的语义是「跑完 [start_epoch, epochs) 的完整循环」。借助 `start_epoch` 参数，可以让**同一个 model / optimizer 实例**分段训练：

```python
trainer.fit(train_loader, val_loader,
            epochs=target_epoch,      # 目标（不含）
            start_epoch=self.done,    # 从上次结束处继续
            batch_size=batch_size,
            device=device,
            verbose=False)
```

因此 `TrialExecution` 只需持有 `(model, optimizer, loaders, done)`，即可实现「1 epoch → 3 epoch → 9 epoch」的渐进式评估，**无需落盘 checkpoint**（内存中保存 n 个小模型，MNIST 级完全可承受；大模型场景再切到 `Serializer.save_checkpoint`）。

### 8.2 TrialExecution

```python
class TrialExecution:
    """一次配置的完整可续训执行体。"""

    def __init__(self, trial: Trial, cfg: dict, dataset_id: str, device="cpu",
                 num_workers=0, layers=None, loss_name="softmax_ce"):
        set_seed(trial.seed())
        self.model = build_model_only(cfg["model"])          # 不注册到 _model_store
        self.train_loader, self.val_loader = load_dataset_for_training(
            dataset_id, batch_size=cfg["batch_size"], val_split=0.2)
        self.optimizer = self._make_optimizer(cfg)
        self.loss_fn = self._make_loss(cfg)
        self.done = 0
        self.best = {"value": -np.inf if maximize else np.inf, "epoch": 0}
        self.history = []

    def run_until(self, target_epoch: int) -> dict:
        """从 self.done 训练到 target_epoch，逐 epoch 上报并判定剪枝。"""
        recorder = MetricsRecorder(self.trial, self.best, self.history)
        trainer = Trainer(self.model, self.loss_fn, self.optimizer,
                          on_epoch_end=recorder.on_epoch_end)
        recorder.bind(trainer)                  # 供剪枝时 request_stop
        try:
            trainer.fit(self.train_loader, self.val_loader,
                        epochs=target_epoch, start_epoch=self.done,
                        batch_size=cfg["batch_size"], device=self.device, verbose=False)
        finally:
            self.done = target_epoch
        if recorder.prune_requested:
            raise TrialPruned(f"pruned at step {recorder.last_step}")
        return {"best": self.best["value"], "history": self.history}
```

### 8.3 MetricsRecorder（剪枝的落地点）

```python
class MetricsRecorder:
    def on_epoch_end(self, m: dict):
        step = int(m["epoch"])                  # Trainer 传的是 1-based epoch
        value = m["val_acc"] if self.maximize else m["val_loss"]
        self.history.append((step, value, m["val_acc"], m["val_loss"]))
        if better(value, self.best["value"]):
            self.best.update(value=value, epoch=step)
            self._snapshot_weights()            # 可选：Module.to_dict() 快照
        self.trial.report(value, step)
        if self.trial.should_prune():
            self.prune_requested = True
            self.trainer.request_stop()         # 在 epoch 边界安全退出
```

> **为什么用 `request_stop()` 而不是在回调里抛异常**：`Trainer.fit` 没有 try/finally 包裹训练循环，抛异常会跳过后处理（`on_train_end`、进度条换行）并可能遗留 DataLoader 子进程。`request_stop()` 是框架已有的、在 epoch 边界生效的机制（[trainer.py:244](../../code/eneuro/train/trainer.py:244)）。
> **已知限制**：`request_stop()` 的检查发生在 `_check_early_stop` 之后，所以剪枝会比「早停」晚一个 epoch 生效——可接受（不影响正确性，只多花 1 个 epoch）。

### 8.4 目标结果与多目标

```python
@dataclass
class ObjectiveResult:
    value: float                      # 主目标（供 sampler 使用）
    values: dict[str, float]          # {"accuracy":…, "params":…, "latency_ms":…, "epochs":…}
    artifacts: dict[str, str]         # {"weights": path}
```

约束式多目标（推荐）：

```python
def constrained_score(values, constraints):
    """主目标 + 硬约束：违反约束时返回一个严格劣于任何可行解的惩罚值。"""
    feasible = all(values[k] <= v for k, v in constraints.items())
    return values["accuracy"] if feasible else -1e9
```

真 Pareto（可选，P4）：`non_dominated_sort` + 拥挤距离（NSGA-II），且**禁用剪枝**（Ray 文档亦警告复杂 scheduler 与多目标不兼容）。

---

## 九、NAS 设计（`nas/`）

### 9.1 基因编码

```python
gene = {
    "family": "cnn",                     # cnn（顺序卷积栈）| resnet（残差栈）
    "kernel_size": 3,                    # {3, 5}
    "use_bn": True,                      # bool
    "activation": "relu",                # {relu, sigmoid}
    "global_pool": True,                 # True=GAP，False=flatten+FC
    "fc_hidden": 128,                    # {64, 128, 256} 或 None
    "dropout": 0.1,                      # [0, 0.5]
    "stages": [                          # 长度 2–3
        {"out_channels": 32, "blocks": 2},
        {"out_channels": 64, "blocks": 2},
    ],
}
```

**编码为现有 JSON 配置**（可直接交给 `model_registry` / `build_model_only`）：

```json
{"type": "DynamicCNN",
 "params": {"in_channels": 1, "num_classes": 10, "gene": { ...上面那段... }}}
```

### 9.2 动态模型构建（`eneuro/nn/dynamic.py`）

```python
class DynamicCNN(Module):
    """按基因构建：stem → [stage(conv-bn-act [×blocks], pool)] × N → head"""
    def __init__(self, in_channels=1, num_classes=10, gene=None):
        super().__init__()
        self.gene = gene or DEFAULT_GENE
        self.stages = []                      # list[Sequential]（Layer 属性 → 自动纳入参数管理）
        ...
    def forward(self, x):
        x = x.to(self.device)
        for st in self.stages: x = st(x)
        return self.head(x)
```

实现注意（由现状分析得出）：

1. `Layer.__setattr__` 只把 `Parameter` / `Layer` 实例纳入 `_params`，**`list` 不会**被展开 → 必须用 `Sequential(*layers)` 或逐个 `setattr(self, f"stage{i}", stage)`，不能把层塞进普通 list。
2. `Linear` 的 `in_size` 惰性推断依赖 `inputs.shape[1]`，因此 `flatten` 之后接 `Linear` 可行；但 `global_pool` 分支需要 `GAP`（框架暂无）→ **M3 新增 `GlobalAvgPool2d`**（或 `F.global_avg_pool`）。
3. `BatchNorm` 的实现依赖 `Config.train` 全局开关，NAS 生成的模型若含 BN，则**不可在线程并发下训练**。
4. 注册进 `LAYER_REGISTRY`（`"DynamicCNN": DynamicCNN`）后，Web 端可以直接构建、保存、Grad-CAM 分析搜索出的模型。

### 9.3 变异算子表

| 算子 | 作用 | 实现 | 权重 |
|---|---|---|---|
| `mutate_kernel` | 3 ↔ 5 | 离散翻转 | 1 |
| `mutate_blocks` | 某 stage 的 `blocks ± 1`（裁剪到 [1, 4]） | 整数抖动 | 2 |
| `mutate_channels` | 某 stage 的 `out_channels × {0.5, 2}`（裁剪到 {16,32,64,128,256}） | 对数步进 | 2 |
| `mutate_depth` | 增/删一个 stage（保持通道单调不减） | 列表操作 | 1 |
| `toggle_bn` | `use_bn` 取反 | 布尔 | 1 |
| `mutate_activation` | relu ↔ sigmoid | 离散 | 1 |
| `mutate_dropout` | `±0.1`，裁剪到 [0, 0.5] | 连续抖动 | 1 |
| `mutate_fc` | `fc_hidden ∈ {None, 64, 128, 256}` | 离散 | 1 |
| `toggle_global_pool` | `global_pool` 取反 | 布尔 | 1 |

约束校验（`gene.validate()`）：池化后空间尺寸 ≥ 1（由输入尺寸与 stage 数推导）、通道数必须是 `groups` 的倍数、参数量 ≤ `param_budget`、禁止 `dropout > 0` 与 `use_bn=False` 同时出现在极深网络（可选软约束）。

### 9.4 零成本代理（`nas/proxy.py`）

统一签名：`score(model, in_shape, device) -> float`（**越大越好**）。

| 代理 | 实现要点 | 成本 |
|---|---|---|
| `params_score` | `-count_params(model)`（越小越好，取负） | 首次 forward 后 O(#params) |
| `grad_norm` | 一个 batch 前反向一次，`‖∇_θ L‖₂` | 1 次前反向 |
| `naswot` | 无梯度前向一批输入，取 ReLU 后激活二值化 `B ∈ {0,1}^{N×F}`，计算 `K = B Bᵀ` 的 `logdet(K + εI)` | 1 次前向（需 `F.relu` 后取中间张量） |
| `synflow` | 权重取绝对值、输入全 1，迭代 §次前反向累积 `R = Σ|θ ⊙ ∂R/∂θ|` | 3–5 次前反向 |
| `zen_score` | 多个 Gaussian 输入的梯度范数乘子累积（近似线性区域计数） | 若干次前反向 |

> 实现前提：`naswot` / `zen` 需要「取中间激活」，框架已有 `utils/hooks.py` 的 `HookManager.register_forward_hook` 与 `capture_features(layer)`；对 `DynamicCNN` 可在 `forward` 内部直接缓存激活（更简单、无 hook 开销），推荐后者。

**使用策略**（研究结论：Spearman ≈ 0.82，只能粗筛）：先用 proxy 对 ≥ 60 个候选打分，淘汰底部 50%–70%，其余进入 Regularized Evolution + 短训（`epochs=3`），最终 Top-3 用满预算重训。

---

## 十、存储设计（`storage.py`）

### 10.1 接口

```python
class BaseStorage:
    def create_study(self, study_meta: dict) -> str
    def save_trial(self, study_id, trial) -> None
    def add_intermediate(self, study_id, number, step, value) -> None
    def load_trials(self, study_id) -> list[Trial]
    def list_studies(self) -> list[dict]
```

实现：`MemoryStorage`（测试）、`JsonStorage`（单文件，便于 Web 导出）、`SQLiteStorage`（默认，支持 resume 与并发读）。

### 10.2 SQLite Schema

```sql
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS studies (
    study_id     TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    direction    TEXT NOT NULL,           -- minimize | maximize
    space_json   TEXT,                    -- 声明式搜索空间（可空）
    sampler_json TEXT NOT NULL,           -- 采样器类型与超参（含 seed）
    pruner_json  TEXT NOT NULL,
    budget_json  TEXT,                    -- {"n_trials":…, "timeout":…}
    meta_json    TEXT                     -- 数据集、设备、框架版本
);

CREATE TABLE IF NOT EXISTS trials (
    study_id     TEXT NOT NULL,
    number       INTEGER NOT NULL,
    state        TEXT NOT NULL,           -- pending|running|complete|pruned|fail|stopped
    params_json  TEXT NOT NULL,
    values_json  TEXT,                    -- 多目标向量
    value        REAL,                    -- 主目标（冗余，便于排序/索引）
    started_at   TEXT,
    finished_at  TEXT,
    duration_s   REAL,
    error        TEXT,
    PRIMARY KEY (study_id, number)
);

CREATE TABLE IF NOT EXISTS trial_intermediate (
    study_id TEXT NOT NULL,
    number   INTEGER NOT NULL,
    step     INTEGER NOT NULL,
    value    REAL NOT NULL,
    PRIMARY KEY (study_id, number, step)
);

CREATE TABLE IF NOT EXISTS trial_artifacts (
    study_id TEXT NOT NULL,
    number   INTEGER NOT NULL,
    kind     TEXT NOT NULL,               -- weights | figure | log
    path     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trials_state ON trials(study_id, state);
CREATE INDEX IF NOT EXISTS idx_inter_step  ON trial_intermediate(study_id, step);
```

**resume 语义（对齐 Optuna 的已知坑）**：`sampler_json` / `pruner_json` 必须把**采样器与剪枝器的配置**（含 `seed`）一起落盘，因为 RDB 只存 trial 数据，不存对象状态。resume 时：

```python
Study.load("hpo_lenet_mnist", storage="sqlite:///eneuro_automl.db", load_if_exists=True)
# 内部：重建 sampler/pruner（读 sampler_json/pruner_json），恢复 trial 计数与 intermediate 历史
```

---

## 十一、并发与资源管理（`runner.py`）

### 11.1 三种执行模式

| 模式 | 机制 | 适用 | 限制 |
|---|---|---|---|
| `serial`（默认） | 当前线程顺序执行 | 单 GPU / 小数据集 / 首次跑通 | 无并行 |
| `thread` | `ThreadPoolExecutor(max_workers=N)` | CPU、**无 Dropout/BN** 的模型 | `Config.train` 全局态污染；GIL 使纯 Python 算子难以加速 |
| `process` | `multiprocessing.get_context("spawn").Pool` | CPU 大规模并行 | Windows 下启动慢；`Dataset` 需可 pickle；GPU 上 `1 进程 = 1 卡` |

### 11.2 资源锁

```python
class ResourcePool:
    """device -> 可用槽位。GPU 默认每卡 1 槽（显存不可预测），CPU 默认 cores//2 槽。"""
    def acquire(self, need_gpu: bool, timeout: float) -> str: ...
    def release(self, device: str) -> None: ...
```

- GPU 上并发训练在 EnNeuro 上风险高（`cupy` 内存池 + 全局 `Config`），**默认每卡 1 个试验**。
- 建议在文档与 UI 上显式提示：「GPU 请用 `max_concurrent=1`，并行收益靠多保真度（SHA）而非多 worker」。

### 11.3 事件回调（为 SSE 准备）

`StudyRunner` 暴露统一事件流，与现有 `task_manager` 的消息形状保持一致：

```python
{"type": "study_status", "study_id": "...", "status": "running"}
{"type": "trial_start",  "number": 3, "params": {...}}
{"type": "epoch",        "number": 3, "epoch": 2, "val_acc": 0.91, "val_loss": 0.28}
{"type": "trial_end",    "number": 3, "state": "complete", "value": 0.931, "duration_s": 42.1}
{"type": "study_done",   "study_id": "...", "best": {"number": 3, "value": 0.931}}
{"type": "error",        "message": "..."}
```

---

## 十二、Web 集成设计

### 12.1 新增路由（`web_server/routers/automl.py`）

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/automl/studies` | 创建并启动 study（body 见下） |
| `GET` | `/api/automl/studies` | 列出 study（含状态、最佳值、trial 数） |
| `GET` | `/api/automl/studies/{id}` | study 详情（空间、采样器、预算、汇总） |
| `GET` | `/api/automl/studies/{id}/trials` | trial 列表（支持 `?state=`、`?sort=value`） |
| `GET` | `/api/automl/studies/{id}/stream` | SSE 实时事件（复用 `training.py` 的 `event_generator` 写法） |
| `POST` | `/api/automl/studies/{id}/stop` | 请求停止（置 `_stop_requested`，trial 边界退出） |
| `GET` | `/api/automl/studies/{id}/report` | `?format=json|csv|markdown` |
| `GET` | `/api/automl/studies/{id}/importance` | 参数重要性 |
| `GET` | `/api/automl/studies/{id}/curves` | 所有 trial 的中间值曲线（剪枝诊断） |
| `POST` | `/api/automl/studies/{id}/best/build` | 用最佳配置在 `_model_store` 中建模型，返回 `model_id`（供训练/推理/Grad-CAM 复用） |
| `POST` | `/api/automl/studies/{id}/best/save` | 最佳模型权重落盘到 `saved_models/` |

请求体（Pydantic，加入 `schemas.py`）：

```python
class AutoMLStartRequest(BaseModel):
    name: str
    dataset_id: str
    space: dict                      # SearchSpace JSON（或 preset 名："CNN_HPO" / "CNN_HPO_NAS"）
    sampler: str = "tpe"             # random | grid | tpe | evolution
    pruner: str = "median"           # none | median | sha | hyperband
    direction: str = "maximize"
    n_trials: int = 30
    max_epochs: int = 10             # 同时也是 Hyperband 的 R
    timeout_s: int | None = 3600
    device: str = "cpu"
    max_concurrent: int = 1
    objective: str = "val_accuracy"  # val_accuracy | val_loss | macro_f1
    constraints: dict = {}           # {"params": 1_000_000, "latency_ms": 50}
    seed: int = 0
```

### 12.2 服务层（`web_server/services/automl_service.py`）

对齐现有 `task_manager.py` 的「线程 + `queue.Queue` + 后台 daemon 线程」范式：

```python
@dataclass
class StudyTask:
    study_id: str
    thread: threading.Thread | None = None
    q: queue.Queue | None = None
    status: str = "pending"          # pending|running|finished|stopped|error
    study: object | None = None      # Study 实例（便于 stop 时置标志）
    error: str | None = None

_studies: dict[str, StudyTask] = {}

def start_study(req: dict) -> str: ...
def stop_study(study_id: str) -> bool: ...
def drain_queue(study_id: str) -> list[dict]: ...
```

要点：

1. **不要在请求线程里训练**（`Training` 路由已有同样处理）。
2. `Study` 的 storage 用 SQLite 落盘（`saved_models/automl/<study_id>.db`），这样**进程重启后可恢复**。
3. 最佳模型构建走 `build_model_only(cfg)` + 手动 `_model_store[model_id] = model`，复用现有 `/api/training/start` 与 `/api/explain/*`。

### 12.3 前端（`frontend_static/index.html` 新页签）

结构与现有卡片式布局一致，新增 `nav` 项「自动调参」：

| 区域 | 内容 | 依赖 |
|---|---|---|
| ① 配置区 | 数据集下拉（`/api/datasets`）、搜索空间预设选择 + JSON 编辑器、采样器/剪枝器/预算/设备 | 表单 |
| ② 运行控制 | 启动 / 停止 / 状态徽标 / 已用时间 / 当前 trial 进度 | SSE |
| ③ 试验表格 | `# | 状态 | 主目标 | 各参数 | 耗时`，支持按目标排序、按状态过滤、行点击高亮 | 表格 |
| ④ 优化历史 | 散点 + 最优阶梯线（ECharts `line` + `marker`） | `optimization_history` |
| ⑤ 平行坐标 | 每维归一化折线，top-10 高亮 | ECharts `parallel` |
| ⑥ 参数重要性 | 横向条形图 | `/importance` |
| ⑦ 曲线束 | 所有 trial 的 val_acc–epoch 曲线，被剪枝者灰色 | `/curves` |
| ⑧ 最佳配置 | 参数表 + 「用于训练」/「保存模型」按钮 | `/best/build`、`/best/save` |

ECharts 已在页面中以 CDN 引入，**无需新增前端依赖**。

---

## 十三、报告与参数重要性

### 13.1 重要性（`importance.py`，零依赖）

对每个参数 `p`：

1. 取所有 `COMPLETE` trial 的 `(p_i, y_i)`；
2. 数值参数按分位数分箱（`k = min(8, ⌈√n⌉)`），类别参数直接按取值分组；
3. 计算单因素方差分析的**方差解释比例**：
   `R²(p) = SS_between / SS_total`，其中 `SS_between = Σ_g n_g (ȳ_g - ȳ)²`，`SS_total = Σ (y_i - ȳ)²`；
4. 两两参数组合重复一次，`interaction(p, q) = R²_pq - R²_p - R²_q`（截断到 ≥ 0）；
5. 归一化到「和为 1」输出（与 fANOVA/MDI 的可视化惯例一致）。

> 与 fANOVA 的差异：本方法不做随机森林边缘化，无法处理高阶交互；但对「lr/batch/dropout 谁更重要」这类结论足够，且零依赖、可解释、可单元测试。若后续引入 sklearn，可平滑替换为 MDI。

### 13.2 报告导出（`report.py`）

```python
study.export("markdown")   # → 结论段 + 试验表 + 重要性 + 预算消耗
study.export("csv")        # → 一行一个 trial，列 = 参数 + 目标 + 耗时 + 状态
study.export("json")       # → 完整可回放（含 space / sampler / 全部 intermediate）
study.plot("parallel")     # → matplotlib（可选依赖，缺省时提示改用 Web 视图）
```

报告固定包含的「答辩友好」字段：

| 字段 | 说明 |
|---|---|
| 总 trial 数 / 有效 trial 数 / 剪枝数 / 失败数 | 搜索健康度 |
| 等效满预算 epoch 数 vs 实际消耗 | 多保真度的收益量化 |
| 随机基线 vs 本方法（同预算） | **必须有对照**，否则结论不可信 |
| 最佳配置 + 95% 置信区间（多次重复训练） | 规避「单次结果」误导 |
| 参数重要性 Top-3 | 解释性 |

---

## 十四、与 AO 模块的联合搜索

搜索空间可直接引用 AO 的开关（`eneuro/ao/__init__.py`）：

```python
PERF_SPACE = SearchSpace({
    **_CNN_HPO,
    "fusion":  CategoricalParam("fusion", ("on", "off")),          # auto_optimize
    "amp":     CategoricalParam("amp", ("off", "fp16")),           # AutoCastManager / GradScaler
    "quant":   CategoricalParam("quant", ("none", "int8", "int16")),# QuantizeManager
})
```

`objective` 中：

```python
model = build_model_only(cfg)
if cfg["fusion"] == "on":
    graph = model_to_graph(model); graph_apply_fuse(graph)
latency = measure_latency(model, in_shape, device, warmup=5, repeat=20)   # utils/model_stats.py
values = {"accuracy": acc, "latency_ms": latency, "params": count_params(model)}
```

**注意**：latency 测量在小模型上噪声大（±10%），因此 **不建议**把 latency 放进主目标；用「约束」（`latency_ms ≤ L_max`）或仅作为报告的附加列。

---

## 十五、实现关键细节清单（易错点）

| # | 细节 | 正确处理 |
|---|---|---|
| 1 | 模型构建注册泄漏 | 新增 `build_model_only(config)`（`model_registry.build_model_from_config` 的变体，不写 `_model_store`），AutoML 全部走它 |
| 2 | 早停崩溃（G1） | `init_early_stop` 仅在 `enable_early_stop=True` 且 `verbose` 时触发；先修 f-string，AutoML 使用自己的剪枝，不启用框架早停 |
| 3 | `on_epoch_end` 的 train 指标是 val 的副本 | 报告中 train/val 曲线只展示 val，或先修 G4 |
| 4 | 全局 `Config.train` | 每个 trial 结束显式 `Config.train = True` 复位；并发仅限无 BN/Dropout 结构 |
| 5 | 随机性来源 | `set_seed(trial.seed())` 覆盖 `random` / `np.random` / `cp.random`；DataLoader 的 `shuffle` 用 `random` 模块 |
| 6 | 每次 trial 重新读取数据很慢 | `Dataset` 实例在 study 级缓存（只读共享），`DataLoader` 每 trial 新建（`shuffle` 用新种子） |
| 7 | `Tensor` 计算图残留显存 | 每 epoch 结束 `del y_hat, loss`（`Trainer` 已做）；trial 结束 `model = None`；GPU 上可 `cp.get_default_memory_pool().free_all_blocks()` |
| 8 | 数值爆炸 | `lr` 上限约束 + 检测 `NaN` loss 立即置 `FAIL` 并记录（不浪费预算） |
| 9 | 参数量统计时机 | 必须 dummy forward 一次（`Linear.W` 惰性初始化） |
| 10 | `Layer._params` 只认 `Parameter`/`Layer` | 动态模型用 `Sequential` 或 `setattr`，禁止用 `list` 装层 |
| 11 | 剪枝后仍继续训练 | 剪枝标志在 `finally` 中检查并抛 `TrialPruned`，确保 `TrialExecution` 状态一致 |
| 12 | Windows 多进程 | `spawn` 上下文；worker 内重新 `import`；`num_workers=0` |
| 13 | 试验并发与 `_model_store` | AutoML 不写 `_model_store`，避免 Web 进程内存膨胀 |

---

## 十六、依赖与兼容性

| 依赖 | 现状 | AutoML 方案 |
|---|---|---|
| `numpy` | 已有 | 采样器 / KDE / 重要性 / 代理全部只用 numpy |
| `sqlite3` | 标准库 | 存储层 |
| `matplotlib` / `seaborn` / `scipy` | 代码已用但未声明 | 报告出图为**可选**（`try: import matplotlib`），Web 端用 ECharts 为主 |
| `fastapi` / `uvicorn` | 代码已用但未声明 | 仅 Web 集成路径需要 |
| `cupy` | 可选 | GPU 试验时使用；`set_seed` 需按是否安装分别处理 |

**向后兼容承诺**：`automl` 为新增子包，`eneuro/__init__.py` 中以**惰性导入**方式暴露（`from . import automl`），避免影响现有 `import eneuro` 的启动时间与依赖。对 `Trainer` / `Optimizer` 的改动均为「新增可选参数」，默认值保持原行为。

---

## 十七、风险与缓解

| 风险 | 概率 | 影响 | 缓解 |
|---|---|---|---|
| 单 trial 太慢，搜不动 | 中 | 搜索结论无统计意义 | 强制多保真度（SHA）；先跑 micro-benchmark 定 `R`；支持 `timeout` 闸门 |
| 验证集过拟合（选择偏差） | 高 | 报告精度虚高 | 报告必须含「held-out test」列；提供 `nested_cv=True` 模式（外层 K 折） |
| 剪枝误杀（lr 大、前期差后期好） | 中 | 漏掉最优配置 | `n_warmup_steps=1~2`；Top-K 保留（`n_min_trials`） |
| 线程并发导致结果不可复现 | 中 | 试验互相污染 | 默认串行；线程模式在 UI 上标注「实验性」 |
| GPU 显存碎片 | 中 | OOM | 每 trial 后 `free_all_blocks`；`max_concurrent=1` |
| Windows 进程池卡死 | 中 | study 挂住 | `timeout` + 心跳；优先串行；CI 只测串行路径 |
| 依赖缺失（matplotlib/fastapi） | 低 | 报告/接口不可用 | 可选导入 + 明确报错信息 |
| 搜索空间设计不当（无收益） | 中 | 「AutoML 没用」的结论 | 提供预设空间 + 强制随机基线对照 + 参数重要性与搜索范围合理性检查 |

---

## 十八、验收导向的设计自检

本方案应满足以下可验证命题（详见 [04_实施计划与验收标准.md](./04_实施计划与验收标准.md)）：

1. **正确性**：在 2D 合成目标（`f(x,y) = (x-3)² + (y+1)²`）上，TPE 在 40 trial 内的最优值优于 Random（重复 5 个 seed 的中位数比较）。
2. **效率**：在 LeNet+MNIST 上，SHA（`R=27, η=3`）达到与「满预算 Random 搜索」相当的精度，但总 epoch 消耗 ≤ 50%。
3. **可复现**：相同 `study.seed` 两次运行，trial 参数序列完全一致（哈希相等）。
4. **鲁棒性**：注入 NaN / 异常的目标函数不会让 study 崩溃，trial 记为 `FAIL` 并继续。
5. **可恢复**：study 进程被 kill 后 `load_if_exists=True` 重启，试验编号与历史继续正确。
6. **非侵入**：不实现 AutoML 时，现有 `pytest code/tests` 全部通过。
