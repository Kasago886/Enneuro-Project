# AutoML 使用指南与 API 参考

> 编写日期：2026-11-04
> 文档版本：v1.0（**前瞻性文档**：描述待实现的目标 API，随 M1–M4 实现同步校准）
> 配套文档：[03_AutoML实现方案.md](./03_AutoML实现方案.md)、[04_实施计划与验收标准.md](./04_实施计划与验收标准.md)

---

## 一、三分钟上手

### 1.1 Python：声明式搜索空间（推荐）

```python
import sys
sys.path.append("code")

from eneuro.automl import Study, SearchSpace, FloatParam, IntParam, CategoricalParam
from eneuro.automl.objective import objective_for_cnn   # 内置目标：构建→训练→读指标

space = SearchSpace({
    "lr":         FloatParam("lr", 1e-4, 1e-1, log=True),
    "l2_lambda":  FloatParam("l2_lambda", 1e-6, 1e-2, log=True),
    "optimizer":  CategoricalParam("optimizer", ("sgd", "momentum_sgd", "adam")),
    "batch_size": CategoricalParam("batch_size", (16, 32, 64, 128)),
    "dropout":    FloatParam("dropout", 0.0, 0.5),
})

study = Study(
    name="hpo_lenet_mnist",
    space=space,
    sampler="tpe",
    pruner="sha",              # successive halving
    direction="maximize",
    n_trials=30,
    seed=0,
    storage="saved_models/automl/eneuro_automl.db",
)

study.optimize(objective_for_cnn(
    dataset_id="mnist",
    model={"preset": "LeNet"},
    max_epochs=10,
    device="cpu",
))

print(study.best_trial().params, study.best_trial().value)
print(study.export("markdown"))
```

### 1.2 Python：define-by-run（条件空间最灵活）

```python
from eneuro.automl import Study, TrialPruned

def objective(trial):
    opt_name = trial.suggest_categorical("optimizer", ["sgd", "momentum_sgd", "adam"])
    lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
    momentum = trial.suggest_float("momentum", 0.8, 0.99) if opt_name == "momentum_sgd" else None

    result = run_one_training(opt_name, lr, momentum)     # 返回 {"val_acc":..., "epochs":...}
    return result["val_acc"]

study = Study(name="demo", sampler="tpe", direction="maximize", n_trials=20)
study.optimize(objective)
```

### 1.3 命令行

```powershell
# 超参数搜索（CPU）
python -m eneuro.automl.cli --space CNN_HPO --dataset mnist --preset LeNet `
    --sampler tpe --pruner sha --n-trials 30 --max-epochs 10 --device cpu `
    --storage saved_models/automl/eneuro_automl.db

# 结构搜索（NAS-lite）
python -m eneuro.automl.cli --space CNN_HPO_NAS --dataset mnist --nas evolution `
    --proxy naswot --n-trials 60 --max-epochs 6 --device cpu

# 恢复未完成的 study
python -m eneuro.automl.cli --load hpo_lenet_mnist --n-trials 20
```

### 1.4 Web

1. 启动服务：`python code/web_server/main.py`（或 `start_web_server.bat`）
2. 打开 `http://127.0.0.1:8000/app`，切到「自动调参」页签
3. 选择数据集与搜索空间预设 → 设置预算 → 启动 → 观察试验表与优化曲线
4. 搜索结束后点「用于训练」把最佳配置交给训练页签，或「保存模型」落盘

---

## 二、核心 API 参考

### 2.1 `SearchSpace`

```python
from eneuro.automl import SearchSpace, FloatParam, IntParam, CategoricalParam, ConstantParam, ConditionalParam

space = SearchSpace(params: dict[str, ParamSpec])
```

| 方法 | 说明 |
|---|---|
| `space.sample(rng, fixed=None) -> dict` | 采样一组参数；`fixed` 用于固定某些维度 |
| `space.grid(max_points=512) -> list[dict]` | 笛卡尔积展开（超限抛 `SearchSpaceError`） |
| `space.to_json() -> dict` / `SearchSpace.from_json(obj)` | 序列化往返（Web 与存储使用同一格式） |
| `space.validate(params) -> None` | 校验合法性（条件参数一致性、取值域） |
| `space.iter_resolved(params) -> Iterator[(name, spec)]` | 已确定父参数下「应当存在」的参数列表 |

参数类型：

| 类型 | 字段 | 说明 |
|---|---|---|
| `FloatParam` | `name, low, high, log=False, step=None` | `log=True` 要求 `low > 0` |
| `IntParam` | `name, low, high, log=False, step=1` | 闭区间 |
| `CategoricalParam` | `name, choices` | `choices` 元素必须可 JSON 序列化 |
| `ConstantParam` | `name, value` | 固定值（便于记录进 trial 参数） |
| `ConditionalParam` | `parent, when_in, param` | 仅当父参数命中 `when_in` 时存在 |

内置预设：

| 预设 | 内容 |
|---|---|
| `CNN_HPO` | lr / l2_lambda / optimizer / momentum / beta1 / batch_size / dropout / preset |
| `CNN_HPO_NAS` | `CNN_HPO` + 结构基因（kernel / blocks / channels / depth / bn / activation / global_pool / fc） |
| `PERF_SPACE` | `CNN_HPO` + AO 开关（fusion / amp / quant） |

### 2.2 `Study`

```python
Study(name: str,
      space: SearchSpace | None = None,
      sampler: str | BaseSampler = "tpe",      # random | grid | tpe | evolution
      pruner: str | BasePruner = "median",     # none | median | percentile | sha | hyperband
      direction: str = "maximize",             # maximize | minimize
      n_trials: int = 50,
      timeout: float | None = None,            # 秒
      seed: int = 0,
      storage: str | BaseStorage | None = None,   # Path / sqlite:///… / MemoryStorage()
      max_concurrent: int = 1,
      load_if_exists: bool = False)
```

| 方法 / 属性 | 说明 |
|---|---|
| `optimize(objective) -> Study` | 主循环；`objective` 可为 `fn(trial) -> float` 或 `fn(params) -> float` |
| `best_trial() -> Trial \| None` | 最优 trial（多目标时按主目标） |
| `trials(state=None) -> list[Trial]` | 试验列表 |
| `history() -> list[tuple[int, float]]` | `(number, value)` 序列，用于优化曲线 |
| `param_importances(top_k=5) -> dict[str, float]` | 参数重要性（和为 1） |
| `pareto_front() -> list[Trial]` | 多目标时的非支配解集 |
| `export(fmt="csv" \| "json" \| "markdown") -> str` | 导出报告内容 |
| `save(path=None)` / `Study.load(name, storage=...)` | 显式持久化 / 恢复 |
| `stop()` | 请求停止（当前 trial 在 epoch 边界退出） |
| `summary() -> dict` | 汇总（总数/剪枝数/失败数/总 epoch/墙钟时间/最佳值） |

### 2.3 `Trial`

```python
trial.number: int
trial.state: TrialState          # PENDING / RUNNING / COMPLETE / PRUNED / FAIL / STOPPED
trial.params: dict
trial.values: list[float]        # 多目标向量
trial.intermediate: dict[int, float]
trial.duration: float            # 秒
trial.error: str | None
trial.summary() -> dict          # 用于事件推送与表格渲染

trial.suggest_float(name, low, high, log=False, step=None) -> float
trial.suggest_int(name, low, high, log=False, step=1) -> int
trial.suggest_categorical(name, choices) -> Any
trial.report(value: float, step: int) -> None
trial.should_prune() -> bool
trial.seed() -> int
```

### 2.4 采样器

| 名称 | 构造参数 | 说明 |
|---|---|---|
| `RandomSampler` | `seed=None` | 每 trial 由 `(study.seed, number)` 派生种子，天然可复现 |
| `GridSampler` | `shuffle=False` | 网格展开后按序/打乱取点 |
| `TPESampler` | `n_startup_trials=10, n_ei_candidates=24, gamma=None(自适应), p_prior=0.1, constant_liar=False` | 一维 KDE + EI 候选选优 |
| `EvolutionSampler` | `population_size=25, tournament_size=3, n_mutations=(1,2)` | Regularized Evolution（age property） |

### 2.5 剪枝器

| 名称 | 构造参数 | 说明 |
|---|---|---|
| `NopPruner` | — | 不剪枝 |
| `MedianPruner` | `n_startup_trials=5, n_warmup_steps=1, interval_steps=1, n_min_trials=1` | 与同 step 历史中位数比较 |
| `PercentilePruner` | `percentile=25.0, ...` | 与指定分位数比较（更激进） |
| `SuccessiveHalvingPruner` | `min_resource=1, reduction_factor=3, bootstrap_count=0` | ASHA 语义 |
| `HyperbandPruner` | `min_resource=1, max_resource="auto", reduction_factor=3` | bracket 调度，内部复用 SHA |

### 2.6 目标函数适配器

```python
from eneuro.automl import objective_for_cnn

obj = objective_for_cnn(
    dataset_id="mnist",                 # 来自 web_server 的 dataset 注册表
    model_from_params=lambda p: {"preset": p["preset"]},   # 参数 → model config
    max_epochs=10,
    device="cpu",
    metric="val_accuracy",              # val_accuracy | val_loss | macro_f1
    val_split=0.2,
    num_workers=0,
    constraints={"params": 1_000_000},  # 硬约束（可选）
)
study.optimize(obj)
```

返回值约定：`objective(trial) -> float`（主目标，越大越好；`direction="minimize"` 时内部自动取负）。

**分层接口（需要自定义训练流程时使用）**：

```python
from eneuro.automl.execution import TrialExecution

class MyExecution(TrialExecution):
    def _make_optimizer(self, cfg):
        from eneuro.nn.optim import Adam
        return Adam(self.model.get_params_list(), lr=cfg["lr"], l2_lambda=cfg["l2_lambda"])
```

---

## 三、Web API 参考

Base：`http://127.0.0.1:8000/api/automl`

### 3.1 创建并启动 study

`POST /studies`

```json
{
  "name": "hpo_lenet_mnist",
  "dataset_id": "ab12cd34",
  "space": {"preset": "CNN_HPO"},
  "sampler": "tpe",
  "pruner": "sha",
  "direction": "maximize",
  "n_trials": 30,
  "max_epochs": 10,
  "timeout_s": 3600,
  "device": "cpu",
  "max_concurrent": 1,
  "objective": "val_accuracy",
  "constraints": {},
  "seed": 0
}
```

响应：`{"study_id": "5f3a91c2"}`

`space` 支持两种写法：

```json
{"preset": "CNN_HPO"}
```

```json
{"lr": {"type": "float", "low": 0.0001, "high": 0.1, "log": true},
 "optimizer": {"type": "categorical", "choices": ["adam", "momentum_sgd"]},
 "batch_size": {"type": "categorical", "choices": [32, 64]}}
```

### 3.2 其它端点

| 方法 | 路径 | 响应要点 |
|---|---|---|
| `GET` | `/studies` | `[{study_id, name, status, n_trials, best_value, best_number, elapsed_s}]` |
| `GET` | `/studies/{id}` | study 详情 + `summary()` |
| `GET` | `/studies/{id}/trials?state=complete&sort=-value` | trial 列表（含 params / value / duration） |
| `GET` | `/studies/{id}/curves` | `[{number, points: [[epoch, value], ...], pruned: bool}]` |
| `GET` | `/studies/{id}/importance` | `{"lr": 0.52, "l2_lambda": 0.21, ...}` |
| `GET` | `/studies/{id}/report?format=markdown` | `text/markdown` 报告 |
| `POST` | `/studies/{id}/stop` | `{"ok": true}` |
| `POST` | `/studies/{id}/best/build` | `{"model_id": "...", "config": {...}}` |
| `POST` | `/studies/{id}/best/save` | `{"file": "hpo_lenet_mnist_best.json"}` |
| `GET` | `/studies/{id}/stream` | SSE 事件流 |

### 3.3 SSE 事件

```
event: study_status
data: {"study_id": "5f3a91c2", "status": "running"}

event: trial_start
data: {"number": 0, "params": {"lr": 0.0032, "optimizer": "adam", "batch_size": 64}}

event: epoch
data: {"number": 0, "epoch": 1, "val_acc": 0.811, "val_loss": 0.62}

event: trial_end
data: {"number": 0, "state": "complete", "value": 0.962, "duration_s": 38.4}

event: study_done
data: {"study_id": "5f3a91c2", "best": {"number": 0, "value": 0.962}}
```

---

## 四、配置与文件布局

```
saved_models/
└── automl/
    ├── eneuro_automl.db         # SQLiteStorage（多 study 共用一个库）
    ├── 5f3a91c2.json            # JsonStorage 导出（可选）
    └── 5f3a91c2_report.md       # 报告
```

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `storage` | `saved_models/automl/eneuro_automl.db` | 路径 / `sqlite:///…` / `memory://` |
| `n_trials` | 50 | 配置数（多保真度下不是评估次数） |
| `timeout` | `None` | 墙钟秒，与 `n_trials` 共同构成双闸门 |
| `max_concurrent` | 1 | GPU 建议保持 1 |
| `num_workers`（DataLoader） | 0 | 并发试验下必须为 0（Windows） |
| `val_split` | 0.2 | 训练/验证切分 |
| `prune_eval_fraction` | 1.0 | <1 时中间评估只用验证集子集（加速剪枝判定） |

---

## 五、与现有功能组合

### 5.1 搜索出的模型直接用于其它功能

```python
# 1) 从 study 取最佳配置
best_cfg = study.best_trial().params["model"]        # {"preset": "LeNet"} 或 {"type": "DynamicCNN", ...}

# 2) 交给 Web 训练接口（返回 model_id）
import requests
model_id = requests.post("http://127.0.0.1:8000/api/models/build", json=best_cfg).json()["model_id"]

# 3) 训练 / 推理 / Grad-CAM 全部可用
requests.post("http://127.0.0.1:8000/api/training/start",
              json={"model_id": model_id, "dataset_id": "ab12cd34", "epochs": 20})
```

### 5.2 与 AO（自动融合 / 混合精度 / 量化）联合搜索

```python
from eneuro.automl import PERF_SPACE

study = Study(name="perf_tradeoff", space=PERF_SPACE, sampler="tpe",
              pruner="none",              # 多目标/约束场景建议关闭剪枝
              n_trials=24, direction="maximize")
study.optimize(objective_for_cnn(
    dataset_id="mnist",
    max_epochs=6,
    constraints={"params": 500_000, "latency_ms": 40},
))
```

### 5.3 与可解释性联动

最佳模型的中间层名可用于 `explain_service`：

```python
trial.model_layer_names()      # ["stages.0.l1", "stages.1.l0", ...]（按 _flatten_params 的键）
```

---

## 六、常见问题（FAQ）

**Q1：为什么 GPU 上建议 `max_concurrent=1`？**
EnNeuro 的 `Layer.device` 与 `Config.train` 是**全局/实例混合**状态，Cupy 内存池也在进程级共享。多 trial 并发会互相污染参数设备与训练标志，且显存峰值不可预测。并行收益请通过**多保真度（SHA/Hyperband）**获得，而不是多 worker。

**Q2：为什么 `lr` 要按优化器分别设定范围？**
Adam 的常用区间是 `[1e-5, 1e-2]`，SGD 是 `[1e-3, 1.0]`。若共用 `[1e-4, 1e-1]`，SGD 侧的可行区被过度压缩，搜索会系统性偏向 Adam。使用 `CNN_HPO` 预设时，采样器会按 `optimizer` 的取值重新映射 `lr` 分位数（方案 §四）。

**Q3：`l2_lambda` 和 PyTorch 的 `weight_decay` 一样吗？**
不完全一样。EnNeuro 在 `Optimizer._apply_regularization` 中**只对 `name == "W"` 的参数**加正则，偏置与 BatchNorm 参数被跳过；PyTorch 的 `weight_decay` 默认作用于全部参数。跨框架比较时需注意语义差异。

**Q4：为什么搜索出来的最佳精度比手工调的低？**
先检查三件事：① 是否做了随机基线对照（同预算、同 seed 数）；② `n_trials` 是否足够（小数据集建议 ≥30）；③ 验证集是否太小（`val_split < 0.15` 时指标方差会淹没搜索收益）。若仍无收益，属正常现象——小模型 + 小数据集上随机搜索常常已经接近最优（DARTS 论文中 random search 仅差 0.5 个点）。

**Q5：study 跑到一半被杀掉，能恢复吗？**
可以。`Study(..., storage=db_path, load_if_exists=True)` 会恢复 trial 编号、参数与中间值。**但采样器与剪枝器的超参必须一致**（它们存在于 `sampler_json` / `pruner_json` 中）；不一致会导致后续采样分布与历史不匹配。

**Q6：剪枝会不会误杀「慢热」的配置？**
会。缓解手段：`n_warmup_steps ≥ 1`（前 1–2 epoch 不剪）、`n_min_trials ≥ 2`、或改用 `PercentilePruner(percentile=10)`。也可以保留 top-K 的「复活」机制（方案 §十七 风险表）。

**Q7：报告里的精度可以直接写进论文吗？**
不能直接写。搜索过程消耗了验证集信息，会带来选择偏差（Cawley & Talbot, JMLR 2010）。论文/报告中的最终精度必须来自**未参与搜索**的测试切分，或使用嵌套交叉验证（`nested_cv=True`）。

---

## 七、错误码

| 异常 | 触发场景 | 处理建议 |
|---|---|---|
| `SearchSpaceError` | 条件参数父值非法、`log=True` 但 `low ≤ 0`、网格超限 | 修正空间定义 |
| `BudgetExhausted` | `timeout` 或 `n_trials` 用尽 | 正常终止，非错误 |
| `TrialPruned` | 剪枝器判定应当停止 | 由 `Study` 内部捕获，用户无需处理 |
| `TrialFailed` | 目标函数抛异常 | 查看 `trial.error`；study 会继续 |
| `StorageError` | SQLite 被占用 / schema 版本不匹配 | 检查是否有其它进程写同一 db |

---

## 八、最小可运行示例（用于验收）

```python
# demos/demo_automl_hpo.py（目标形态）
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "code"))

import numpy as np
from eneuro.automl import Study

# 1) 纯合成目标：验证采样器本身（不依赖数据/GPU）
def sphere(trial):
    x = trial.suggest_float("x", -5, 5)
    y = trial.suggest_float("y", -5, 5)
    return -((x - 3) ** 2 + (y + 1) ** 2)      # 最优 = (3, -1)，值 = 0

for sampler in ("random", "tpe"):
    s = Study(name=f"sphere_{sampler}", sampler=sampler, direction="maximize",
              n_trials=40, seed=0, storage="memory://").optimize(sphere)
    best = s.best_trial()
    print(f"{sampler:7s} best={best.value:8.4f} params={best.params}")

# 2) 真实训练目标：见 05 文档 §2.6 objective_for_cnn
```

预期输出（目标）：`tpe` 的最优值明显优于 `random`（差距 > 0），且最优参数接近 `(3, -1)`。
