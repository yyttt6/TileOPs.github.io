# 在 Ascend 950 上新增算子

向 [yyttt6/TileOPs 的 ascend950-v0.1.0 分支][branch] 提 PR。第一次开发可以沿着 `FFTC2CFwdOp` 看一遍：它的公开 API、NPU kernel、测试和 nightly 用例都已接通。下文的命令从 TileOPs 源码仓库根目录运行，文末列出提交时需要的证据。

```bash
git clone --branch ascend950-v0.1.0 https://github.com/yyttt6/TileOPs.git
cd TileOPs
git switch -c feat/ascend/my-op
```

先在 `src/tileops/manifest/spec/` 搜算子类名。如果已有同语义的条目和公开类，只需为它补 Ascend 实现，复用原有合同和 case，并检查它们在 NPU 上是否可运行。如果是全新算子，从第一步开始。设备测试使用项目的 Ascend 950 环境，Python、torch-npu、TileLang、CANN 编译器和运行时版本见[工具链说明][toolchain]。

## 1. 定义算子的输入、输出和工作负载

打开同族的 `src/tileops/manifest/spec/<family>.yaml`，用公开类名做新条目的顶层键，例如 `MyFwdOp`。对照 [FFT 的完整 YAML][spec] 填写：

| 字段 | 要写清的问题 |
| --- | --- |
| `family`、`status` | 用户从哪个 family 导入？仅有规格时用 `spec-only`，实现交付时改成 `implemented` 并重新校验。 |
| `ref_api` 或 `composition` | 哪个参考函数或组合定义了正确结果？ |
| `signature` | 输入输出名、dtype、shape、参数默认值、可选输入、合法形状和可变输入的约定是什么？ |
| `workloads` | 哪些形状、dtype 和参数组合需要逐个跑？覆盖实际使用的分支，例如可选输入有值和缺省两种情况。 |
| `roofline` | 每次调用的运算量或访存量如何计算？复用合适的同族公式，必要时补公式。 |

## 2. 接通公开 API 和 Ascend kernel {#op-class}

在 `src/tileops/_ops/` 下同族模块实现 Op，在 `src/tileops/<family>.py` 导入它并加入 `__all__`。使用者应能写出 `from tileops.<family> import MyFwdOp`。FFT 的 `forward` 按接口名调用 `self.kernel_for(...)`，把当前 shape、dtype、device 传给相应实现。参见 [Op 本体][op]和[公开导出][public]。

独立 NPU kernel 放在 `src/tileops/_kernels/ascend/<family>/`。实现 Op 所声明的 kernel 接口，用 manifest 中的名字注册，并沿 family 的 `__init__.py` 导入实现模块，使加载 Ascend 后端时能执行注册。FFT 的实际注册代码如下。[完整 kernel][kernel]

```python
register_kernel_type("FFTC2CFwdOp", "ascend", AscendFFTC2CKernel)
```

如果新 Op 完全由已有 Op 组合实现，可照同族组合类声明 `delegate_types`。所有依赖都能在 Ascend 上运行后，nightly 会将该组合纳入覆盖。新增整个 family 时，还要接入 `src/tileops/__init__.py` 的公开 family 列表，以及 Ascend 包的导入入口。给新 family 的一个 smoke 用例加上 `pytest.mark.packaging(family="<family>")`，使安装包覆盖检查能收集到它。[Nightly 覆盖规则][coverage]

## 3. 让 nightly 能为这个算子生成输入

1. 在 `workloads/<family>` 对应的模块中实现或复用 workload，用 `gen_inputs()` 生成指定设备上的输入，用 `ref_program()` 算参考值，按数值合同配置校验。参考实现要独立于待测 kernel。[FFT workload][workload]
2. 在 `benchmarks/_cases/<family>.py` 的 `ENTRIES` 中加入算子名和 case 工厂。工厂将一条 manifest 调用里的 shape、dtype、参数转换成 workload。只有新建 case family 模块时，才需将它加入 `benchmarks/_cases/__init__.py` 的 `_FAMILIES`。[FFT case 工厂][factory] · [注册表][registry]
3. 在 `tests/ops/` 补正确性测试，包含小规模 smoke、边界和实际分支。在 `benchmarks/ops/` 用 `bench.cases(MyFwdOp)` 枚举合同里的调用，将同输入下可比较的实现交给 benchmark。Ascend 正式计时走下文的设备 CI。[FFT 测试][test] · [FFT benchmark][bench]

## 4. 在提 PR 前检查收录

下面以现有 FFT 为例。换成自己的算子类名和测试文件名。在已按上述工具链装好依赖的环境中，先运行 `python -m pip install --no-deps -e .`，让当前 checkout 声明的 Ascend 后端入口可被发现。共享 NPU 主机上，每条可能初始化设备的命令都从 `npu-guard run` 启动，包含 Python 导入阶段。没有该主机访问权限时，可运行 CPU 检查，并在 PR 中提供算子名和提交 SHA，请维护者触发设备验证。

```bash
OP=FFTC2CFwdOp
TEST=tests/ops/test_fft.py
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python scripts/validate_manifest.py --check-op "$OP"

npu-guard run --owner "$USER/$OP-test" --wait 600 --timeout 1200 -- \
  python -m pytest -q --tileops-device=npu "$TEST"

OUT=$(mktemp -d)
npu-guard run --owner "$USER/$OP-list" --wait 600 --timeout 300 -- \
  python scripts/ci/nightly_device.py --source "$PWD" --op __list__ --output "$OUT/list.json"
jq -e --arg op "$OP" '(.operators | index($op)) != null and
  (.unmapped_registrations | length) == 0 and (.cases[$op] | length) > 0' "$OUT/list.json"
jq -r --arg op "$OP" '.cases[$op][]' "$OUT/list.json"
```

预期结果是 manifest 校验和 NPU 测试通过，`jq -e` 返回 `true`。逐项核对最后打印的 case ID 是否覆盖第一步约定的形状、dtype 和模式。若列表缺 Op，先查公开导出、注册名称和模块导入；若报 `no benchmark case factory`，回到第三步检查 `ENTRIES`。收录由代码发现，无需手填算子总数。[设备枚举入口][nightly]

## 5. 提 PR 并完成性能验收

PR 目标分支选 `ascend950-v0.1.0`，写明算子名、合同、case 数及验证命令。查看 **Ascend 950** 工作流的算子选择产物，确认选中了新 Op。需要手动复验时，请维护者从该分支运行工作流，选 `performance`，将 `revision` 填成待审提交的完整 SHA，`operators` 填 manifest 类名。[CI 工作流][ci]

- **正确性**：附设备 run 链接，确认实际受测源码对应当前 PR，全部 manifest case 都通过，guard 有效，测量期间源码一致。
- **性能**：每个 case 使用相同输入、dtype、参数、数学语义和计时范围的合格 baseline。记录 TileOPs 耗时、最快合格 baseline 耗时，以及两者之比（baseline 耗时 ÷ TileOPs 耗时）。Reviewer 按每个 case ≥ 0.8× 验收；在 PR 里列出最小比值和对应 case。
- **缺 baseline 时**：列出缺对照的 case ID、输入合同及候选参考库，交给 baseline 维护者补测或核实已有记录的精确匹配。确认 PR CI 固定的 baseline 快照已包含合格记录，再复验。正确性用的参考输出只能证明数值结果，性能比较需要对应实现的真实计时。[CI 比对逻辑][performance]
- **自己补对照。** [提交 Ascend 性能 baseline](adding-ascend-baseline.md) 列出了实现、测量、回放和提交步骤。

合并后，等包含该提交的全量 nightly 完成并发布，即可在[性能页面](benchmarks/index.md)按 family 查到结果。查阅页面时，核对该轮的测量源码和 run。

[branch]: https://github.com/yyttt6/TileOPs/tree/ascend950-v0.1.0
[toolchain]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/docs/ascend950/toolchain.md
[spec]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/src/tileops/manifest/spec/fft.yaml
[op]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/src/tileops/_ops/fft.py
[public]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/src/tileops/fft.py
[kernel]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/src/tileops/_kernels/ascend/fft/c2c.py
[coverage]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/benchmarks/ascend/coverage.py
[workload]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/workloads/fft.py
[factory]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/benchmarks/_cases/fft.py
[registry]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/benchmarks/_cases/__init__.py
[test]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/tests/ops/test_fft.py
[bench]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/benchmarks/ops/bench_fft.py
[nightly]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/scripts/ci/nightly_device.py
[ci]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/.github/workflows/ascend950.yml
[performance]: https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/scripts/ci/pr_performance.py
