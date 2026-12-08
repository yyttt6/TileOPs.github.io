# 提交 Ascend 950 性能 baseline

算子作者可以自己补对照。准备**算子 PR**和**baseline PR**，在两边贴上对方链接，并注明实际测量的 TileOPs commit。仓库中的[完整操作指南](https://github.com/yyttt6/TileOPs/blob/ascend950-v0.1.0/docs/ascend950/adding-a-baseline.md)提供列出用例、测量单个 case 和回放原始窗口的命令。

1. **找出缺口。** 在算子 PR 的提交上用 `benchmarks.api.cases(op)` 列出 ID 和参数，对照[当前性能数据](benchmarks/current-results.json)。每条记录对应一个库、一个算子、一个 case，匹配时核对输入和输出、dtype、布局、mask、缩放和融合范围。
2. **实现对照。** 在 [baseline 仓库](https://github.com/yyttt6/tileops-ascend-baselines)提交适配器并锁定依赖版本。可从[已有的逐项测量脚本](https://github.com/yyttt6/tileops-ascend-baselines/blob/0eede2e3/catalog/upstream12-20261125/measure_release_case.py)开始。正确性 oracle 可在 CPU 上计算；性能对手要在设备上完成相同工作。QSA 和独立 K/V DSA 的索引转换、元数据、必要的 padding 和输出整理都要包含在计时边界内。
3. **测量并回放。** 使用二号机规范环境（物理 32 Cube / 64 Vector），在一次前台 `npu-guard run` 中验证完整输出，做 3 次预热、15 次设备采样，每次 flush 1 GiB。保留 guard 回执、原始 profile 和逐次耗时。先验证一项，再覆盖其余 manifest case。若暂时无法使用设备，可先提草稿，提供能运行的适配器和 case 清单。
4. **交付并核对。** baseline PR 附库与二进制来源、完整合同、seed、正确性、guard 和可下载的原始窗口；可参考[已合入的证据 PR](https://github.com/yyttt6/tileops-ascend-baselines/pull/2)。维护者复核后发布基线快照及 release 索引，并更新 PR CI 的固定版本。验收时核对 CI 与网页的 measurement ID 和设备耗时；逐 case 计算最快合格 baseline 时间 ÷ TileOPs 时间，门槛为 0.8×。

新名字是否纳入公开算子清单需另行确认。baseline 草稿、待测用例和已在网页发布的记录分别标明状态。
