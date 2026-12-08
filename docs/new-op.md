# Adding an operator on Ascend 950

Open your PR against [yyttt6/TileOPs on ascend950-v0.1.0][branch]. To see one operator end to end, follow `FFTC2CFwdOp` from its public import to its NPU kernel and nightly cases. Run the commands below from the TileOPs source checkout. The final section lists the evidence to attach to your PR.

```bash
git clone --branch ascend950-v0.1.0 https://github.com/yyttt6/TileOPs.git
cd TileOPs
git switch -c feat/ascend/my-op
```

First search for the class name in `src/tileops/manifest/spec/`. If an entry and public class already provide these semantics, add the Ascend implementation, reuse the contract and cases, and check that they run on NPU. For a new public operator, start at step 1. Use the project’s Ascend 950 environment for device checks. The [toolchain profile][toolchain] lists compatible Python, torch-npu, TileLang, CANN compiler and runtime versions.

## 1. Define the contract and workloads

Add an entry keyed by the public class name, such as `MyFwdOp`, in the appropriate `src/tileops/manifest/spec/<family>.yaml`. The [FFT spec][spec] is a complete example.

| Field | What to specify |
| --- | --- |
| `family`, `status` | Which family exports the op? Use `spec-only` while drafting the contract. Set `implemented` and rerun validation when you deliver the implementation. |
| `ref_api` or `composition` | Which reference function or composition defines the expected result? |
| `signature` | Give input and output names, dtypes, shapes, parameter defaults, optional inputs, shape constraints and mutation semantics. |
| `workloads` | Which shapes, dtypes and parameter combinations must be measured individually? Include meaningful branches such as the presence and absence of an optional input. |
| `roofline` | How many operations or bytes does one call require? Reuse a suitable family formula or supply one. |

## 2. Connect the public API and Ascend kernel {#op-class}

Implement the Op in its family module under `src/tileops/_ops/`. Import it in `src/tileops/<family>.py` and include it in `__all__` so users can write `from tileops.<family> import MyFwdOp`. FFT’s `forward` calls `self.kernel_for(...)` with the interface name and supplies the shape, dtype and device for the call. See the [Op class][op] and [public export][public].

For a dedicated NPU kernel, implement the declared interface under `src/tileops/_kernels/ascend/<family>/`, register it under the manifest name, and import its module through the family’s `__init__.py` so registration runs when the Ascend backend loads. FFT uses this registration. [Kernel source][kernel]

```python
register_kernel_type("FFTC2CFwdOp", "ascend", AscendFFTC2CKernel)
```

For an op composed entirely of existing ops, follow a composite in the same family and declare its `delegate_types`. Nightly discovers the composite once all its delegates have Ascend support. For a new family, also add its public module to `src/tileops/__init__.py` and wire its kernels into the Ascend package imports. Mark a smoke case in the new family with `pytest.mark.packaging(family="<family>")` so the wheel coverage check can collect it. [Nightly coverage rules][coverage]

## 3. Give nightly a runnable case for each manifest call

1. Implement or reuse a workload in the appropriate module under `workloads/`. Generate inputs on the selected device in `gen_inputs()`, compute an independent reference in `ref_program()`, and define verification for the numerical contract. [FFT workload][workload]
2. Add the op name and its case factory to `ENTRIES` in `benchmarks/_cases/<family>.py`. The factory turns a manifest call’s shapes, dtypes and parameters into that workload. When adding a new case family module, include it in `_FAMILIES` in `benchmarks/_cases/__init__.py`. [FFT case factory][factory] · [Registry][registry]
3. Add correctness tests under `tests/ops/` for smoke inputs, boundaries and the branches you support. Under `benchmarks/ops/`, enumerate the contract with `bench.cases(MyFwdOp)` and compare implementations on equivalent inputs. The device CI below supplies the official Ascend timings. [FFT tests][test] · [FFT benchmark][bench]

## 4. Check discovery before opening the PR

These commands use FFT as a working example. Substitute your class name and test file. In an environment with the toolchain dependencies installed, run `python -m pip install --no-deps -e .` to make this checkout’s Ascend backend entry point discoverable. On the shared NPU host, start every device-capable command under `npu-guard run`, including Python imports. Contributors without access to the host can run CPU checks and give a maintainer the operator name and commit SHA for device verification.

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

Expect the manifest check and NPU tests to pass and `jq -e` to print `true`. Compare the printed case IDs with the shapes, dtypes and modes you declared in step 1. If the op is missing, check the public export, registration name and module imports. For `no benchmark case factory`, check `ENTRIES` in step 3. Operator totals come from discovery. [Device discovery entry point][nightly]

## 5. Open the PR and verify performance

Target `ascend950-v0.1.0`. Include the operator name, its contract, the case count and the commands you ran. Check that the **Ascend 950** workflow’s selection artifact includes the operator. For a manual performance run, ask a maintainer to dispatch the workflow on that branch in `performance` mode with the exact commit SHA in `revision` and the manifest class name in `operators`. [CI workflow][ci]

- **Correctness.** Link the device run. Verify that the measured source corresponds to the current PR, every manifest case passed, the guard was valid and the source stayed unchanged during measurement.
- **Performance.** For every case, compare qualifying baselines with the same inputs, dtypes, parameters, mathematical semantics and timed scope. Report TileOPs latency, the fastest qualifying baseline latency and their ratio (baseline time divided by TileOPs time). Review requires at least 0.8× on every case. Include the lowest ratio and its case ID in the PR.
- **Missing baseline.** List affected case IDs, input contracts and candidate reference libraries. Ask the baseline maintainer to measure them or verify an exact match to existing records. Rerun once the qualified records are in the snapshot pinned by PR CI. Reference outputs verify numerics. A performance comparison needs measured latency for the corresponding implementation. [CI comparison logic][performance]
- **Contribute a missing comparator.** Follow [the Ascend baseline guide](adding-ascend-baseline.md) to implement, measure and submit it yourself.

After merge, the [benchmarks page](benchmarks/index.md) shows the result by family once a full nightly containing your commit has been measured and published. Check the measurement revision and run on the page.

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
