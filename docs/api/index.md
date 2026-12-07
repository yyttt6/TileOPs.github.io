# API Reference

Construct an operator from its public family module, then call it with tensors.
The family pages list operators from the Ascend release manifest and document their
constructor and forward call.

| Public module | Family |
| --- | --- |
| [`tileops.gemm`](linear-algebra.md) | GEMM |
| [`tileops.attention`](attention.md) | Attention |
| [`tileops.rope`](rope.md) | RoPE |
| [`tileops.linear_attention`](linear-attention.md) | Linear Attention |
| [`tileops.mamba`](mamba.md) | Mamba |
| [`tileops.sequence_modeling`](sequence-modeling.md) | Sequence Modeling |
| [`tileops.norm`](normalization.md) | Normalization |
| [`tileops.elementwise`](elementwise.md) | Elementwise |
| [`tileops.reduction`](reduction.md) | Reduction |
| [`tileops.convolution`](convolution.md) | Convolution |
| [`tileops.pool`](pool.md) | Pooling |
| [`tileops.fft`](fft.md) | FFT |
| [`tileops.quantization`](quantization.md) | Quantization |
| [`tileops.sampling`](sampling.md) | Sampling |
| [`tileops.moe`](moe.md) | MoE |
| [`tileops.indexing`](indexing.md) | Indexing |
| [`tileops.transform`](transform.md) | Transform |

See [Benchmarks](../benchmarks/index.md) for device times and baseline comparisons,
and [Trace](trace.md) for the timeline tracer.
