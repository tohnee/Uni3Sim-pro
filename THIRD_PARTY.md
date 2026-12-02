# 第三方代码、基准和资料来源

| 部件 | 固定来源与随包内容 | 许可与用途 |
|---|---|---|
| vLLM | 0.11.0 提交 `b8b302cde434df8c9289a2b465406b47ebab1c2d`。[官方发行](https://pypi.org/project/vllm/0.11.0/#files) · [源码树](https://github.com/vllm-project/vllm/tree/b8b302cde434df8c9289a2b465406b47ebab1c2d) | 随包保存 PyPI sdist 原件（含 LICENSE 和依赖声明）以及 Linux wheel 相对 sdist 的 6 份 Python 源文件。整 wheel、945 份 Python 文件、27 个调度控制面及 13 个采集文件的验核记录见 [wheel audit](evidence/calibration/wheel-audit.json)。集群安装时由 pip 校验官方 wheel，Qwen 权重由用户所在集群获取。 |
| Uni³Sim | 提交 `ec4c797f3009f918b21df66555118e39430b8e46` 的浅层源码包和 Git LFS 有效载荷。[上游树](https://github.com/thu-nics/uni3sim/tree/ec4c797f3009f918b21df66555118e39430b8e46) | [上游 Apache 2.0](sources/licenses/Uni3Sim-LICENSE)。树内各第三方子目录保留自己的声明。研究补丁单列在 [patches](patches)。 |
| ProtoBridge | 上游 gitlink `408d4703a86535dc6d2242a88fa64036b6ea92bd` 的浅层源码包。[固定子模块](https://github.com/Hazuyuki/ProtoBridge/tree/408d4703a86535dc6d2242a88fa64036b6ea92bd) | [项目许可说明](sources/licenses/ProtoBridge-LICENSE)写明大部分为 GPLv2-only。不同文件按自己的声明；附[组件许可](sources/licenses/ProtoBridge-components)。 |
| InferenceX | 提交 `d17e64670ea106a198b2e821ccf63bc4fc5505da`。差分测试保留 BenchmarkMetrics 与 calculate_metrics 的原始定义，外层仅保留运行所需的导入、常量及引用。[固定统计代码](https://github.com/SemiAnalysisAI/InferenceX/blob/d17e64670ea106a198b2e821ccf63bc4fc5505da/inferencex-e2e/infx/bench_serving/benchmark_serving.py) | [上游 Apache 2.0](sources/reference-scorers/InferenceX-LICENSE)。API 数据按记录日期保存在 [research/inferencex-api](research/inferencex-api)，对应结果 ID、时间、请求 URL 与运行仓库见 [CSV](research/基准证据/InferenceX-16.csv)。 |
| MLCommons Inference LoadGen | 提交 `3fbc329939999c13d0a7b5e67fb2092287e06047`，随包 [C++ 源码子集](sources/reference-scorers/loadgen)。[上游 LoadGen](https://github.com/mlcommons/inference/tree/3fbc329939999c13d0a7b5e67fb2092287e06047/loadgen) | [上游 Apache 2.0](sources/reference-scorers/loadgen/LICENSE.md)。用于回调与分数计算对照。三个既有提交的摘要来自 [MLPerf v6.1](https://github.com/mlcommons/inference_results_v6.1/tree/6623c6c8bac460c46a8768ac261bc0889c9c7f13)，每份日志的路径见 [CSV](research/基准证据/MLPerf-v6.1-3.csv)。 |
| HBFrame 官网案例 | [官网仓库固定的数据文件](https://github.com/thu-nics/uni3sim-website/blob/91c3ed45a53d2e4d23cab2de24f2814977adc187/data/hbframe-tier.js) 及其指向的案例。摘录的原始 ps、路径、配置散列见 [研究证据](evidence/hbframe-upstream.json)。 | 作者的仿真结果。工程设备模型依据公开协议独立实现，见[依据和参数边界](docs/存储模型.md)。 |
| NumPy、PyYAML、python-zstandard | CPython 3.11 的官方 PyPI wheel，版本列在 [requirements.txt](requirements.txt)，本地包见 [wheels](wheels)。 | 每份 wheel 内自带项目及其打包组件的许可证，详见相应 dist-info 目录。 |
| 用户研究资料 | 既有调研压缩包的原文及图件，还有给定目录下的 15 个 PDF；散列见[论文清单](research/papers.json)。 | 保留原作者、出版方与原文件中的声明。研究副本和第三方材料各自的使用及再分发条件仍由原权利人决定。 |

本工程把来源、仿真产生的数据、公共测量与开发测试放在各自目录，方便在研究记录中注明出处。Git 提交与源码包 SHA-256 见[锁文件](sources/lock.json)。
