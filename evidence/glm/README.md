# GLM 发布证据

2026-12-03，在 macOS arm64 执行。H20、H100 的 NVIDIA GPU 测量数均为零。完整 ZIP 的旁置 validation.json 另行记录全新解压、离线编译 C++、完整测试和字节一致的重新打包。

| 文件 | 来源和解释 |
|---|---|
| [完整请求和固定批次](arrivals-and-batches.json)、[TP4](tp4.json)、[TP8](tp8.json) | 可确定性复算的 CPU 场景。2 个请求，共 5 个输出 token。固定 6 步，自由 3 步，首处分歧为 batch 0。报告内逐步分解计算、存储及通信。两份报告的 workload、日程和分母可核查 |
| [Gloo 四进程](gloo4.json)、[Gloo 八进程](gloo8.json) | 实际本机 PyTorch 进程执行缩小张量的算子片段、检查数值并用 Gloo 通信。保留每个 rank 的结构，CUDA 样本为空。解释器路径在发布副本统一写为 $GLM_PYTHON |
| [HTTP 观察与控制会话](session-transport.json)、[观察组原始记录](loopback-observed)、[控制组原始记录](loopback-control) | 一个真实的本地 HTTP 服务模拟 vLLM SSE 与调度日志，3 请求、28 个输出 token。客户端接收、join、固定与自由回放走正常入口。每次运行的时戳和分批受主机调度影响。记录中的耗时仅用于核对传输与归因流程 |
| [TDD 红绿日志](../tdd) | 文件名以 glm- 开头，涵盖配置与算子、路由、调度、客户端、集群启动与发布验收。Torch 的物理设备检查与合成设备测试分开记录 |
