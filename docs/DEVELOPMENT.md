# FlashRAG SmartSSD 协作开发指南

这个仓库把 Jetson Orin Nano 的在线 BGE 编码、SmartSSD FPGA 上的 IVF-PQ 扫描、Host 端重排取文和 PipeRAG 的 Llama 生成串在一起。当前入口每个请求只检索一次，以 nprobe=128、Top-10 完整原文、贪心解码和最多 192 个新 token 为基准。定位硬件问题时可以只执行检索。

## 1. 端到端数据流

~~~mermaid
flowchart LR
  A["QReCC 改写问题或自定义文本"] --> B["Nano CPU · BGE 编码与归一化"]
  B --> C["Faiss IVF 路由 · 128 个分片"]
  C --> D["Host · 残差 LUT 与四级阈值"]
  D --> E{"板载 DDR 有分片？"}
  E -->|命中| G["FPGA · ADC 与阈值过滤"]
  E -->|缺失| F["NVMe 经 P2P 读入板载 DDR"]
  F --> G
  G --> H["Host · 等级裁剪、ADC 重排、查 ID"]
  H --> I["SQLite · Top-10 完整原文"]
  I --> J["Nano GPU · Llama prefill 与生成"]
~~~

| 阶段 | 当前实现 |
|---|---|
| 编码与路由 | Nano CPU 用 BGE-large-en-v1.5 编码，归一化后用 Faiss 粗量化器路由。实验索引是残差 L2 IVF-PQ64，1024 维、2,048 个分片、每行 64 字节 PQ 码。 |
| LUT 与阈值 | 每个探测分片构建残差 LUT。每片有最多 32 条位置固定的样本，由紧凑表提供。对样本按当前查询重算 ADC，将全查询样本的 1% 分位数乘以四个校准系数。所有批次共用该组阈值。 |
| P2P 与 FPGA | C++ XRT worker 在一个 P2P BO 内管理缓存和批缓冲。NVMe 缺失分片通过 `O_DIRECT` 填入 FPGA DDR，命中时复用板载地址。FPGA 以与 CPU 参考一致的 FP32 加法树评分，回传 32 位等级和位置。 |
| 重排与取文 | Host 选能凑足 10 条的最低等级前缀，保留整个边界等级，再重算 ADC。按 `(distance, faiss_rowid)` 排序，距离并列时查齐边界 ID。若有重复 ID 则逐级补足。SQLite 返回按最终排名排列的原文。 |
| 生成 | 复用 PipeRAG 的 Llama-3.2-3B-Instruct GPTQ INT4、tokenizer 和提示模板，完整原文进入 prefill。每个请求重新初始化 KV，生成到 EOS 或长度上限。 |

## 2. 仓库和运行依赖

克隆后可阅读源码与校准配置。实际运行还需要实验环境配置和本项目依赖的 PipeRAG 实现。当前已验证的设备环境是 Jetson Orin Nano、带 SmartSSD P2P 修复的 R3 ACS 启动项、XRT 2021.2 和对应位流。先按 [Quickstart](../QUICKSTART.md) 检查设备、挂载和 CUDA。

| 资源 | 准备位置或参数 |
|---|---|
| Python 和项目依赖 | `SMARTSSD_PROGRAMMES_DIR` 默认为 `$HOME/programmes`。在该目录准备组内 `qrecc-piperag` 和 `qrecc-ragperf`，以及它们使用的 BGE 检索辅助代码。`quickstart.sh` 使用 `qrecc-piperag/.venv-generation/bin/python` 和其中的 `gptq_matvec.so`。可从能正常运行原生 PipeRAG 的 Nano 环境配齐。 |
| 模型 | BGE 和 Llama 权重、配置及 tokenizer 按上述依赖项目的路径准备。启动器启用离线模式。 |
| XRT | 用 `SMARTSSD_XRT_SETUP` 指向 ARM64 XRT 的 `setup.sh`。默认设备 BDF 为 `0007:04:00.1`，设备不同可传 `--device`。 |
| FPGA 位流 | 从组内构建产物取得匹配的 `fpga_pq_filter.xclbin`，放入 `hls/build/`，或通过 `--xclbin` 指定。Host 编译由启动器调用 Make。重新构建位流见 [README](../README.md)。 |
| QReCC | 使用依赖项目识别的 `qrecc_train.json` 或 `qrecc_test.json`。可用 `--dataset-dir` 指定目录。标准测试读取 `Truth_rewrite`。 |
| 索引与原文 | 默认数据库位于 `/mnt/smartssd/qrecc-piperag/`，包含 `ready.json`、`index.faiss`、`inverted-lists.ivfdata`、`passages.sqlite3`。可通过 `--db-dir` 指定。 |
| PQ 导出 | 默认目录 `/mnt/smartssd/flashrag-design2-pq64/`，可用 `--data-dir` 指定。必须来自本次运行使用的 Faiss 索引，导出元数据中的 `source_index` 要能解析到该索引。`tools/export_shards.py` 生成分片和紧凑样本表，旧导出用 `tools/pq_samples.py` 补建。 |
| 阈值与回归向量 | 在线默认使用 [现有四级阈值](../config/qrecc-thresholds.json)。自行校准的 JSON 通过 `--calibration` 传入。预编码 `.npy` 向量由组内提供，用于独立 FPGA 验证。 |

运行日志、原始实验表、数据集、索引、模型权重、SDK 和编译产物放在环境中，通过组内渠道共享。GitHub 源码提交包含可用于默认运行的阈值系数。

## 3. 从哪里改

| 开发任务 | 入口 |
|---|---|
| 启动入口、请求调度、检索接口、产物记录 | [quickstart.sh](../quickstart.sh)、[rag/run.py](../rag/run.py)。`lookup_resources` 加载模型、索引和 worker，返回一次 lookup。生成仍调用 PipeRAG 的同步单次检索入口。 |
| Python 查询准备、worker 协议、现场对照 | [host/qrecc_fpga.py](../host/qrecc_fpga.py)。`prepare` 构建 LUT 与阈值，`scan` 负责分批请求和汇总，`--verify` 使用 CPU 参考逐候选校验。 |
| 板载 DDR、P2P 和故障恢复 | [host/fpga_query_worker.cpp](../host/fpga_query_worker.cpp)。worker 在模型调用之间复用，进程退出释放缓存。默认缓存 512 MiB，可用 `--ddr-cache-mib 0` 对照。 |
| Top-10、并列和重复 ID | [rag/retrievers.py](../rag/retrievers.py)。涉及裁剪语义时，同时校对候选级别、距离和按 ID 排序的最终证据。 |
| FPGA 内核、公用 ABI 和 CPU 参考 | [hls/pq_filter.cpp](../hls/pq_filter.cpp)、[common/pq_abi.hpp](../common/pq_abi.hpp)、[ref/pq_reference.cpp](../ref/pq_reference.cpp)、[hls/test_pq_filter.cpp](../hls/test_pq_filter.cpp)。更改位宽、比较条件或浮点归约时这几处需要一起检查。 |
| 导出、校准和性能检查 | [tools/export_shards.py](../tools/export_shards.py)、[tools/pq_samples.py](../tools/pq_samples.py)、[bench/calibrate_thresholds.py](../bench/calibrate_thresholds.py)、[tools/check_baseline.py](../tools/check_baseline.py)、[tools/profile_ttft.py](../tools/profile_ttft.py)。 |

### 接口和恢复约定

- Host worker 当前握手为 `FRPQDDR2`。更改批头、结果头或统计字段时，同步更新 C++ 和 Python，并重新编译 **Host worker**。FPGA ABI 单独由 `common/pq_abi.hpp` 定义。32 位候选含高 2 位等级、11 位分片 ID、19 位片内行号。分片按 4 KiB 对齐，每条 PQ 码为 64 字节。
- 默认每批最多扫描 32 MiB。板载缓存的空间与批大小分开计算。一个批次的命中项在计算结束前固定在 DDR，缺失项可以按最近访问淘汰或读入临时区。
- 发现结果头、候选记录或描述符异常时，worker 先重新同步回读，再按需失效后经临时缓冲重新读取并执行。仍无法使用结果时，Python 复用同批 LUT 和阈值走 CPU 参考，继续合并该请求的其他批次。定位问题时查看 `stderr.log`、`summary.json` 的 `fpga_recovery` 和逐批 `recovered_batches`。启用 `SMARTSSD_VERIFY_TRANSFERS=1` 会增加诊断开销。
- `scanned_pq_bytes` 是对齐后的逻辑扫描量，`p2p_bytes` 是实际传输量，含恢复重读。核对缓存命中时用 `scanned_pq_bytes - (p2p_bytes - recovery_p2p_bytes)` 与 `ddr_hit_bytes` 比较。全命中请求可以完全没有 NVMe P2P 读盘，仍会执行 FPGA 扫描。

## 4. 小规模验收

在具备依赖的 Nano 上，从仓库根目录运行下面的指令。每个结果目录须是新路径。先验证两条检索，再运行一条完整生成。

~~~bash
bash quickstart.sh --retrieval-only --limit 2 --output-dir runs/smoke-cache
bash quickstart.sh --retrieval-only --limit 2 --ddr-cache-mib 0 --output-dir runs/smoke-no-cache
bash quickstart.sh --limit 1 --output-dir runs/smoke-generate
python3 tools/check_baseline.py runs/smoke-generate
~~~

- 检索改动至少比较同一查询的 Top-10 ID、顺序与距离。采样改动额外核对四级 FP32 阈值和候选。如果更改 FPGA 内核，用 [README 的独立验证命令](../README.md#用真实-qrecc-查询验证-fpga) 对一个或少量已知向量运行 `--verify`。
- 缓存改动在同一 worker 内检查冷启动与后续请求，并与关闭缓存的结果配对。按请求记录 P2P 时间、传输量、缓存命中、淘汰、重试和 CPU 回退。每轮启动后都是新的缓存。
- 生成改动对相同证据先比较 `prompt_ids_sha256`、首 token 与停止原因，再解释 TTFT 变化。TTFT 从生成入口开始计时，包括编码、检索与 prefill。分别报告向量检索和 TTFT。避免将不同预热、输入长度或 KV 设置下的结果直接合并。
- 推送改动时在 PR 中附上运行命令、配置、样本数、Top-10 对照和失败情况。附必要的汇总指标即可，原始请求日志保留在自己的实验目录。

当前默认路径已经实现紧凑采样、等级裁剪、延迟 ID 映射、DDR 缓存和逐批恢复。P2P 双缓冲、FPGA 流式 Top-K、异步调度及 KV 筛选是后续方向。讨论设计时可参阅 [原始基线方案](../SmartSSD_RAG_Baseline_Plan.md) 和 [检索优化设计](../SmartSSD_Retrieval_Optimization_Plan.md)，当前默认参数以代码和本指南为准。
