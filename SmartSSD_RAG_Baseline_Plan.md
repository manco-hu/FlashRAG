# SmartSSD 单次检索 RAG 基线搭建方案

版本 v1 · 2026-12-17 · 目标设备 Jetson Orin Nano + SmartSSD

## 1. 首版交付边界

从一条真实问题文本出发，在 Nano 上完成在线编码、SmartSSD 候选过滤、Host 排序、原文读取和 Llama 生成。交付一个可以重复运行、逐阶段核对、在相同实验条件下替换检索方法的串行基线。每个请求只执行一次逻辑检索。一个检索内部允许多次 FPGA 批提交。生成阶段只消费已确定的证据，不设置周期检索开关。

用户已确定主配置为 **候选 ADC 重算排序、nprobe=128、Top-10 完整 passage、单次检索**。全精度精排作为可替换的排序实现。编码与检索异步、KV 筛选均处于设计待定状态。首版只提供边界、日志和对照能力。

下图中每个箭头都代表前一阶段完成后才交付结果。首版同时只处理一个请求，CPU、FPGA 与 GPU 之间的执行顺序可由日志复原。

```mermaid
flowchart TD
    A[QReCC Truth_rewrite 或自定义文本] --> B[CPU 在线 BGE 编码与归一化]
    B --> C[Faiss 路由 128 个分片]
    C --> D[逐分片残差 LUT 和查询级四级阈值]
    D --> E[SmartSSD NVMe 经 P2P 读入 FPGA DDR]
    E --> F[FPGA 过滤并回传等级和位置]
    F --> G[CPU 仅对候选重算 ADC 并按行号去重]
    G --> H[全局 Top-10 与 SQLite 原文]
    H --> I[PipeRAG 原模板与 Llama prefill]
    I --> J[贪心解码到 EOS 或 192 tokens]
    J --> K[答案、证据、逐阶段时间与资源记录]
```

### 已有实测与尚待验收的边界

| 证据 | 可用结论 | 后续验证 |
|---|---|---|
| 已有 100 条向量回归，查询数组第 24–123 行，行号从 0 开始 | FPGA 与 CPU 过滤输出逐条一致，121,601 条候选行号均通过 Faiss ID 核验。候选生成 P50 为 322.45 ms，P95 为 463.47 ms | 计时止于行号映射，正式实验需加入在线编码、候选排序、取文和生成 |
| 该数组的生成代码和来源清单按 train 后接 test 排列，train 63,501 条，test 16,451 条 | 原 24 条校准和 100 条回归均在 train 段。原先的 100% ADC 覆盖率只描述这批回归向量 | 正式 test 直接读取原始文本，以 split、会话号、轮次和文本哈希建立清单 |
| 第 24 行只读抽查 | 104 条候选的重算等级均正确。ADC Top-10 与相同索引 Faiss 的顺序一致，10 条 SQLite 原文均非空 | 其余查询和在线 BGE 路径仍需独立比对 |
| Nano 已有 PipeRAG 生成环境和 SmartSSD 位流 | 可以复用原解码器和 XRT worker | BGE、LLM 和 FPGA 资源同时常驻时的内存峰值、稳定性与端到端性能尚待实测 |

## 2. 统一输入、模型与环境

以 Nano 的 `/home/nano/programmes` 为下表相对路径根目录。现有工程作为只读依赖，新代码放在 `FlashRAG/smartssd-design2` 中。数据、模型和索引复用原产物。

| 组件 | 来源与调用方式 |
|---|---|
| 问题和标注 | `Datasets/qrecc/qrecc_{train,test}.json`，复用 `qrecc-diskann/qrecc.py::load_turns`。使用 `Truth_rewrite` 作为检索和生成的同一问题，保存原始顺序。评估器单独读取 `Truth_passages`、`Truth_answer` |
| 查询编码 | `qrecc-ragperf/retrieval-common/retrieval.py` 中的 `load_encoder("cpu")`、`prepare` 与线程设置。复用 `qrecc-diskann/search.py::TextEncoder` 的查询指令、512 token 上限、CLS 和归一化。模型为 `BAAI/bge-large-en-v1.5`，revision 为 `d4aa6901d3a41ba39fb536a557fa166f842b0e09` |
| 共享索引 | `/mnt/smartssd/qrecc-piperag/{ready.json,index.faiss,inverted-lists.ivfdata}`。54,573,064 行、1024 维、HNSW32 粗量化、2,048 簇、残差 L2、PQ64×8 bit。保持同一索引、线程数、粗量化器参数和数据版本 |
| FPGA 输入 | `/mnt/smartssd/flashrag-design2-pq64/` 下的 `shard_meta.json`、`centroids.f32`、`codebooks.f32`、`pq_codes.bin`、`id_map.bin` |
| FPGA 运行时 | `host/qrecc_fpga.py`、`host/fpga_query_worker.cpp`、`ref/libpq_reference.so`、`hls/build/fpga_pq_filter.xclbin`。当前设备 `0007:04:00.1`，已验证位流 SHA-256 为 `2021a208cb8f543c0190a171678e5aee352b8d0d9721816314c2d7198c5ac5af` |
| 阈值 | `logs/qrecc-cpu-baseline-20261216-184547.json`，复用 `load_calibration` 兼容 Faiss 附加输出。取 `thresholds.sample.calibrated_threshold_multipliers`，记录文件哈希。阈值参数与旧文件中的查询路径解耦 |
| 原文 | `/mnt/smartssd/qrecc-piperag/passages.sqlite3`，复用 `catalog(path, readonly=True)` 和 `fetch_passages(db, neighbors)`，传入按距离排序的行号和距离 |
| 生成 | `models/Llama-3.2-3B-Instruct-GPTQ-INT4`，直接使用 `qrecc-piperag/gptq_llama.py::Decoder`、原 tokenizer 和 `qrecc-piperag/.venv-generation/gptq_matvec.so`。保留同一 CUDA 实现、量化参数和 SDPA |
| 运行环境 | 主进程首选 `qrecc-piperag/.venv-generation/bin/python`，已核对 Python 3.10、Torch 2.8.0、Transformers 4.51.3、Faiss 1.13.2、NumPy 1.26.4。原 FPGA 查询测试用另一套 Python 3.11 环境。先做跨环境 ADC 和查询数值回归 |

启动脚本按 `qrecc-piperag/run.sh generate` 设置离线模型环境和模块搜索路径，并加载 Nano 的 XRT SDK 环境。以限定模块路径或适配器隔离 `backend`、`pipeline`、`shared` 等同名导入，记录实际导入文件。采用一个 Python 主进程和一个常驻 C++ XRT 子进程。CPU 对照运行时不占用 FPGA worker。不同方法分进程运行，避免模型和缓存交叉驻留。

## 3. 一条请求如何执行

### 3.1 输入与编码

1. 数据集模式按清单取一个 turn，自定义文本模式接受单条非空问题。请求只携带标识、文本和到达时间。评测标签留在独立表中。
2. 使用 PipeRAG 同一 BGE 前缀和文本预处理，执行 `encoder.encode([text])[0]` 和 `prepare(raw)`，校验输出为连续、有限、长度 1024 的单位范数 FP32 向量。BGE 和 Faiss 各显式设为 2 线程，记录实际生效配置。
3. 正式端到端运行逐请求在线编码。历史 `.npy` 仅用于独立回归与定位，编码时间缺失的运行标记为向量回放。选择 `Truth_rewrite` 意味着测量从现成改写问题开始，结果中注明这个前提。

### 3.2 SmartSSD 候选生成

将 `host/qrecc_fpga.py` 里的资源初始化、单请求扫描和关闭提取为可复用会话，旧命令行入口调用同一会话。保留 `--verify` 和小批次诊断能力。正式流程直接传内存向量，避免每条请求启动进程或经 JSONL 交换数据。

1. 打开只读 Faiss 量化器，核验 `ready.json`、导出布局、维度、分片行数和 ID 文件边界。参考 PipeRAG `backend.read_mmap` 跳过大预计算表，并对照既有路由和候选输出。
2. 一次路由 128 个簇，记录非空簇及实际粗搜参数。每个非空分片按 `residual_lut(q, centroid, books)` 生成 FP32 查表数据。每片最多均匀取 32 条，用现有 CPU 归约树计分。合并采样分数后取 1% 分位数，乘以校准文件中的四个系数。一次查询的全部批次共享同一组严格递增阈值。
3. 复用 32 MiB P2P 输入缓冲区，按导出分片的 4 KiB 对齐长度打包。优先沿用 `batches` 和 `run_batch`。每批提交分片描述符、LUT 和阈值，使用 `O_DIRECT` 读入 FPGA DDR，再执行过滤和回读。记录逻辑检索次数为 1，另记实际批数和 P2P 字节数。
4. 解析 32 位记录，取高 2 位等级、11 位分片号和低 19 位片内行号。校验该记录属于所提交批次、行号有效、状态正常且 `written == matched`。保留候选位置到重排结束。在线测量关闭全量 CPU 验证，专用正确性运行才打开。

### 3.3 从 FPGA 候选得到 Top-10

FPGA 返回的是距离区间。同一等级的多条候选缺少精确的 ADC 顺序。主基线对全部返回候选重算 ADC，避免按回传顺序截断。

| 步骤 | 实现约定 |
|---|---|
| 取码 | 按分片分组，使用 `code_offset + row × 64` 定位 64 字节 PQ 码。按页聚合或按行号递增 gather，保留位置映射。使用只读文件映射或受控缓冲读取，避免通过 CPU 访问 FPGA P2P BAR |
| 重算 | 对每个分片复用本次扫描的 LUT，调用 `ref/libpq_reference.so::flashrag_score` 的同序 FP32 加法树。调试模式用 `searchsorted(thresholds, score, side="left")` 检查等级，包含等于阈值的边界 |
| 合并 | 按 `id_offset / 8 + row` 读取 int64 Faiss 行号。按行号去重，保留最小距离。全局按 `(adc_distance, faiss_rowid)` 升序取前 10。距离并列记录 tie 情况 |
| 取文 | 将 `[(faiss_rowid, adc_distance), ...]` 交给共享 SQLite 取文函数，按输入排名恢复顺序。保留数值 `faiss_rowid`、字符串 `passage_id`、rank、distance、contents。现有 `doc_id` 实为数值行号，QReCC 标注比较使用字符串 `passage_id` |
| 候选不足 | 1–9 条按实际数量生成并标记 `underfilled`。零条记录 `empty_retrieval` 并结束该请求，汇总中计入失败率和有标注请求的零命中。缺失原文、损坏映射或设备错误作为异常单独报告。任何回退检索都需要独立实验配置 |

**Host 取码是实测成本。** 旧 100 条回归中，候选数中位数为 756.5，最大 10,405。按 4 KiB 页去重，候选所在 PQ 页数 P50 为 560.5，P95 为 1,191.65。这是地址覆盖估算，实际磁盘读量还受页缓存和预读影响。分别计时采样取码、候选读取、ADC、排序、ID 映射和取文，记录逻辑字节与物理 I/O。保留全精度向量读取及精排的独立扩展位置。

### 3.4 对齐 PipeRAG 生成

直接复用 `qrecc-piperag/pipeline.py::generate` 的单次检索分支和 `gptq_llama.Decoder`。适配现有按 `submit(query, nprobes)` 返回 Future 的接口。首版提交后即等待，保持一次请求完成后再读下一条。用断言检查每条成功请求只有一个 lookup、一次使用、一次初始 refresh。其余调度模式不暴露给基线入口。

| 项目 | 冻结设置 |
|---|---|
| 调用 | `mode="sync"`、`interval=None`、`seed_nprobes=128`，K 明确为 10，关闭自适应探测。兼容参数 `query_window=64` 在该分支无刷新作用 |
| 提示词 | 复用 `Decoder.seed_or_refresh`，同一系统消息、问题原文、按 rank 编号的完整 passage、转义规则和模板日期 `26 Jul 2024`。空外部背景，空历史，`passage_tokens=None`，初始 offset=0 |
| KV | 每请求 `reuse_kv=False`，使用原生 `DynamicCache` 进行请求内增量解码。初始复用 token 数为 0，记录实际保留长度和字节数 |
| 解码 | greedy argmax，min_new_tokens=0，max_new_tokens=192，使用模型 EOS 集合，允许提前结束。记录 token IDs、可见 token 数和停止原因 |
| 过长输入 | 先记录 prompt 长度、可用上下文上限与内存。遇到长度限制或 OOM 保存失败样本。需要限制文档长度时，用所有方法共同采用的独立配置重新评测 |

对给定的固定问题与 10 条相同证据，先比对新入口和 PipeRAG 原入口的输入 token IDs，再比对输出 token IDs。若出现差异，逐项排查证据顺序、模型与 tokenizer 文件、模板、KV 初始状态和数值环境。将检索差异与生成差异分开定位。

## 4. 建议的工程改动和接口

以下是后续开发的文件分工和接口草案。现有 `host/qrecc_fpga.py` 仍作为向量回归入口。新增文件名供实施时采用。

| 位置 | 职责 |
|---|---|
| `host/qrecc_fpga.py` 和 `host/fpga_query_worker.cpp` | 提取持久会话，复用二进制批协议与 P2P 缓冲。每次只允许一个在途批，异常时关闭并回收子进程 |
| `rag/retrievers.py` | 统一 SmartSSD、Faiss 和后续 VectorLiteRAG 的查询接口。候选 ADC 排序和 SQLite 原文读取分开计时 |
| `rag/generation.py` | 加载 PipeRAG 依赖、提供单次检索适配器、调用原 Decoder、记录 KV 和生成数据 |
| `rag/run.py` 和 `configs/smartssd_single.json` | 支持单问题和固定清单、配置验证、运行目录及失败处理。后端选择与检索调度解耦 |
| `bench/evaluate_rag.py` | 按请求键关联标注，对所有方法使用同一评估实现，输出质量、延迟、资源以及失败样本 |

建议只固定下列最小数据契约，允许各后端内部使用不同的数据结构。

```text
Request      = (request_id, split, conversation_no, turn_no, text, arrival_ns)
QueryVector  = (request_id, fp32[1024], encoder_id, normalized)
Candidate    = (list_id, row, level, faiss_rowid)
Neighbor     = (faiss_rowid, distance, rank)
Passage      = (faiss_rowid, passage_id, contents, distance, rank)
Answer       = (request_id, answer, token_ids, finish_reason, metrics)

encode(request)                         -> QueryVector
retrieve(vector, top_k, nprobe)         -> Neighbor[] + retrieval_trace
fetch(neighbors)                        -> Passage[]
generate_once(request, submit, decoder) -> Answer
```

SmartSSD 内部 `scan(vector)` 交付候选和本次 LUT 的只读引用，`rank(candidates, luts, top_k)` 在请求结束前消费它们。Faiss 可直接返回 Neighbor。传给原 Decoder 时将 `passage_id` 映射回它要求的 `id`。对比方法只需实现检索适配器和自己的资源生命周期。

### 预留给后续设计的边界

- **编码与检索异步。** 同一请求的精确路由依赖完整查询向量。先保留 `encode` 到 `retrieve` 的交付点，允许将来在输入已到达时让请求 i+1 的编码和请求 i 的检索重叠。队列深度、并发度、取消和背压策略留给后续设计。记录提交、开始、结束、消费时间及请求标识。单请求延迟与多请求吞吐分别测量。若选择同请求分段编码或预测检索，另立算法对照并核验召回。
- **KV 筛选。** 在 Decoder 适配层保留请求开始、prefill 完成、解码步完成和请求释放事件。首版事件只观测。以后可接入独立策略，记录保留 token 位置、每层实际字节、策略耗时、重算量、位置编码和 attention mask 一致性。先让全保留策略通过 token 级等价检查，再做筛选。跨轮复用单独控制。
- **精排及其他检索优化。** 将候选 ADC 替换为按行号读取原向量的 L2 精排时，显式记录候选预算和向量读取成本。当前生成环境缺少 LanceDB 和 PyArrow，独立的 `qrecc-ragperf/.venv` 有 LanceDB。接入前先校验向量与 passage ID 对齐。热分片缓存、提前终止、预取和双缓冲按独立实验启用。

## 5. 对比实验协议

### 5.1 先确定主表可比性

| 实验 | 变化项 | 进入主表的条件 |
|---|---|---|
| PipeRAG 单次检索参考 | 原生 CPU Faiss 检索，原生成器 | 使用 `--single-retrieval --top-k 10 --nprobes 128`，与 SmartSSD 共用清单、在线 BGE 和生成口径 |
| SmartSSD 串行主基线 | FPGA 过滤和候选 ADC 重算 | 使用全量语料、相同问题和生成器，记录全部 Host 成本 |
| PipeRAG 原生优化模式 | 使用 PipeRAG 自己的调度 | 作为独立系统实验，记录实际调用次数、探测数、证据更新和解码重叠。避免把调度差异归因给存储设备 |
| VectorLiteRAG | CPU/GPU 混合检索 | 同语料、同 K、相同在线输入与批大小、相同计时边界。先检查统一内存能否同时容纳索引、BGE、LLM、KV 和工作区 |
| 未来方法 | 新增适配器和方法参数 | 运行清单声明模型、语料指纹、输入方式、批量、资源预算、检索次数、计时和质量口径 |

**VectorLiteRAG 当前计划存在三处差异。** Nano 的 `runs/nano-pilot-20261209/partition-250ms.json` 使用 800 万行、batch=4。其 `main.py` 会预先编码查询，已有 `ttft_excluding_queue_ms` 缺少在线编码和排队。主表须经统一入口重新测量。若全量无法驻留，建立单独的 800 万行配对实验，三个后端必须使用完全相同的行号集合并核对哈希。复用 `hybrid.py` 的实际采样规则。样本库创建需求先评估空间与时间，再由用户决定；全量主表可标为资源受限。原生批量吞吐另报。

### 5.2 数据划分与运行顺序

1. train 用于冻结采样阈值、选择参数及预热。旧 `query_rewrite.npy` 的来源清单含历史路径，复用前核验路径、形状、文本顺序和编码方向。校准文件只为在线流程提供阈值参数。
2. test 按 `qrecc_test.json` 原始顺序生成一次共享清单。主键为 `(split, conversation_no, turn_no)`，另存 `request_id`、文本哈希、位置与标注可用标志。先跑 1 条、10 条、前 100 条用于集成和稳定性验收。正式规模建议固定 1,000 条，条件允许时跑完 16,451 条。正式性能运行前锁定样本，报告实际范围与选择方法。
3. 清单内同一问题对所有方法使用相同文本和顺序。跨轮 KV 关闭，保持会话顺序以便后续实验。生成入口的默认 K=2，调优配置 K=10，故所有命令显式传 K 和 nprobe。记录实际 `efSearch`、路由分片和选中行号，尤其检查 VectorLiteRAG 的粗搜参数覆盖。
4. 首轮建议每种方法先用相同 5 条独立 train 问题预热，再测同一批 test。正式对比建议至少 3 轮，轮换方法运行顺序。冷启动、稳定驻留和向量回放分别汇总。统一电源模式、频率策略、温度范围、线程、存储挂载和页缓存口径。单设备逐方法运行。

### 5.3 指标、计时与可复现输出

使用单调时钟记录每条请求的到达、开始服务、首次可见 token、最后一次解码结束、答案就绪和资源释放。与原 PipeRAG 对齐保留其 `ttft_ms`、`e2e_ms` 和 `tpot_ms`，另外统一记录从请求到达到最终答案就绪的时长。当前串行基线到达即开始服务，后续并发实验单列队列时间。跨阶段并发时用真实起止点测墙钟。

| 类别 | 必须记录 |
|---|---|
| 检索质量 | 有标注请求上的 Hit@10、Recall@10、MRR@10。另算与 CPU Faiss Top-10 的集合重合、顺序一致率、阈值遗漏与候选不足。ADC 覆盖率只用于诊断 |
| 生成质量 | 复用 PipeRAG `answer_quality` 的归一化 EM 和 token F1，记录输出长度、EOS 比例、证据 token 数。无答案标注只跳过对应质量项，报告各指标分母 |
| 用户可见性能 | 首个非 EOS token 的 TTFT、相邻可见 token 平均间隔 TPOT、总时长、请求吞吐、可见 token/s。零可见 token 的 TTFT 和少于两 token 的 TPOT 记为空 |
| 系统耗时 | 逐项记录编码、归一化、路由、LUT、采样、P2P、控制数据传输、FPGA 执行、回读、Host 取码及排序、取文、prompt 构造、prefill、decode。若原 Decoder 把提示构造和 prefill 合并计时，保留该合并值并增加子区间，避免重复相加 |
| 设备与资源 | 记录启动耗时、系统 MemAvailable、swap、进程 RSS/PSS、GPU allocated/reserved 峰值、KV 实际字节数、磁盘 I/O、温度和降频。Jetson CPU 和 GPU 共享物理内存，避免将重叠统计相加 |
| 稳定性 | 请求总数、成功数、缺证据数、空候选、超长、OOM、P2P/XRT 错误、超时、进程退出和恢复。失败单列，禁止悄悄换成 CPU 搜索补齐 |

每个运行目录采用 `runs/<method>-<timestamp>/`。保存 `manifest.json`、`requests.jsonl`、`answers.jsonl`、`events.jsonl`、`summary.json`、`stderr.log` 和可用的 `tegrastats.log`。清单记录数据与权重版本、索引签名、校准与位流哈希、源码版本、运行环境和实参。答案文件保存排名、行号、外部 passage ID、距离、文本摘要哈希、答案、token IDs、退出原因。按请求落盘，部分运行带明确状态。汇总按方法和轮次报告均值、P50、P95、P99 及有效样本数。

## 6. 后续实施顺序与验收

| 阶段 | 实施与验收条件 |
|---|---|
| A 环境与依赖 | 核对实际启动内核、驱动、SmartSSD 挂载、位流、模型、索引和清单。用生成环境完成现有向量回归和 BGE 单问题编码。确认 XRT 与 Torch 可共同运行并释放 |
| B 检索闭环 | 先重放第 24 行，复现 104 条候选和 Faiss 同序 Top-10，再运行原 100 条回归。逐条验证 FPGA 等级与 CPU 归约、位置与 ID 映射、全局排序和 passage 获取。额外覆盖跨批次、距离并列、重复行、少于 K 和空结果 |
| C 生成闭环 | 固定相同证据，对齐 prompt 和 token 序列。再跑 1 条真实 test 文本，确认在线编码、一个 lookup、一次 prefill、初始 KV 复用数为 0、答案及证据齐全 |
| D 稳定性 | 10 条后扩大到 100 条 test。按请求对照 CPU Faiss 的排名、标注相关性和生成结果。记录不同结果的原因，不把“答案相同”设为不同检索方法的强制条件。核查显存、统一内存、swap、XRT 释放和运行结束状态 |
| E 冻结基线 | 发布串行配置、复现命令、环境签名及原始日志。先做 PipeRAG 单次检索与 SmartSSD 配对，再开展同规模 VectorLiteRAG 和原生优化方法对比。后续每次实验只引入一个待研究变量，并保留串行对照 |

### 可用的 PipeRAG 参考命令

以下为已有参考实现的单条测试入口。后续开发应先复现它，再接入新后端。SmartSSD 端到端入口待实施阶段创建。

```bash
cd /home/nano/programmes/qrecc-piperag
bash run.sh generate --single-retrieval --split test --query-field rewrite \
  --limit 1 --top-k 10 --nprobes 128 --threads 2 --bge-threads 2 \
  --min-new-tokens 0 --max-new-tokens 192 \
  --output-dir "runs/single-k10-$(date +%Y%m%d-%H%M%S)"
```

后续执行者先完成 A–C，把一条请求的证据和答案交付给用户，再扩展到 D–E。沿用现有硬件 ABI。若后续研究确需改动 FPGA 硬件，提供编译命令由用户执行，完成后再接管联调。
