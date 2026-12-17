# SmartSSD RAG 基线 Quickstart

在 Nano 上运行。启动器使用已部署的 PipeRAG Python/CUDA 环境和 SmartSSD XRT，按需编译 ARM64 Host worker 和 CPU ADC 参考库。检索复用现有 FPGA 位流与索引，生成复用 PipeRAG 的 Llama-3.2-3B-Instruct GPTQ INT4、tokenizer 和提示词模板。

## 运行一条 QReCC 测试问题

```bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
bash quickstart.sh
```

启动器默认读取正式测试集的第一个 `Truth_rewrite`，在线运行 BGE 编码，检索一次，重算候选 ADC，并用 Top-10 完整 passage 生成。终端显示结果目录、处理状态和答案。配置为 `nprobe=128`、单请求串行、贪心解码、最多 192 个新 token，每请求初始化 KV Cache。

## Nano 重启后检查

运行中的环境使用 `smartssd-p2p-r3-acs` 启动项。当前 extlinux 默认项仍是 `smartssd-pcie-101`。如需重启，请先确保能在启动菜单选回 R3 ACS。这套服务不改启动项、不加载 XRT，也不更换内核。

```bash
uname -r
grep -o 'disable_acs_redir=[^ ]*' /proc/cmdline
systemctl is-enabled smartssd-r3-cuda.service
systemctl status smartssd-r3-cuda.service --no-pager
nvidia-smi -L
findmnt /mnt/smartssd
cat /sys/bus/pci/devices/0007:04:00.{0,1}/ready
```

应看到 `5.15.199-tegra-smartssd-p2p-r3`、`disable_acs_redir=0007:02:01.0`、服务 `enabled` 和 `active (exited)`、Orin GPU、SmartSSD 挂载记录，以及两个就绪值 1 或 0x1。确认运行在 R3 ACS、桌面与 SSH 正常且两块 XRT 驱动都未加载时，可用设备原有的 `sudo /usr/local/lib/smartssd-r3/load-xrt.sh` 加载，再复查就绪值。启动项或 P2P 路由不符时，先恢复已验证环境。

### CUDA 801 的恢复

这台 Nano 的 R3 initrd 缺少 `governor_userspace.ko`。VIC、NVDEC、两个 NVJPG 和 OFA 初始化失败时，host1x 无法注册 Tegra DRM 渲染节点。已安装的 `smartssd-r3-cuda.service` 仅在匹配的 R3 内核和 `smartssd_stability=1` 参数下运行。它在系统盘可用后加载调频模块，只绑定缺失的设备。正常启动无需手工执行。

若遇到同样的故障，在项目目录执行以下检查和手动恢复。脚本最后验证 `cuInit(0) = 0` 及 CUDA 设备数。渲染节点编号可能随驱动加载顺序变化。

```bash
journalctl -u smartssd-r3-cuda.service -b --no-pager
bash tools/restore-r3-cuda.sh
```

服务文件位于 `/etc/systemd/system/smartssd-r3-cuda.service`，执行脚本位于 `/usr/local/lib/smartssd-r3/restore-r3-cuda.sh`，项目的 `tools/` 中留有副本。若将来修复了启动镜像，可用 `sudo systemctl disable --now smartssd-r3-cuda.service` 取消自启动。这不会解绑正在工作的设备。

## 自定义问题和批量运行

```bash
bash quickstart.sh --query "Who wrote Pride and Prejudice?"
bash quickstart.sh --limit 10
bash quickstart.sh --help
```

默认每次建立带时间戳的目录。也可以用 `--output-dir` 指定一个新目录。设备地址变化时通过 `--device` 指定 SmartSSD FPGA 的 PCIe BDF，默认是 `0007:04:00.1`。

验证在线编码、检索和原文读取时，可以运行 `bash quickstart.sh --retrieval-only --limit 1`。

### 紧凑采样表和候选裁剪

新分片导出自动生成 `pq_samples_32.npz`。已有分片目录可在 Nano 上补建一次。

```bash
~/programmes/qrecc-piperag/.venv-generation/bin/python tools/pq_samples.py \
  /mnt/smartssd/flashrag-design2-pq64
```

启动时将样本表载入 Host 内存。没有样本表的旧目录沿用原采样方式。源 PQ 文件或分片元数据变更后，应重建样本表。日志中的 `sample_source` 为 `packed` 时表示已使用紧凑表。RAG 路径按 FPGA 等级裁剪候选并在重算 ADC 后查 ID，记录 `retained`、`candidate_level_counts`、`candidate_adc_rows` 和 `candidate_map_rows`。运行仍使用现有 FPGA 位流。

### SmartSSD 板载 DDR 分片缓存

SmartSSD 后端默认使用 512 MiB 板载缓存，另预留 32 MiB 批缓冲。缓存由当前运行的 XRT worker 持有，第一次访问分片时通过 P2P 填充。后续请求命中时，现有 FPGA 内核直接使用板载偏移扫描。缓存状态在进程退出时释放。

```bash
# 在一次进程中连续检索两条，观察第二条的分片复用
bash quickstart.sh --retrieval-only --limit 2
# 用原有逐批读盘路径作对照
bash quickstart.sh --retrieval-only --limit 2 --ddr-cache-mib 0
```

可用 `--ddr-cache-mib` 设置 0–1024 MiB。`scanned_pq_bytes` 是按分片对齐后的逻辑扫描字节。`p2p_bytes` 包含初次扫描和恢复阶段的实际 NVMe→FPGA 传输量，`recovery_p2p_bytes` 单列恢复阶段的传输量。`ddr_hit_bytes` 和 `ddr_hit_lists` 反映首轮缓存命中。`ddr_evictions` 记录容量淘汰，`ddr_resident_bytes` 反映恢复后实际占用。

Host 校验批次结果头、候选分片及行号顺序。结果无效时，先重新同步并回读一次。仍异常时，Host 使该批分片的缓存失效，经临时缓冲区重新读盘，校验描述符回读并换用另一组输出缓冲区执行。再次失败时，CPU 只对该批计算相同的 ADC 距离和四级阈值，随后合并本次查询的所有批次。故障批次和上一成功批次的原始结果写入 `stderr.log`。

`summary.json` 的 `fpga_recovery` 记录受影响的查询、重试次数、CPU 回退次数及耗时。逐批标记见 `retrieval_detail.recovered_batches`。`recovery_ms` 含诊断、重试与回退，和部分阶段计时重叠。

需要每批都验证描述符回读并预填输出缓冲区时，可以启用诊断模式。诊断模式增加额外的数据传输。

```bash
SMARTSSD_VERIFY_TRANSFERS=1 bash quickstart.sh --retrieval-only --limit 2 --ddr-cache-mib 1024
```

## CPU Faiss 对照

```bash
bash quickstart.sh --backend smartssd --limit 10 --output-dir runs/test10-smartssd
bash quickstart.sh --backend faiss --limit 10 --output-dir runs/test10-faiss
```

两条命令读取相同的测试问题，使用相同的在线 BGE、完整 passage 和生成配置。对照组采用 PipeRAG 当前的 CPU Faiss 检索。目录名已使用时换一个新名字。

## 与原生 PipeRAG 核对

在项目目录按顺序执行。这里调用 Nano 已有的 PipeRAG 原生入口。两次运行使用相同的问题顺序、同一个生成模型和 192 个新 token 上限。核验脚本使用 Python 3.10 或更高版本。

```bash
pair="$PWD/runs/pair-$(date +%Y%m%d-%H%M%S)"
bash quickstart.sh --limit 10 --output-dir "$pair/smartssd"
bash ~/programmes/qrecc-piperag/run.sh generate --single-retrieval \
  --limit 10 --top-k 10 --nprobes 128 --threads 2 --output-dir "$pair/piperag"
python3 tools/check_baseline.py "$pair/smartssd" --piperag "$pair/piperag"
```

单独核验一组 SmartSSD 生成结果时，只传结果目录。脚本检查请求数、P2P 和 FPGA 计时、候选重算量、Top-10 顺序、原文完整性、初始 KV 与 GPU prefill。配对时另列检索顺序、生成 token 和停止原因有差异的请求号。若另外采集了原生 prefill 输入的哈希，可用 `--prompt-hashes` 指定每行一个哈希的文本。原生入口默认不输出哈希。

`length_limit` 列出达到 192 token 上限的请求，答案可能不完整。`empty_answers` 列出未生成可见文本的请求。通过流程核验不代表答案事实正确。两组顺序运行的计时仅适合联调，正式对比应控制预热和缓存状态。

## 输出

| 文件 | 内容 |
|---|---|
| `manifest.json` | 运行状态、索引和模型文件标识、软硬件配置、初始化开销 |
| `requests.jsonl` | 问题、数据划分、会话和轮次 ID、文本哈希 |
| `answers.jsonl` | 答案、生成 token、排序后的 passage ID、距离和评估值 |
| `events.jsonl` | 编码、检索、取文、prefill 和设备用量。SmartSSD 路径另含 P2P、FPGA、ADC 重排的分项计时 |
| `summary.json` | 请求数、失败数、质量指标和延迟分位数 |
| `stderr.log`、`tegrastats.log` | 错误详情和 Nano 性能采样。后者在 `tegrastats` 可用时生成 |

TTFT 从 PipeRAG 开始处理问题起计，到首个可见 token 为止。生成时的 `retrieval_ready_ms` 计至初次 prefill 开始，`answer_ready_ms` 覆盖生成答案文本。初始化另记在清单里。`prompt_ids_sha256` 是按顺序对实际输入 token ID 的紧凑 JSON 数组计算的 SHA-256，用于同证据下的生成核对。

如果启动失败，先看终端给出的 `stderr.log`。SmartSSD 路径依赖 P2P 内核、XRT、`/mnt/smartssd` 挂载和现有校准文件。校准文件或 XRT 安装位置变更时可分别用 `--calibration` 或 `SMARTSSD_XRT_SETUP` 指定路径。正常生成还要求 PipeRAG 环境能够初始化 CUDA。遇到 CUDA 初始化错误时，`--retrieval-only` 可以独立运行到原文取回。

架构与后续实验依据见 [SmartSSD_RAG_Baseline_Plan.md](SmartSSD_RAG_Baseline_Plan.md)。
