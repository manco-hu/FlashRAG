# FlashRAG SmartSSD Design 2

Nano 上的源码位于 `/home/nano/programmes/FlashRAG/smartssd-design2`。已导出的 2,048 个分片位于 `/mnt/smartssd/flashrag-design2-pq64`。导出读取现有残差 L2 Faiss IVF-PQ 索引，复用 54,573,064 条 64 字节编码及其原始文档 ID。每个分片在 `pq_codes.bin` 中从 4 KiB 边界开始，末尾按页填充。`shard_meta.json` 和 `shard_meta.bin` 记录文件偏移、对齐长度、行数和 ID 映射偏移。全精度向量可按原索引的行号从现有 LanceDB 读取。

## 软件验证

CPU 参考模型和 HLS 内核使用同序的 FP32 二叉加法树。已在 Nano 用 Vitis 2021.2 头文件运行原生 C++ 仿真，批量分片、每分片 LUT、阈值等号、稀疏输出、容量截断和非法输入测试通过。Nano 上的 XRT 冒烟程序已编译。

阈值使用 24 条 QReCC 查询校准，另用 100 条留出查询评估，均使用 `nprobe=128`。以下覆盖率衡量保留下来的 CPU ADC 候选。

| Host 阈值策略 | ADC Top-10 覆盖 | ADC Top-100 覆盖 | 候选保留比例 |
| --- | ---: | ---: | ---: |
| 每列表均匀取最多 32 条 PQ 码 | 100.00% | 98.88% | 0.02660% |
| 最近质心距离估计 | 99.20% | 96.55% | 0.01676% |

## 用户执行 FPGA 编译

Nano 原生系统为 ARM64，备份里的 Vitis 2021.2 是 x86-64 ELF。请从能够运行 Vitis 的 x86_64 Linux 环境执行以下命令。如果编译环境中的备份挂载路径不同，设置 `SMARTSSD_BACKUP_ROOT`。也可以通过 `VITIS_SETTINGS` 和 `PLATFORM` 分别指定 Vitis 配置脚本和 SmartSSD `.xpfm`，并保留开发平台目录中的配套文件。

```bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
set -o pipefail
bash hls/build_smartssd.sh 2>&1 | tee build-smartssd.log
```

脚本先运行 Vitis C Sim、综合和 RTL Co-Sim，再构建硬件，目标时钟为 200 MHz。成功产物为 `hls/build/fpga_pq_filter.xclbin`。如果在独立编译机上执行，将产物另存到 Nano 工程中的相同相对路径。合成、布局布线和时序报告保存在 `hls/build` 下。

## 单次检索 RAG

在已配置 SmartSSD 和 PipeRAG 环境的 Nano 上，运行 `bash quickstart.sh` 可启动在线 BGE、SmartSSD 候选过滤、ADC 重排、取文和 PipeRAG Llama 生成。

- [协作开发技术指南](docs/DEVELOPMENT.md) 说明架构、仓库边界、环境依赖、代码入口和改动验收。
- [QUICKSTART](QUICKSTART.md) 提供启动指令、参数和设备故障排查。

## Nano 上板

待生成 `.xclbin` 后运行 XRT 冒烟。程序从指定分片用 `O_DIRECT` 读入 P2P BO，核对 FPGA 稀疏记录与 CPU 参考。以下命令从元数据选择第一个非空分片。

```bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
source "$HOME/.local/opt/smartssd-xrt-202120.2.12.427/sdk/setup.sh"
make -C host
data=/mnt/smartssd/flashrag-design2-pq64
read -r offset rows list_id < <(python3 -c '
import json, sys
with open(sys.argv[1]) as source:
    shard = next(item for item in json.load(source)["lists"] if item["rows"])
print(shard["code_offset"], shard["rows"], shard["list_id"])
' "$data/shard_meta.json")
host/p2p_smoke 0007:04:00.1 hls/build/fpga_pq_filter.xclbin "$data/pq_codes.bin" "$offset" "$rows" "$list_id"
```

首版使用单计算通道和 512 位 PQ 输入，每条记录用 2 位等级、11 位分片号和 19 位分片内行号。内核结果包含已写条数、实际匹配数和错误标志，Host 可检测容量不足。

## 用真实 QReCC 查询验证 FPGA

在已通过 P2P 回归的 Nano 上复用现有 `.xclbin` 和校准 JSON。以下命令编译 ARM64 Host 程序并验证第一条留出查询，输出一行 JSON，内含候选原始文档 ID、等级以及各阶段耗时。

```bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
source "$HOME/.local/opt/smartssd-xrt-202120.2.12.427/sdk/setup.sh"
make -C host fpga_query_worker
mkdir -p runs
"$HOME/programmes/qrecc-piperag/.venv-generation/bin/python" host/qrecc_fpga.py \
  --calibration config/qrecc-thresholds.json --queries /path/to/query_vectors.npy \
  --verify --output "runs/qrecc-fpga-$(date +%Y%m%d-%H%M%S).jsonl"
```

首次联调可加 `--limit-lists 4`。评估整批留出查询时使用 `--count 100`，并保留 `--verify` 逐条对比候选。程序默认用分片内采样，可用 `--strategy centroid` 对照。每条查询的耗时从 Faiss 路由开始，到 FPGA 结果完成 CPU 文档 ID 映射为止。一次性的设备初始化、逐条 CPU 验证和 JSON 写入在计时区间外。结果是过滤后的候选，供后续精排使用。
