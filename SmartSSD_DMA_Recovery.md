# SmartSSD 持续回退的诊断和修复

2026-12-17，Nano，内核 `5.15.199-tegra-smartssd-p2p-r3`，XRT 2.12.427。下文的相对路径均以 `/home/nano/programmes/FlashRAG/smartssd-design2` 为根目录。

## 故障范围

运行 `runs/smartssd-300-20261217-162441` 完成 290 条，第 291 条在 Llama 前馈层报 `CUDACachingAllocator.cpp:1131` 内部断言。以下回退统计覆盖写入成功记录的 290 条。对照为 `runs/smartssd-single-20261217-015344` 的同序问题。

| 请求范围 | 观察 |
|---|---|
| 1–28 | 338 批，0 回退，候选数及 Top-10 与历史结果一致 |
| 29 | 13 批均通过结构校验，候选数 933 降至 16，Top-10 仍一致 |
| 30 | 总批号 352 接受了空结果，同批 CPU 校验过的回放有 2,968 条。353 首次报错，首次回读和再次回读都返回 2 个错误分片的记录。353 回退，355–364 重跑成功。最终保留 174 条，历史为 3,154 条，Top-10 文档无重合 |
| 31–290 | 260 条，共 3,170 批全部回退。Top-10 文档顺序和距离与历史记录一致 |

累计重跑 3,181 批，CPU 回退 3,171 批，多读 96,353,378,304 B 的 NVMe→FPGA 数据。恢复累计 328.98 秒，其中 CPU 扫描 266.12 秒。恢复计时和部分分项重叠。它不包含缓存被清除后给后续首轮扫描带来的全部代价。

| 中位数 | 1–28 条 | 31–290 条 |
|---|---:|---:|
| 纯向量检索 | 202 ms | 1,620 ms |
| TTFT | 4.248 s | 6.480 s |
| DDR 字节命中率 | 85.65% | 0% |
| 每查询 P2P | 48.68 MiB | 697.39 MiB |

这是两个不同请求区间的实测分布。直接测得后一区间每条恢复中位数为 1,258 ms，其中 CPU 回退为 1,016 ms。

## 复现和证据边界

1. Host 重试前将结果头的三个 32 位字填为 `ffffffff`。实际日志重复读到同一预填值，描述符回读不一致次数为 0。设备有 4 GiB DDR，本次 8 个 BO 合计占用约 1,068 MiB。第 27 条处理 9,971 个输入 token。事件日志显示第 26 至 30 条结束时，系统已用交换空间从约 1.39 GiB 增至 2.37 GiB。故障期间 worker 的 `VmLck` 为 0，`VmSwap` 约 31 MiB。
2. 当前 XRT 普通 BO 采用用户态对齐内存。Nano 驱动在 `xocl_userptr_bo_ioctl` 中以 `get_user_pages_fast` 获取页面并保存散列表，后续同步沿用已注册的页。此内核在私有匿名页写保护异常时可能复制页面。若换页后的写入引发写时复制，CPU 虚拟地址和驱动持有的 DMA 页可能分离。此时 DMA 同步可返回成功，进程仍读取旧值。源码可查 `~/programmes/smartssd-p2p-kernel/rev3/xrt/core/common/api/xrt_bo.cpp`、同一 core 下的 `pcie/driver/linux/xocl/userpf/xocl_bo.c`、`~/programmes/smartssd-p2p-kernel/linux/mm/memory.c`。
3. 独立 BO 先向设备写入已知数值，再对 Host 映射定向请求换出，读一次、写入预填值，再从设备同步。普通 BO 的 12 次中 11 次实际换出，这 11 次均读到预填值。无换页组 12 次正确。跳过换入后的首次读取、直接写入的对照组 12 次正确，说明访问顺序也有影响。锁定共享映射组 12 次均拒绝换出且读回正确。
4. 在两个测试副本中，对第 3 批处理前的两组结果头定向请求换出，读取旧头，并开启诊断预填。原版第 29、30 条分别有 11/13、13/13 批回退。修复版均为 0/13，全部候选逐条与 CPU 匹配。真实日志与干预实验共同指向 Host 页映射失效。原实验缺少首个失效页的物理页追踪，第 29 条起初漏候选的具体触发点仍待验证。

## 修复和验证

修复补丁位于 `runs/dma-investigation.bVS2sL/smartssd-locked-dma.patch`。它为 LUT、阈值、描述符、两组候选和结果头分别创建独立共享匿名映射，先 `mlock` 再注册 XRT，销毁时先释放 BO 再解除映射。锁页失败会在启动时报错。1,024 MiB 板载缓存、32 MiB 批缓冲、128 个分片时，Host 实测锁页量 12,304 KiB。P2P 输入继续采用板载 BO。每次启动内核前向结果头写入 12 B 无效值，沿用现有回读和重跑逻辑。这个标记用于发现未更新的头，无法检测所有形式上合法的错误结果。

隔离测试保存在 `runs/dma-investigation.bVS2sL`。其中 `compare.log` 是前 30 条预编码向量的上板结果。正常路径 364 批零重试、零回退，30 条候选数和 Top-10 距离、顺序全部对齐。第 27–30 条另做逐候选 CPU ADC 核验，均通过。`prefill31` 用在线编码、Top-10 全文和 Llama 每条生成 1 个 token，共 31 条、377 批。系统已用交换空间峰值约 2.31 GiB。重试、回退、异常记录和异常结果头计数均为 0。候选数、Top-10、提示词 token 哈希和首 token 全部与历史运行一致。第 29、30、31 条的 DDR 字节命中率为 91.93%、94.34%、95.72%。仍需用长时间完整生成验证稳定性。

修复版 Quickstart 副本位于 `runs/dma-investigation.bVS2sL/trial`。可以从项目根目录运行它，沿用原配置和 FPGA 位流。以下命令使用正式生成上限 192，另建结果目录。

```bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
stage="$PWD/runs/dma-investigation.bVS2sL"
out="$PWD/runs/locked-check-$(date +%Y%m%d-%H%M%S)"
env -u SMARTSSD_VERIFY_TRANSFERS bash "$stage/trial/quickstart.sh" \
  --backend smartssd --limit 31 --ddr-cache-mib 1024 --output-dir "$out"
python3 tools/check_baseline.py "$out"
```

另外核对每条候选数、Top-10 文档与距离及重试计数。通用检查程序允许恢复过的请求成功通过。

```bash
python3 - "$out" <<'PY'
import json, sys
from pathlib import Path
def read(path):
    with (Path(path) / 'answers.jsonl').open() as f:
        return [json.loads(line) for line in f]
def top(row):
    return [(v['faiss_rowid'], v['distance']) for v in row['passages']]
rows = read(sys.argv[1])
prior = read('runs/smartssd-single-20261217-015344')
assert len(rows) == 31
for row, ref in zip(rows, prior[:31], strict=True):
    n = row['request_id']
    assert row['status'] == 'ok' and row['text_sha256'] == ref['text_sha256'], n
    d = row['lookups'][0]['retrieval_detail']
    assert d['readback_retry_count'] == d['kernel_retry_count'] == d['cpu_fallback_count'] == 0, n
    assert d['retained'] == ref['lookups'][0]['retrieval_detail']['retained'], n
    assert top(row) == top(ref), n
print('31 requests verified')
PY
```

该副本在 Host 端独立构建。要回到旧版，使用项目根目录的 `quickstart.sh`。正式实验应将任何持续回退、候选数或 Top-10 偏差标记为失败并保留现场。复用同一个已失效的 BO 重试无法重新建立映射。若再次遇到连续异常，优先退出并重建 worker，再从该请求的首批重新验证整条查询。新 worker 的 DDR 缓存从冷启动开始。

第 291 条的 CUDA 分配器断言需要单独验证。若要保留全文，可在 PipeRAG 和 SmartSSD 两条流水线上共同验证分块 prefill，逐块沿用同一请求的 KV、位置和因果掩码，并核对输入 token、首 token 和峰值显存。
