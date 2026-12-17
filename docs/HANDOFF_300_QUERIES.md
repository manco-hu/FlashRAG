# SmartSSD 300 条检索与生成任务交接

在现有 Nano 环境用 **Design 2 Host 锁页版**跑 QReCC test 的前 300 条查询。保留首次运行结果，定位并修复 Llama prefill 的内存不足，最终让同一组查询在一次进程中全部生成。

仓库为 [manco-hu/FlashRAG](https://github.com/manco-hu/FlashRAG)。Nano 上的锁页版目前位于隔离试验目录，已用 1,024 MiB 板载缓存跑完前 **31 条完整生成**。31 条的 Top-10 顺序和距离、提示词哈希和输出 token 均与早期参考运行一致，回读重试、重跑和 CPU 回退均为 0。记录在 `runs/locked-check-20261217-190431`。锁页版的完整 300 条尚待验证。代码入口见 [技术指南](DEVELOPMENT.md)，锁页机制和证据见 [DMA 故障报告](../SmartSSD_DMA_Recovery.md)。

## 1. 先跑现有锁页版

在 Nano 上执行。先确认没有其他 SmartSSD 任务在运行，再启动 300 条任务。

~~~bash
cd /home/nano/programmes/FlashRAG/smartssd-design2
pgrep -af '[r]ag/run.py|[f]pga_query_worker' || true
nvidia-smi -L
findmnt /mnt/smartssd
cat /sys/bus/pci/devices/0007:04:00.{0,1}/ready
sha256sum hls/build/fpga_pq_filter.xclbin
~~~

GPU 应识别为 Orin，两个 SmartSSD PCIe 功能应返回 `1` 或 `0x1`。若已有任务，等它结束。按以下命令调用已经验证过的隔离版本。

~~~bash
mkdir -p runs
trial="$PWD/runs/dma-investigation.bVS2sL/trial"
out="$PWD/runs/handoff-300-locked-$(date +%Y%m%d-%H%M%S)"
if test -f "$trial/quickstart.sh"; then
  nohup env -u SMARTSSD_VERIFY_TRANSFERS bash "$trial/quickstart.sh" \
    --backend smartssd --split test --limit 300 --ddr-cache-mib 1024 \
    --xclbin "$PWD/hls/build/fpga_pq_filter.xclbin" \
    --output-dir "$out" </dev/null >"$out.console.log" 2>&1 &
  printf 'PID %s\n结果目录 %s\n' "$!" "$out"
  tail -f "$out.console.log"
else
  printf '找不到锁页试验版 %s\n' "$trial" >&2
fi
~~~

记下 PID 和结果目录。退出 `tail` 或断开 SSH 后，任务仍可继续。启动后在结果目录的 `stderr.log` 核对 `Using locked shared DMA buffers and per-launch result sentinel`。保持单次检索、nprobe=128、Top-10 完整文档、每请求从空 KV 开始和最多 192 个新 token。修复后使用新结果目录。

## 2. 已知故障与修复入口

| 已知问题 | 证据与当前状态 |
|---|---|
| 板上结果异常和持续 CPU 回退 | 未锁页的 1,024 MiB 运行 `runs/smartssd-300-20261217-162441` 从第 29 条出现候选异常，第 30 条 Top-10 与历史参考无重合，随后持续回退，共 3,171 批。Host 锁页补丁用共享锁页内存保存 XRT DMA 缓冲，并为每次结果写入无效标记，已通过前 31 条生成验证。 |
| Llama prefill 内存分配失败 | 早期运行 `runs/smartssd-single-20261217-015344` 和未锁页的 1,024 MiB 运行都完成 290 条，第 291 条报 CUDA 分配器错误。查询为 “What is the Neverending Story film about?”。独立检索回放成功，最终提示词 **31,703 token**。早期失败前共享 RAM 约 **7,125 / 7,608 MB**，日志先出现 `NvMapMemAllocInternalTagged ... error 12`。锁页版尚未覆盖该请求。 |

先看 `summary.json` 的 `fpga_recovery`，同时检查 `stderr.log`、`tegrastats.log` 和 `events.jsonl`。在 prefill 前记录提示词 token 数、系统可用内存、CUDA allocated/reserved 和峰值。先独立回放第 291 条，再和长跑时的内存余量对照。生成侧可优先验证分块 prefill，逐块沿用同一请求的 KV 和位置，保持完整提示词、文档顺序及因果掩码。若仍有内存压力，检查请求之间是否持有额外张量。

## 3. 硬件边界与验收

**这次内存修复严禁修改 FPGA，也不要影响 FPGA 的正常编译和运行。** Host 锁页版是本轮固定的检索基线，`host/fpga_query_worker.cpp`、`hls/`、`common/pq_abi.hpp`、现有位流、XRT、内核和板卡配置都应保持原样。不要运行 FPGA 综合、链接或刷写。修改范围限于生成侧 Python、诊断和日志。在独立开发分支或副本中测试 PipeRAG 解码器改动。

- **通过条件**为同序 300 条在同一个进程内均完成生成，`summary.json` 中 `status=complete`、`requests=300`、`succeeded=300`。第 291 条须单独核对。
- 查阅 `readback_retry_count`、`kernel_retry_count`、`cpu_fallback_count` 和 `affected_requests`。发现持续回退或 Top-10 偏差时保留现场，单独报告检索异常。
- 前后使用相同查询和检索设置。核对 Top-10 文档 ID、顺序和提示词哈希。抽检输出 token，记录并解释生成差异及其对质量或 TTFT 的影响。
- 交付故障定位、软件改动和前后结果目录。报告第 291 条及整组的内存峰值、TTFT 和运行状态，附上修复前后的位流哈希。现有镜像的 SHA-256 为 `2021a208cb8f543c0190a171678e5aee352b8d0d9721816314c2d7198c5ac5af`。
