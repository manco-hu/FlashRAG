#!/usr/bin/env python3
"""Stage and check the Nano's SmartSSD ACS boot entry without submitting DMA."""
import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

RELEASE = "5.15.199-tegra-smartssd-p2p-r3"
PORT = "0007:02:01.0"
FPGA = "0007:04:00.1"
NVME = "0007:03:00.0"
MGMT = "0007:04:00.0"
ARG = f"disable_acs_redir={PORT}"
ORIGINAL = "smartssd-p2p-r3"
LABEL = "smartssd-p2p-r3-acs"
MENU = "SmartSSD P2P route test R3"
PCI = Path("/sys/bus/pci/devices")
IDENTITIES = {
    "0007:00:00.0": ("0x10de", "0x229a"),
    "0007:01:00.0": ("0x10ee", "0x9134"),
    "0007:02:00.0": ("0x10ee", "0x9234"),
    PORT: ("0x10ee", "0x9434"),
    NVME: ("0x144d", "0xa825"),
    MGMT: ("0x10ee", "0x6987"),
    FPGA: ("0x10ee", "0x6988"),
}

def run(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)

def verify(condition, message):
    if not condition:
        raise SystemExit(message)

def plan(original):
    pattern = r"^LABEL[ \t]+(\S+)[ \t]*\n"
    entries = dict(zip(re.findall(pattern, original, re.M),
                       re.split(pattern, original, flags=re.M)[2::2]))
    body = entries[ORIGINAL]
    match = re.search(r"(?m)^([ \t]+APPEND[ \t]+)([^\n]+)$", body)
    verify(match is not None, "Missing R3 APPEND line")
    options = match[2].split()
    found = [i for i, token in enumerate(options) if token.startswith("pci=")]
    verify(len(found) == 1 and options[found[0]] == "pci=pcie_bus_perf",
           "Unexpected existing R3 PCI options")
    options[found[0]] += "," + ARG
    body = body[:match.start(2)] + " ".join(options) + body[match.end(2):]
    body, n = re.subn(r"(?m)^([ \t]+MENU LABEL[ \t]+)[^\n]+",
                      lambda m: m[1] + MENU, body, count=1)
    verify(n == 1, "Missing R3 menu label")
    if LABEL in entries:
        verify(entries[LABEL].rstrip() == body.rstrip(), "Conflicting existing ACS entry")
        return original
    return original.rstrip() + f"\n\nLABEL {LABEL}\n" + body.strip("\n") + "\n"

def install(path):
    verify(os.geteuid() == 0, "Run install with sudo")
    original = path.read_text()
    new = plan(original)
    if original != new:
        backup = path.with_name(path.name + ".before-smartssd-r3-acs")
        if not backup.exists():
            with backup.open("x") as file:
                file.write(original)
                file.flush()
                os.fsync(file.fileno())
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
            file.write(new)
            file.flush()
            os.fchmod(file.fileno(), stat.S_IMODE(path.stat().st_mode))
            os.fsync(file.fileno())
        os.replace(file.name, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    print(f"Boot entry ready: {MENU}")

def read(path):
    return path.read_text().strip()

def ancestors(bdf):
    return [p for p in (PCI / bdf).resolve().parts if p in IDENTITIES][:-1]

def group_layout(data, ignore=()):
    layout = {}
    for number, members in data["groups"].items():
        kept = tuple(member for member in members if member not in ignore)
        if kept:
            layout[kept] = data["group_types"].get(number)
    return layout

def snapshot(path, mode, before):
    verify(os.geteuid() == 0, "Run snapshot with sudo")
    verify(os.uname().release == RELEASE, f"Select the R3 kernel ({RELEASE})")
    cmdline = read(Path("/proc/cmdline"))
    pci_options = [x for token in cmdline.split() if token.startswith("pci=")
                   for x in token[4:].split(",")]
    target_args = [x for x in pci_options if x.startswith("disable_acs_redir=")]
    verify(target_args == ([ARG] if mode != "before" else []), "Unexpected ACS boot option")
    verify(not any(re.match(r"^(iommu=off|iommu\.passthrough=1|arm-smmu\.disable_bypass=0)$", x)
                   for x in cmdline.split()), "Unexpected IOMMU override")
    for bdf, (vendor, device) in IDENTITIES.items():
        verify((PCI / bdf).is_dir(), f"SmartSSD device {bdf} missing. Check card power before boot.")
        verify((read(PCI / bdf / "vendor"), read(PCI / bdf / "device")) == (vendor, device),
               f"Unexpected device identity at {bdf}")
    nvme_path, fpga_path = ancestors(NVME), ancestors(FPGA)
    verify(nvme_path == ["0007:00:00.0", "0007:01:00.0", "0007:02:00.0"] and
           fpga_path == ["0007:00:00.0", "0007:01:00.0", PORT],
           f"Unexpected PCIe topology: {nvme_path}, {fpga_path}")

    pci_details = run("lspci", "-Dvv")
    acs = {}
    for block in re.split(r"\n(?=[\da-f]{4}:)", pci_details):
        head = re.match(r"(\S+) ", block)
        control = re.search(r"ACSCtl:\s+([^\n]+)", block)
        if head and control:
            acs[head[1]] = dict(re.findall(r"(\w+)([+-])", control[1]))
    redirect_bits = ("ReqRedir", "CmpltRedir", "EgressCtrl")
    verify(PORT in acs and all(k in acs[PORT] for k in redirect_bits),
           "Cannot read target port ACS control bits")
    group_root = Path("/sys/kernel/iommu_groups")
    groups = {p.name: sorted(n.name for n in (p / "devices").iterdir())
              for p in group_root.iterdir() if (p / "devices").is_dir()}
    iommu = {p.name: read(p / "type") for p in group_root.iterdir() if (p / "type").is_file()}
    nvme_group = next((g for g, members in groups.items() if NVME in members), None)
    verify(iommu.get(nvme_group) in {"DMA", "DMA-FQ"}, "NVMe lacks a translated IOMMU group")
    if mode == "bound":
        verify(all(bdf in groups[nvme_group] for bdf in (FPGA, MGMT)),
               "Unexpected FPGA IOMMU grouping after driver binding")
    group_members = {device: members for members in groups.values() for device in members}
    driver = {bdf: (PCI / bdf / "driver").resolve().name
              if (PCI / bdf / "driver").is_symlink() else None for bdf in IDENTITIES}
    data = {"release": RELEASE, "cmdline": cmdline, "groups": groups, "group_types": iommu,
            "acs_controls": acs, "driver": driver, "nvme_path": nvme_path, "fpga_path": fpga_path}
    verify(all(driver[bdf] is None for bdf in (MGMT, FPGA)) if mode != "bound" else
           driver[MGMT] == "xclmgmt" and driver[FPGA] == "xocl",
           "Unexpected XRT binding state. Compare ACS with XRT unloaded on both boots.")

    resource = (PCI / FPGA / "resource").read_text().splitlines()[4]
    base, end, flags = (int(value, 16) for value in resource.split())
    pci_resources = run("lspci", "-D", "-b", "-vv", "-s", FPGA)
    match = re.search(r"Region 4: Memory at ([0-9a-f]+)", pci_resources)
    verify(base and end >= base and flags & 0x200 and match, "BAR4 has no valid memory window")
    data["bar4"] = {"host_base": hex(base), "host_end": hex(end), "bus_base": "0x"+match[1],
                    "bytes": end + 1 - base, "flags": hex(flags)}
    blocks = []
    for line in Path("/proc/iomem").read_text().splitlines():
        entry = re.match(r"(\s*)([0-9a-f]+)-([0-9a-f]+) : (.+)", line)
        if entry and int(entry[2], 16) <= end and int(entry[3], 16) >= base:
            blocks.append(line)
    data["bar4_iomem"] = blocks
    boot_log = run("dmesg", "--color=never")
    data["kernel_evidence"] = [line for line in boot_log.splitlines() if re.search(
        r"disabled ACS redirect|iommu: Default domain type|CQ IO start:|BAR 4: .*reserve|"
        r"PCIE_C7_SLV_TIMEOUT_STATUS|EMEM.*decode error|arm-smmu.*(fault|context fault)", line)]
    if mode != "before":
        ref = json.loads(before.read_text())
        original_groups = {d: m for m in ref["groups"].values() for d in m}
        data["group_membership_changes"] = {
            d: {"before": original_groups.get(d, []), "after": group_members.get(d, [])}
            for d in sorted(set(original_groups) | set(group_members))
            if original_groups.get(d, []) != group_members.get(d, [])
        }
        data["acs_changes"] = {
            d: {"before": ref["acs_controls"].get(d), "after": acs.get(d)}
            for d in sorted(set(ref["acs_controls"]) | set(acs))
            if ref["acs_controls"].get(d) != acs.get(d)
        }
    path.write_text(json.dumps(data, indent=2) + "\n")
    path.chmod(0o644)
    print(json.dumps({"target_acs": acs[PORT], "bar4": data["bar4"],
                      "acs_changes": data.get("acs_changes", {}),
                      "group_membership_changes": data.get("group_membership_changes", {}),
                      "kernel_evidence": data["kernel_evidence"]}, indent=2))
    if mode != "before":
        verify(all(acs.get(p, {}).get(bit, "-") == "-" for p in
                   (PORT, "0007:02:00.0", "0007:01:00.0", FPGA, NVME) for bit in redirect_bits),
               "Redirect or egress control remains enabled on the NVMe–FPGA path")
        verify(any(f"{PORT}: disabled ACS redirect" in line for line in data["kernel_evidence"]),
               "Kernel did not confirm the per-port override")
        verify(all(f"{PORT}: disabled ACS redirect" in line
                   for line in data["kernel_evidence"] if "disabled ACS redirect" in line),
               "Unexpected ACS override on another device")
        verify(set(data["acs_changes"]) <= {PORT}, "ACS controls changed outside the target port")
        ignore = (FPGA, MGMT) if mode == "bound" else ()
        verify(group_layout(data, ignore) == group_layout(ref),
               "IOMMU grouping or translation mode changed")
        verify(data["bar4"] == ref["bar4"], "BAR4 host/bus window differs from the baseline")
        verify(not any("PCIE_C7_SLV_TIMEOUT_STATUS" in line or "decode error" in line or
                       re.search(r"arm-smmu.*(fault|context fault)", line)
                       for line in data["kernel_evidence"]), "PCIe/SoC errors recorded, stop here")
        print("Static card-local P2P route checks passed.")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("plan", "install", "before", "after", "bound"))
parser.add_argument("path", type=Path)
parser.add_argument("--before", type=Path)
args = parser.parse_args()
if args.mode == "plan":
    print(plan(args.path.read_text()), end="")
elif args.mode == "install":
    install(args.path)
else:
    verify(args.mode == "before" or args.before is not None, "Supply --before for comparison")
    snapshot(args.path, args.mode, args.before)
