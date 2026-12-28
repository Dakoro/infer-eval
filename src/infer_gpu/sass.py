"""Static SASS auditor for CUDA binaries, .cubin, fatbins, and .ptx files.

100% CPU, stdlib-only module (zero external dependencies, zero GPU required).
Diagnoses ptxas lowering defects in <1 s:
- Register pressure & occupancy tier cliffs (sm_80..sm_121)
- True local-memory spills (stack frame, spill stores/loads, LDL/STL opcodes)
- Hot-loop lowering quality (MOV R,R coalescing, compute/address mix, uniform datapath)
- Memory hints (LDGSTS .LTC128B, .reuse operand hints)
- 23-bit scheduling control codes (stall, yield/!Y, wr/rd barriers, wait mask)
- Case-sensitive ptxas entry-name heuristic guardrail (`cutlass` substring bias)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

Severity = Literal["ERROR", "WARNING", "INFO"]

SCHEMA_VERSION = 1

# Lightweight SM architecture table for register occupancy tiers.
# Keyed by normalized base arch (e.g. "sm_121a" -> "sm_121").
ARCH_SPECS: dict[str, dict[str, int]] = {
    "sm_80": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,   # registers per warp (8 regs/thread)
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 64,
        "max_blocks_per_sm": 32,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 167_936,
    },
    "sm_86": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 48,
        "max_blocks_per_sm": 16,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 102_400,
    },
    "sm_89": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 48,
        "max_blocks_per_sm": 24,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 102_400,
    },
    "sm_90": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 64,
        "max_blocks_per_sm": 32,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 233_472,
    },
    "sm_120": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 48,
        "max_blocks_per_sm": 24,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 102_400,
    },
    "sm_121": {
        "regs_per_sm": 65536,
        "reg_alloc_unit": 256,
        "warp_alloc_granularity": 4,
        "max_warps_per_sm": 48,
        "max_blocks_per_sm": 24,
        "max_regs_per_thread": 255,
        "max_smem_per_sm": 102_400,
    },
}

_COMPUTE_BASE_OPS = frozenset({
    "HMMA", "IMMA", "QGMMA", "WGMMA", "GMMA", "FFMA", "HFMA2", "DFMA", "DP4A",
})
_HOT_LOOP_TRIGGER_OPS = _COMPUTE_BASE_OPS | frozenset({"LDG", "LDGSTS", "LDSM"})
_ADDR_BASE_OPS = frozenset({
    "IMAD", "IADD3", "IADD", "LEA", "LOP3", "UIADD3", "UIMAD", "ULEA", "ULOP3",
})
_UNIFORM_EXTRA_OPS = frozenset({"LDCU", "S2UR", "R2UR", "VOTEU"})

# Strict register-to-register MOV: `MOV R<dst>, R<src>` (allows optional .64/.reuse,
# excludes `MOV R, imm`, `MOV R, c[...]`, `MOV R, RZ`, `MOV R, URx`, `UMOV ...`).
_MOV_RR_RE = re.compile(
    r"^MOV(?:\.[A-Za-z0-9_]+)?\s+R\d+(?:\.[A-Za-z0-9_]+)*\s*,\s*-?R\d+(?:\.[A-Za-z0-9_]+)*$"
)
_INSN_LINE_RE = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)(?:\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/)?\s*$"
)
_HI_WORD_RE = re.compile(r"^\s*/\*\s*(0x[0-9a-fA-F]+)\s*\*/\s*$")
_PRED_RE = re.compile(r"^(@!?[A-Za-z0-9_]+)\s+(.*)$")
_HEX_TOKEN_RE = re.compile(r"\b0x([0-9a-fA-F]+)\b")
_FUNC_HDR_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_ARCH_LINE_RE = re.compile(
    r"^\s*(?:arch\s*=\s*|code\s+for\s+|\.target\s+)(sm_\d+[a-z]?)\b"
)


class ToolNotFoundError(RuntimeError):
    """Raised when a required CUDA toolchain binary (ptxas / cuobjdump) is missing from PATH."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ControlCode:
    stall: int
    yield_flag: bool          # True -> Y (bit 45 == 0), False -> !Y (bit 45 == 1)
    wr_barrier: int | None    # 0..5 when active, None otherwise
    rd_barrier: int | None    # 0..5 when active, None otherwise
    wait_mask: int            # 6-bit mask [57:52]
    wait_bits: int            # popcount(wait_mask)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SassInstruction:
    offset: int
    predicate: str
    opcode: str
    base_op: str
    operands: str
    raw_asm: str
    lo_word: int | None = None
    hi_word: int | None = None
    ctrl: ControlCode | None = None


@dataclass
class HotLoop:
    start_offset: str
    end_offset: str
    insns: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OccupancyInfo:
    arch: str
    threads_per_block: int
    warps_per_block: int
    regs_aligned: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    blk_per_sm: int
    blk_per_sm_regs: int
    blk_per_sm_smem: int
    blk_per_sm_warps: int
    limited_by: str
    theoretical_occ_pct: float
    next_tier_regs: int | None = None
    regs_to_next_tier: int | None = None
    next_tier_blk_per_sm: int | None = None
    next_tier_occ_pct: float | None = None
    smem_bytes_per_block: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> OccupancyInfo:
        return cls(**d)


@dataclass
class Finding:
    severity: Severity
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Finding:
        return cls(severity=d["severity"], code=d["code"], message=d["message"])


@dataclass
class KernelSassStats:
    raw_symbol: str
    display_name: str
    sass_sha256: str
    # 1. Resources & occupancy
    regs: int | None = None
    smem_bytes: int | None = None
    cmem_bytes: int | None = None
    stack_bytes: int | None = None
    spill_stores: int | None = None
    spill_loads: int | None = None
    barriers: int | None = None
    threads_per_block: int | None = None
    occupancy: OccupancyInfo | None = None
    # 2. Real spill
    ldl_count: int = 0
    stl_count: int = 0
    has_spill: bool = False
    # 3. Lowering quality
    total_insns: int = 0
    hot_loop_count: int = 0
    hot_loop_insns: int = 0
    hot_loops: list[HotLoop] = field(default_factory=list)
    mov_rr_total: int = 0
    mov_rr_hot: int = 0
    mov_rr_hot_breakdown: dict[str, int] = field(
        default_factory=lambda: {"hmma": 0, "collective_shfl": 0, "other": 0}
    )
    mov_rr_hot_cause: str | None = None
    compute_insns_hot: int = 0
    addr_insns_hot: int = 0
    uniform_insns_total: int = 0
    # 4. Memory hints
    ldgsts_total: int = 0
    ldgsts_ltc128b: int = 0
    reuse_operands: int = 0
    # 5. Control codes
    control_codes_available: bool = False
    avg_stall_total: float | None = None
    avg_stall_hot: float | None = None
    yield_total: int = 0
    no_yield_total: int = 0
    yield_hot: int = 0
    no_yield_hot: int = 0
    wr_barriers_hot: int = 0
    rd_barriers_hot: int = 0
    wait_insns_hot: int = 0
    # 6. Anti-bias ptxas guardrail
    cutlass_name_bias: bool = False
    # Automated findings
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_symbol": self.raw_symbol,
            "display_name": self.display_name,
            "sass_sha256": self.sass_sha256,
            "regs": self.regs,
            "smem_bytes": self.smem_bytes,
            "cmem_bytes": self.cmem_bytes,
            "stack_bytes": self.stack_bytes,
            "spill_stores": self.spill_stores,
            "spill_loads": self.spill_loads,
            "barriers": self.barriers,
            "threads_per_block": self.threads_per_block,
            "occupancy": self.occupancy.to_dict() if self.occupancy is not None else None,
            "ldl_count": self.ldl_count,
            "stl_count": self.stl_count,
            "has_spill": self.has_spill,
            "total_insns": self.total_insns,
            "hot_loop_count": self.hot_loop_count,
            "hot_loop_insns": self.hot_loop_insns,
            "hot_loops": [h.to_dict() for h in self.hot_loops],
            "mov_rr_total": self.mov_rr_total,
            "mov_rr_hot": self.mov_rr_hot,
            "mov_rr_hot_breakdown": dict(self.mov_rr_hot_breakdown),
            "mov_rr_hot_cause": self.mov_rr_hot_cause,
            "compute_insns_hot": self.compute_insns_hot,
            "addr_insns_hot": self.addr_insns_hot,
            "uniform_insns_total": self.uniform_insns_total,
            "ldgsts_total": self.ldgsts_total,
            "ldgsts_ltc128b": self.ldgsts_ltc128b,
            "reuse_operands": self.reuse_operands,
            "control_codes_available": self.control_codes_available,
            "avg_stall_total": self.avg_stall_total,
            "avg_stall_hot": self.avg_stall_hot,
            "yield_total": self.yield_total,
            "no_yield_total": self.no_yield_total,
            "yield_hot": self.yield_hot,
            "no_yield_hot": self.no_yield_hot,
            "wr_barriers_hot": self.wr_barriers_hot,
            "rd_barriers_hot": self.rd_barriers_hot,
            "wait_insns_hot": self.wait_insns_hot,
            "cutlass_name_bias": self.cutlass_name_bias,
            "findings": [f.to_dict() for f in self.findings],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KernelSassStats:
        occ = OccupancyInfo.from_dict(d["occupancy"]) if d.get("occupancy") else None
        loops = [HotLoop(**h) for h in d.get("hot_loops", [])]
        findings = [Finding.from_dict(f) for f in d.get("findings", [])]
        data = {k: v for k, v in d.items() if k not in ("occupancy", "hot_loops", "findings")}
        return cls(**data, occupancy=occ, hot_loops=loops, findings=findings)


@dataclass
class SassReport:
    artifact: str
    artifact_kind: Literal["ptx", "binary", "json"]
    arch: str | None
    kernels: list[KernelSassStats]
    schema_version: int = SCHEMA_VERSION

    @property
    def has_spill(self) -> bool:
        return any(k.has_spill for k in self.kernels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "artifact": self.artifact,
            "artifact_kind": self.artifact_kind,
            "arch": self.arch,
            "kernel_count": len(self.kernels),
            "has_spill": self.has_spill,
            "kernels": [k.to_dict() for k in self.kernels],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SassReport:
        if not isinstance(d, dict) or "kernels" not in d:
            raise ValueError("Invalid SASS report JSON: missing 'kernels'.")
        kernels = [KernelSassStats.from_dict(k) for k in d["kernels"]]
        return cls(
            artifact=str(d.get("artifact", "")),
            artifact_kind=d.get("artifact_kind", "json"),
            arch=d.get("arch"),
            kernels=kernels,
            schema_version=int(d.get("schema_version", SCHEMA_VERSION)),
        )


@dataclass
class KernelSassDiff:
    status: Literal["common", "added", "removed"]
    renamed: bool
    ref_raw_symbol: str | None
    cand_raw_symbol: str | None
    ref_display_name: str | None
    cand_display_name: str | None
    ref_sha256: str | None
    cand_sha256: str | None
    sass_identical: bool | None
    ref_regs: int | None
    cand_regs: int | None
    delta_regs: int | None
    ref_stack_bytes: int | None
    cand_stack_bytes: int | None
    delta_stack_bytes: int | None
    ref_ldl: int | None
    cand_ldl: int | None
    delta_ldl: int | None
    ref_stl: int | None
    cand_stl: int | None
    delta_stl: int | None
    ref_has_spill: bool | None
    cand_has_spill: bool | None
    ref_total_insns: int | None
    cand_total_insns: int | None
    delta_total_insns: int | None
    ref_hot_loop_insns: int | None
    cand_hot_loop_insns: int | None
    delta_hot_loop_insns: int | None
    ref_mov_rr_hot: int | None
    cand_mov_rr_hot: int | None
    delta_mov_rr_hot: int | None
    ref_ldgsts_total: int | None
    cand_ldgsts_total: int | None
    ref_ldgsts_ltc128b: int | None
    cand_ldgsts_ltc128b: int | None
    delta_ldgsts_ltc128b: int | None
    ref_yield_hot: int | None
    cand_yield_hot: int | None
    delta_yield_hot: int | None
    ref_avg_stall_hot: float | None
    cand_avg_stall_hot: float | None
    delta_avg_stall_hot: float | None
    ref_cutlass_bias: bool | None
    cand_cutlass_bias: bool | None
    findings_added: list[Finding] = field(default_factory=list)
    findings_resolved: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["findings_added"] = [f.to_dict() for f in self.findings_added]
        d["findings_resolved"] = [f.to_dict() for f in self.findings_resolved]
        return d


@dataclass
class SassDiff:
    ref_artifact: str
    cand_artifact: str
    ref_arch: str | None
    cand_arch: str | None
    kernels: list[KernelSassDiff]
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "ref_artifact": self.ref_artifact,
            "cand_artifact": self.cand_artifact,
            "ref_arch": self.ref_arch,
            "cand_arch": self.cand_arch,
            "kernels": [k.to_dict() for k in self.kernels],
        }


# ---------------------------------------------------------------------------
# Control codes, occupancy & demangling helpers
# ---------------------------------------------------------------------------

def decode_control_code(hi_word: int) -> ControlCode:
    """Decode Turing+/Ampere/Ada/Hopper/Blackwell 23-bit scheduling control code (bits [63:41])."""
    stall = (hi_word >> 41) & 0xF
    yield_flag = ((hi_word >> 45) & 0x1) == 0
    wr_raw = (hi_word >> 46) & 0x7
    rd_raw = (hi_word >> 49) & 0x7
    wait_mask = (hi_word >> 52) & 0x3F
    return ControlCode(
        stall=stall,
        yield_flag=yield_flag,
        wr_barrier=wr_raw if wr_raw < 6 else None,
        rd_barrier=rd_raw if rd_raw < 6 else None,
        wait_mask=wait_mask,
        wait_bits=wait_mask.bit_count(),
    )


def normalize_arch(arch: str | None) -> str | None:
    if not arch:
        return None
    m = re.match(r"^(sm_\d+)[a-z]?$", arch.strip().lower())
    return m.group(1) if m else arch.strip().lower()


def _cuobjdump_smem_includes_reserved(arch: str | None) -> bool:
    """cuobjdump reports the extra 1024 B runtime reserve on sm_90+ (ptxas does not)."""
    norm = normalize_arch(arch)
    match = re.fullmatch(r"sm_(\d+)", norm or "")
    return bool(match and int(match.group(1)) >= 90)


def compute_occupancy(
    regs: int | None,
    threads_per_block: int | None,
    arch: str | None,
    smem_bytes: int = 0,
    smem_includes_reserved: bool = False,
) -> OccupancyInfo | None:
    """Compute effective occupancy (regs + SMEM + warps + blocks) and next register tier cliff."""
    if regs is None or threads_per_block is None or threads_per_block <= 0 or regs < 0:
        return None
    norm = normalize_arch(arch)
    spec = ARCH_SPECS.get(norm or "")
    if spec is None:
        return None

    regs_per_sm = spec["regs_per_sm"]
    reg_alloc_unit = spec["reg_alloc_unit"]  # 256 regs/warp = 8 regs/thread
    warp_gran = spec["warp_alloc_granularity"]
    max_warps_per_sm = spec["max_warps_per_sm"]
    max_blocks_per_sm = spec["max_blocks_per_sm"]
    max_smem_per_sm = spec["max_smem_per_sm"]

    warps_per_block = math.ceil(threads_per_block / 32)
    blk_per_sm_warps = max_warps_per_sm // warps_per_block
    if blk_per_sm_warps <= 0:
        return None

    regs_per_thread_unit = reg_alloc_unit // 32  # 8

    def _raw_blocks_for_regs(r: int) -> int:
        if r <= 0:
            return max_blocks_per_sm
        r_aligned = math.ceil(r / regs_per_thread_unit) * regs_per_thread_unit
        regs_per_warp = r_aligned * 32
        warps_per_partition = (regs_per_sm // warp_gran) // regs_per_warp
        return (warps_per_partition * warp_gran) // warps_per_block

    raw_blk_regs = _raw_blocks_for_regs(regs)
    blk_per_sm_regs = min(max_blocks_per_sm, blk_per_sm_warps, raw_blk_regs)

    if smem_bytes and smem_bytes > 0:
        reserved = 0 if smem_includes_reserved else 1024
        eff_smem = ((smem_bytes + reserved + 127) // 128) * 128
        raw_blk_smem = max_smem_per_sm // eff_smem
        blk_per_sm_smem = min(max_blocks_per_sm, raw_blk_smem)
    else:
        eff_smem = None
        raw_blk_smem = None
        blk_per_sm_smem = max_blocks_per_sm

    non_reg_cap = min(blk_per_sm_smem, blk_per_sm_warps, max_blocks_per_sm)
    blk_per_sm = min(blk_per_sm_regs, non_reg_cap)
    occ_pct = round(100.0 * (blk_per_sm * warps_per_block) / max_warps_per_sm, 1)

    limiters: list[str] = []
    if regs > 0 and raw_blk_regs == blk_per_sm:
        limiters.append("regs")
    if raw_blk_smem is not None and raw_blk_smem == blk_per_sm:
        limiters.append("smem")
    if blk_per_sm_warps == blk_per_sm:
        limiters.append("warps")
    if max_blocks_per_sm == blk_per_sm:
        limiters.append("blocks")
    limited_by = "+".join(limiters) if limiters else "blocks"

    regs_aligned = math.ceil(regs / regs_per_thread_unit) * regs_per_thread_unit if regs > 0 else 0

    next_tier_regs: int | None = None
    regs_to_next: int | None = None
    next_tier_blk: int | None = None
    next_tier_occ: float | None = None

    # Only report a register tier gain if lowering regs actually increases effective blk_per_sm
    if blk_per_sm < non_reg_cap and regs > regs_per_thread_unit:
        start_tier = ((regs - 1) // regs_per_thread_unit) * regs_per_thread_unit
        for cand_r in range(start_tier, 0, -regs_per_thread_unit):
            cand_regs_blk = min(max_blocks_per_sm, blk_per_sm_warps, _raw_blocks_for_regs(cand_r))
            cand_eff_blk = min(cand_regs_blk, non_reg_cap)
            if cand_eff_blk > blk_per_sm:
                next_tier_regs = cand_r
                regs_to_next = regs - cand_r
                next_tier_blk = cand_eff_blk
                next_tier_occ = round(100.0 * (cand_eff_blk * warps_per_block) / max_warps_per_sm, 1)
                break

    return OccupancyInfo(
        arch=norm or "",
        threads_per_block=threads_per_block,
        warps_per_block=warps_per_block,
        regs_aligned=regs_aligned,
        max_warps_per_sm=max_warps_per_sm,
        max_blocks_per_sm=max_blocks_per_sm,
        blk_per_sm=blk_per_sm,
        blk_per_sm_regs=blk_per_sm_regs,
        blk_per_sm_smem=blk_per_sm_smem,
        blk_per_sm_warps=blk_per_sm_warps,
        limited_by=limited_by,
        theoretical_occ_pct=occ_pct,
        next_tier_regs=next_tier_regs,
        regs_to_next_tier=regs_to_next,
        next_tier_blk_per_sm=next_tier_blk,
        next_tier_occ_pct=next_tier_occ,
        smem_bytes_per_block=eff_smem,
    )


def _strip_cpp_signature(demangled: str) -> str:
    """Shorten a demangled C++ kernel signature while keeping template arguments."""
    s = demangled.strip()
    if s.startswith("void "):
        s = s[5:].strip()
    # Drop trailing top-level parameter list `(...)`
    if s.endswith(")"):
        depth = 0
        for idx in range(len(s) - 1, -1, -1):
            ch = s[idx]
            if ch == ")":
                depth += 1
            elif ch == "(":
                depth -= 1
                if depth == 0:
                    s = s[:idx].strip()
                    break
    return s or demangled


def _fallback_demangle_itanium(sym: str) -> str:
    """Minimal pure-Python fallback for Itanium C++ `_Z...` symbols when c++filt is unavailable."""
    if not sym.startswith("_Z"):
        return sym
    pos = 2
    nested = False
    if pos < len(sym) and sym[pos] == "N":
        nested = True
        pos += 1
    parts: list[str] = []
    while pos < len(sym) and sym[pos].isdigit():
        end_digits = pos
        while end_digits < len(sym) and sym[end_digits].isdigit():
            end_digits += 1
        length = int(sym[pos:end_digits])
        name = sym[end_digits : end_digits + length]
        if len(name) != length:
            break
        parts.append(name)
        pos = end_digits + length
        if not nested:
            break
    return "::".join(parts) if parts else sym


def demangle_symbols(symbols: Sequence[str]) -> dict[str, str]:
    """Derive human-readable display names for a batch of symbols (leaves C/Mojo symbols intact)."""
    result: dict[str, str] = {}
    mangled = [s for s in dict.fromkeys(symbols) if s.startswith("_Z")]
    for s in symbols:
        if not s.startswith("_Z"):
            result[s] = s

    if not mangled:
        return result

    cppfilt = shutil.which("c++filt")
    if cppfilt:
        try:
            proc = subprocess.run(
                [cppfilt],
                input="\n".join(mangled) + "\n",
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0:
                out_lines = proc.stdout.splitlines()
                if len(out_lines) == len(mangled):
                    for raw, dem in zip(mangled, out_lines):
                        result[raw] = _strip_cpp_signature(dem) if dem and dem != raw else raw
                    return result
        except (OSError, subprocess.SubprocessError):
            pass

    for raw in mangled:
        result[raw] = _fallback_demangle_itanium(raw)
    return result


# ---------------------------------------------------------------------------
# PTX header, ptxas -v, and cuobjdump parsers
# ---------------------------------------------------------------------------

def parse_ptx_metadata(ptx_text: str) -> tuple[str | None, dict[str, int]]:
    """Extract `.target sm_XX[a]` and per-entry `.reqntid`/`.maxntid` thread counts from PTX."""
    target_m = re.search(r"^\s*\.target\s+(sm_\d+[a-z]?)\b", ptx_text, re.MULTILINE)
    arch = target_m.group(1) if target_m else None

    threads_by_entry: dict[str, int] = {}
    entry_re = re.compile(
        r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$.]+)\s*\([^)]*\)(.*?)\{",
        re.MULTILINE | re.DOTALL,
    )
    ntid_re = re.compile(r"\.(reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
    for m in entry_re.finditer(ptx_text):
        sym = m.group(1)
        header_tail = m.group(2)
        found: dict[str, int] = {}
        for nm in ntid_re.finditer(header_tail):
            kind = nm.group(1)
            nx = int(nm.group(2))
            ny = int(nm.group(3)) if nm.group(3) else 1
            nz = int(nm.group(4)) if nm.group(4) else 1
            found[kind] = nx * ny * nz
        if "reqntid" in found:
            threads_by_entry[sym] = found["reqntid"]
        elif "maxntid" in found:
            threads_by_entry[sym] = found["maxntid"]

    return arch, threads_by_entry


def parse_ptxas_verbose(output: str) -> dict[str, dict[str, int]]:
    """Parse `ptxas -v` stderr/stdout into per-function resource dictionaries."""
    per_fn: dict[str, dict[str, int]] = {}
    current_fn: str | None = None

    comp_re = re.compile(r"Compiling entry function\s+'([^']+)'")
    prop_re = re.compile(r"Function properties for\s+(\S+)")
    spill_re = re.compile(
        r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
    )
    regs_re = re.compile(r"Used\s+(\d+)\s+registers\b")
    bar_re = re.compile(r"used\s+(\d+)\s+barriers?\b")
    smem_re = re.compile(r"(\d+)\s+bytes smem\b")
    cmem_re = re.compile(r"(\d+)\s+bytes cmem\[\d+\]")

    for line in output.splitlines():
        m = comp_re.search(line)
        if m:
            current_fn = m.group(1)
            per_fn.setdefault(current_fn, {})
            continue
        m = prop_re.search(line)
        if m:
            current_fn = m.group(1).rstrip(":")
            per_fn.setdefault(current_fn, {})
            continue
        if current_fn is None:
            continue

        entry = per_fn.setdefault(current_fn, {})
        m = spill_re.search(line)
        if m:
            entry["stack_bytes"] = int(m.group(1))
            entry["spill_stores"] = int(m.group(2))
            entry["spill_loads"] = int(m.group(3))
            continue

        m = regs_re.search(line)
        if m:
            entry["regs"] = int(m.group(1))
            bm = bar_re.search(line)
            if bm:
                entry["barriers"] = int(bm.group(1))
            sm = smem_re.search(line)
            entry["smem_bytes"] = int(sm.group(1)) if sm else entry.get("smem_bytes", 0)
            cmems = [int(x) for x in cmem_re.findall(line)]
            if cmems:
                entry["cmem_bytes"] = sum(cmems)

    return per_fn


def parse_resource_usage(output: str) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Parse `cuobjdump --dump-resource-usage` output into (archs_seen, per_fn_resources)."""
    archs: list[str] = []
    per_fn: dict[str, dict[str, int]] = {}
    current_fn: str | None = None

    fn_re = re.compile(r"^\s*Function\s+(\S+?)\s*:\s*$")
    kv_re = re.compile(r"\b(REG|STACK|SHARED|LOCAL|BAR|BARRIERS):(\d+)\b")
    cmem_re = re.compile(r"\bCONSTANT\[\d+\]:(\d+)\b")

    for line in output.splitlines():
        am = _ARCH_LINE_RE.match(line)
        if am:
            arch = am.group(1)
            if arch not in archs:
                archs.append(arch)
            current_fn = None
            continue
        fm = fn_re.match(line)
        if fm:
            current_fn = fm.group(1)
            per_fn.setdefault(current_fn, {})
            continue
        if current_fn is None:
            continue

        kvs = kv_re.findall(line)
        cmems = [int(x) for x in cmem_re.findall(line)]
        if kvs or cmems:
            entry = per_fn[current_fn]
            local_b = 0
            for k, v_s in kvs:
                v = int(v_s)
                if k == "REG":
                    entry["regs"] = v
                elif k == "STACK":
                    entry["stack_bytes"] = v
                elif k == "SHARED":
                    entry["smem_bytes"] = v
                elif k == "LOCAL":
                    local_b = v
                elif k in ("BAR", "BARRIERS"):
                    entry["barriers"] = v
            if local_b > 0 and entry.get("stack_bytes", 0) == 0:
                entry["stack_bytes"] = local_b
            if cmems:
                entry["cmem_bytes"] = sum(cmems)

    return archs, per_fn


def parse_sass_dump(text: str) -> tuple[list[str], list[tuple[str, str | None, list[SassInstruction]]]]:
    """Parse `cuobjdump --dump-sass` output.

    Returns ``(archs_seen, functions)`` where each function tuple is
    ``(raw_symbol, section_arch, instructions)``.
    """
    archs_seen: list[str] = []
    functions: list[tuple[str, str | None, list[SassInstruction]]] = []

    current_arch: str | None = None
    current_fn: str | None = None
    current_fn_arch: str | None = None
    current_insns: list[SassInstruction] = []

    def _flush() -> None:
        nonlocal current_fn, current_fn_arch, current_insns
        if current_fn is not None:
            functions.append((current_fn, current_fn_arch, current_insns))
            current_fn = None
            current_fn_arch = None
            current_insns = []

    lines = text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        am = _ARCH_LINE_RE.match(line)
        if am:
            arch = am.group(1)
            current_arch = arch
            if arch not in archs_seen:
                archs_seen.append(arch)
            i += 1
            continue

        fm = _FUNC_HDR_RE.match(line)
        if fm:
            _flush()
            current_fn = fm.group(1)
            current_fn_arch = current_arch
            i += 1
            continue

        if current_fn is not None:
            im = _INSN_LINE_RE.match(line)
            if im:
                offset = int(im.group(1), 16)
                raw_asm = im.group(2).strip()
                lo_word = int(im.group(3), 16) if im.group(3) else None
                hi_word: int | None = None
                if i + 1 < n:
                    hm = _HI_WORD_RE.match(lines[i + 1])
                    if hm:
                        hi_word = int(hm.group(1), 16)
                        i += 1

                asm_clean = raw_asm.rstrip(";").strip()
                # Strip optional legacy dual-issue braces `{ ... }`
                if asm_clean.startswith("{") and asm_clean.endswith("}"):
                    asm_clean = asm_clean[1:-1].strip()
                elif asm_clean.startswith("{"):
                    asm_clean = asm_clean[1:].strip()
                elif asm_clean.endswith("}"):
                    asm_clean = asm_clean[:-1].strip()

                predicate = ""
                pm = _PRED_RE.match(asm_clean)
                if pm:
                    predicate = pm.group(1)
                    rest = pm.group(2).strip()
                else:
                    rest = asm_clean

                parts = rest.split(None, 1)
                opcode = parts[0] if parts else ""
                operands = parts[1].strip() if len(parts) > 1 else ""
                base_op = opcode.split(".", 1)[0].upper() if opcode else ""

                ctrl = decode_control_code(hi_word) if hi_word is not None else None
                current_insns.append(
                    SassInstruction(
                        offset=offset,
                        predicate=predicate,
                        opcode=opcode,
                        base_op=base_op,
                        operands=operands,
                        raw_asm=raw_asm,
                        lo_word=lo_word,
                        hi_word=hi_word,
                        ctrl=ctrl,
                    )
                )
        i += 1

    _flush()
    return archs_seen, functions


# ---------------------------------------------------------------------------
# Kernel analysis, hot loops, findings
# ---------------------------------------------------------------------------

def _is_compute_op(base_op: str) -> bool:
    return base_op in _COMPUTE_BASE_OPS or base_op.startswith(("UTC", "GMMA", "WGMMA", "QGMMA"))


def _is_hot_loop_trigger(base_op: str) -> bool:
    return base_op in _HOT_LOOP_TRIGGER_OPS or base_op.startswith(("UTC", "GMMA", "WGMMA", "QGMMA"))


def _is_uniform_op(base_op: str) -> bool:
    return (
        (base_op.startswith("U") and not base_op.startswith("UTC"))
        or base_op in _UNIFORM_EXTRA_OPS
    )


def _is_mov_rr(insn: SassInstruction) -> bool:
    if insn.base_op != "MOV":
        return False
    body = f"{insn.opcode} {insn.operands}".strip()
    return _MOV_RR_RE.match(body) is not None


def _detect_hot_loops(insns: Sequence[SassInstruction]) -> tuple[list[HotLoop], set[int]]:
    """Detect backward-branch hot loops containing compute or load instructions.

    Overlapping/nested hot loops are merged so every hot-loop instruction is counted once.
    Returns ``(hot_loops, hot_instruction_indices)``.
    """
    raw_ranges: list[tuple[int, int]] = []
    for insn in insns:
        if insn.base_op != "BRA":
            continue
        hex_matches = _HEX_TOKEN_RE.findall(insn.operands)
        if not hex_matches:
            continue
        target = int(hex_matches[-1], 16)
        if target < insn.offset:
            raw_ranges.append((target, insn.offset))

    if not raw_ranges:
        return [], set()

    # Keep only backward loops containing at least one compute/load instruction
    qualifying: list[tuple[int, int]] = []
    for start_off, end_off in raw_ranges:
        if any(
            start_off <= insn.offset <= end_off and _is_hot_loop_trigger(insn.base_op)
            for insn in insns
        ):
            qualifying.append((start_off, end_off))

    if not qualifying:
        return [], set()

    # Merge overlapping or nested intervals
    qualifying.sort()
    merged: list[tuple[int, int]] = [qualifying[0]]
    for s, e in qualifying[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    hot_indices: set[int] = set()
    loops: list[HotLoop] = []
    for s, e in merged:
        cnt = 0
        for idx, insn in enumerate(insns):
            if s <= insn.offset <= e:
                hot_indices.add(idx)
                cnt += 1
        if cnt > 0:
            loops.append(HotLoop(start_offset=f"0x{s:04x}", end_offset=f"0x{e:04x}", insns=cnt))

    return loops, hot_indices


def _normalized_sass_sha256(raw_symbol: str, insns: Sequence[SassInstruction]) -> str:
    """Compute 16-char hex SHA-256 over normalized instruction text (no offsets/hex/symbol)."""
    norm_lines: list[str] = []
    for insn in insns:
        text = insn.raw_asm.rstrip(";").strip()
        if raw_symbol:
            text = text.replace(raw_symbol, "<ENTRY>")
        text = re.sub(r"\s+", " ", text)
        norm_lines.append(text)
    payload = "\n".join(norm_lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _classify_hot_mov_rr(
    insns: Sequence[SassInstruction], hot_idx: set[int], hot_loops: Sequence[HotLoop]
) -> tuple[dict[str, int], str]:
    """Attribute hot MOV R,R copies to nearby collective/shuffle or matrix context."""
    breakdown = {"hmma": 0, "collective_shfl": 0, "other": 0}
    ranges = [(int(loop.start_offset, 16), int(loop.end_offset, 16)) for loop in hot_loops]

    def _kind(insn: SassInstruction) -> str | None:
        op = insn.base_op.upper()
        if op in {"WARPSYNC", "ENDCOLLECTIVE", "SHFL"} or op.startswith("SHFL"):
            return "collective_shfl"
        if op in {"HMMA", "IMMA", "LDSM"} or op.startswith(("QGMMA", "UMMA")):
            return "hmma"
        return None

    for idx, insn in enumerate(insns):
        if idx not in hot_idx or not _is_mov_rr(insn):
            continue
        nearby = {_kind(insns[j]) for j in range(max(0, idx - 3), min(len(insns), idx + 4))}
        nearby.discard(None)
        if len(nearby) == 1:
            category = next(iter(nearby))
        else:
            loop_range = next((r for r in ranges if r[0] <= insn.offset <= r[1]), None)
            if loop_range is None:
                category = "other"
            else:
                loop_kinds = {
                    _kind(candidate)
                    for candidate in insns
                    if loop_range[0] <= candidate.offset <= loop_range[1]
                }
                loop_kinds.discard(None)
                category = next(iter(loop_kinds)) if len(loop_kinds) == 1 else "other"
        breakdown[category] += 1

    total = sum(breakdown.values())
    if total == 0:
        return breakdown, "other"
    dominant, count = max(breakdown.items(), key=lambda item: item[1])
    return breakdown, dominant if count / total >= 0.60 else "mixed"


def _build_findings(k: KernelSassStats) -> list[Finding]:
    findings: list[Finding] = []

    if k.has_spill:
        details: list[str] = []
        if (k.stack_bytes or 0) > 0:
            details.append(f"stack={k.stack_bytes}B")
        if (k.spill_stores or 0) > 0 or (k.spill_loads or 0) > 0:
            details.append(f"spill_st={k.spill_stores or 0}B/ld={k.spill_loads or 0}B")
        if k.ldl_count > 0 or k.stl_count > 0:
            details.append(f"LDL={k.ldl_count}/STL={k.stl_count}")
        findings.append(
            Finding(
                severity="ERROR",
                code="spill",
                message=f"Local-memory spill detected ({', '.join(details)}).",
            )
        )

    if k.cutlass_name_bias:
        findings.append(
            Finding(
                severity="WARNING",
                code="cutlass_bias",
                message=(
                    "Symbol contains lowercase 'cutlass': ptxas triggers a distinct SASS lowering pass "
                    "on this literal substring (avoid for unbiased A/B benchmarks)."
                ),
            )
        )

    if k.hot_loop_insns > 0 and k.mov_rr_hot >= 8:
        pct = 100.0 * k.mov_rr_hot / k.hot_loop_insns
        if pct >= 10.0:
            breakdown = k.mov_rr_hot_breakdown
            counts = (
                f"hmma={breakdown.get('hmma', 0)}, "
                f"collective_shfl={breakdown.get('collective_shfl', 0)}, "
                f"other={breakdown.get('other', 0)}"
            )
            if k.mov_rr_hot_cause == "collective_shfl":
                diagnosis = (
                    "register staging around WARPSYNC.COLLECTIVE/SHFL (e.g. unrolled warp "
                    "reductions or top-k on sm_121; reduce #pragma unroll or revisit the shuffle scheme)."
                )
            elif k.mov_rr_hot_cause == "hmma":
                diagnosis = (
                    "HMMA accumulator coalescing; simplify accumulator live ranges or static unrolling."
                )
            else:
                diagnosis = f"mixed/generic register-copy context ({counts}); no specific HMMA attribution."
            findings.append(
                Finding(
                    severity="WARNING",
                    code="mov_rr_hot",
                    message=(
                        f"High register-to-register MOV density in hot loop: "
                        f"{k.mov_rr_hot}/{k.hot_loop_insns} insns ({pct:.1f}%), "
                        f"{diagnosis}"
                    ),
                )
            )

    if k.ldgsts_total > 0 and k.ldgsts_ltc128b < k.ldgsts_total:
        missing = k.ldgsts_total - k.ldgsts_ltc128b
        findings.append(
            Finding(
                severity="WARNING",
                code="ldgsts_no_ltc128b",
                message=(
                    f"{missing}/{k.ldgsts_total} LDGSTS instructions lack .LTC128B cache hint "
                    "(consider cp.async ... L2::128B)."
                ),
            )
        )

    occ = k.occupancy
    if occ is not None and occ.regs_to_next_tier is not None and 1 <= occ.regs_to_next_tier <= 4:
        findings.append(
            Finding(
                severity="INFO",
                code="near_reg_tier",
                message=(
                    f"Within {occ.regs_to_next_tier} regs of next occupancy tier "
                    f"({k.regs} -> {occ.next_tier_regs} regs: "
                    f"{occ.blk_per_sm} -> {occ.next_tier_blk_per_sm} blk/SM, "
                    f"{occ.theoretical_occ_pct:.1f}% -> {occ.next_tier_occ_pct:.1f}% occ)."
                ),
            )
        )

    return findings


def analyze_kernel(
    raw_symbol: str,
    display_name: str,
    insns: Sequence[SassInstruction],
    *,
    resources: dict[str, int] | None = None,
    arch: str | None = None,
    threads_per_block: int | None = None,
    smem_includes_reserved: bool = False,
) -> KernelSassStats:
    """Compute all 6 metric families and findings for a single parsed kernel."""
    res = resources or {}
    regs = res.get("regs")
    smem_bytes = res.get("smem_bytes")
    cmem_bytes = res.get("cmem_bytes")
    stack_bytes = res.get("stack_bytes")
    spill_stores = res.get("spill_stores")
    spill_loads = res.get("spill_loads")
    barriers = res.get("barriers")

    hot_loops, hot_idx = _detect_hot_loops(insns)
    sha = _normalized_sass_sha256(raw_symbol, insns)

    ldl_count = 0
    stl_count = 0
    mov_rr_total = 0
    mov_rr_hot = 0
    compute_insns_hot = 0
    addr_insns_hot = 0
    uniform_insns_total = 0
    ldgsts_total = 0
    ldgsts_ltc128b = 0
    reuse_operands = 0

    stall_sum_total = 0
    stall_n_total = 0
    stall_sum_hot = 0
    stall_n_hot = 0
    yield_total = 0
    no_yield_total = 0
    yield_hot = 0
    no_yield_hot = 0
    wr_barriers_hot = 0
    rd_barriers_hot = 0
    wait_insns_hot = 0

    for idx, insn in enumerate(insns):
        in_hot = idx in hot_idx
        bop = insn.base_op

        if bop == "LDL":
            ldl_count += 1
        elif bop == "STL":
            stl_count += 1

        if _is_mov_rr(insn):
            mov_rr_total += 1
            if in_hot:
                mov_rr_hot += 1

        if in_hot:
            if _is_compute_op(bop):
                compute_insns_hot += 1
            if bop in _ADDR_BASE_OPS:
                addr_insns_hot += 1

        if _is_uniform_op(bop):
            uniform_insns_total += 1

        if bop == "LDGSTS":
            ldgsts_total += 1
            if ".LTC128B" in insn.opcode.upper():
                ldgsts_ltc128b += 1

        reuse_operands += insn.raw_asm.count(".reuse")

        if insn.ctrl is not None:
            c = insn.ctrl
            stall_sum_total += c.stall
            stall_n_total += 1
            if c.yield_flag:
                yield_total += 1
            else:
                no_yield_total += 1
            if in_hot:
                stall_sum_hot += c.stall
                stall_n_hot += 1
                if c.yield_flag:
                    yield_hot += 1
                else:
                    no_yield_hot += 1
                if c.wr_barrier is not None:
                    wr_barriers_hot += 1
                if c.rd_barrier is not None:
                    rd_barriers_hot += 1
                if c.wait_mask != 0:
                    wait_insns_hot += 1

    mov_rr_hot_breakdown, mov_rr_hot_cause = _classify_hot_mov_rr(insns, hot_idx, hot_loops)

    has_spill = (
        (stack_bytes or 0) > 0
        or (spill_stores or 0) > 0
        or (spill_loads or 0) > 0
        or ldl_count > 0
        or stl_count > 0
    )

    occ = compute_occupancy(
        regs,
        threads_per_block,
        arch,
        smem_bytes=smem_bytes or 0,
        smem_includes_reserved=smem_includes_reserved,
    )
    ctrl_avail = stall_n_total > 0

    stats = KernelSassStats(
        raw_symbol=raw_symbol,
        display_name=display_name,
        sass_sha256=sha,
        regs=regs,
        smem_bytes=smem_bytes,
        cmem_bytes=cmem_bytes,
        stack_bytes=stack_bytes,
        spill_stores=spill_stores,
        spill_loads=spill_loads,
        barriers=barriers,
        threads_per_block=threads_per_block,
        occupancy=occ,
        ldl_count=ldl_count,
        stl_count=stl_count,
        has_spill=has_spill,
        total_insns=len(insns),
        hot_loop_count=len(hot_loops),
        hot_loop_insns=len(hot_idx),
        hot_loops=hot_loops,
        mov_rr_total=mov_rr_total,
        mov_rr_hot=mov_rr_hot,
        mov_rr_hot_breakdown=mov_rr_hot_breakdown,
        mov_rr_hot_cause=mov_rr_hot_cause,
        compute_insns_hot=compute_insns_hot,
        addr_insns_hot=addr_insns_hot,
        uniform_insns_total=uniform_insns_total,
        ldgsts_total=ldgsts_total,
        ldgsts_ltc128b=ldgsts_ltc128b,
        reuse_operands=reuse_operands,
        control_codes_available=ctrl_avail,
        avg_stall_total=round(stall_sum_total / stall_n_total, 2) if stall_n_total > 0 else None,
        avg_stall_hot=round(stall_sum_hot / stall_n_hot, 2) if stall_n_hot > 0 else None,
        yield_total=yield_total,
        no_yield_total=no_yield_total,
        yield_hot=yield_hot,
        no_yield_hot=no_yield_hot,
        wr_barriers_hot=wr_barriers_hot,
        rd_barriers_hot=rd_barriers_hot,
        wait_insns_hot=wait_insns_hot,
        cutlass_name_bias=("cutlass" in raw_symbol),
    )
    stats.findings = _build_findings(stats)
    return stats


# ---------------------------------------------------------------------------
# Artifact orchestration
# ---------------------------------------------------------------------------

def _require_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise ToolNotFoundError(
            f"{name} not found in PATH (install CUDA Toolkit or add its bin/ directory to PATH)."
        )
    return found


def _run_cmd(argv: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"{argv[0]} exited with code {proc.returncode}: {detail}")
    return proc


def analyze_sass_text(
    sass_text: str,
    *,
    artifact: str = "<memory>",
    artifact_kind: Literal["ptx", "binary", "json"] = "binary",
    arch: str | None = None,
    resources_by_fn: dict[str, dict[str, int]] | None = None,
    kernels_regex: str | None = None,
    threads_per_block: int | None = None,
    threads_by_fn: dict[str, int] | None = None,
    smem_includes_reserved: bool = False,
) -> SassReport:
    """Analyze already-dumped `cuobjdump --dump-sass` text into a `SassReport`."""
    archs_seen, functions = parse_sass_dump(sass_text)

    if arch is None and len(archs_seen) > 1:
        raise ValueError(
            f"Multiple GPU architectures found in {artifact}: {', '.join(archs_seen)}. "
            "Pass --arch <sm_XX> to select one."
        )

    resolved_arch = arch or (archs_seen[0] if archs_seen else None)
    if not functions:
        arch_hint = f" for arch {arch}" if arch else ""
        raise ValueError(f"No CUDA kernel functions found in {artifact}{arch_hint}.")

    # Filter functions matching requested arch when multiple sections appeared
    if arch is not None:
        norm_req = arch.strip().lower()
        matching_arch = [
            fn for fn in functions if fn[1] is None or fn[1].lower() == norm_req
        ]
        if matching_arch:
            functions = matching_arch

    raw_symbols = [fn[0] for fn in functions]
    display_map = demangle_symbols(raw_symbols)
    res_map = resources_by_fn or {}
    t_map = threads_by_fn or {}

    rx: re.Pattern[str] | None = None
    if kernels_regex is not None:
        try:
            rx = re.compile(kernels_regex)
        except re.error as exc:
            raise ValueError(f"Invalid --kernels regex {kernels_regex!r}: {exc}") from exc

    kernels: list[KernelSassStats] = []
    for raw_sym, fn_arch, insns in functions:
        disp = display_map.get(raw_sym, raw_sym)
        if rx is not None and not (rx.search(raw_sym) or rx.search(disp)):
            continue
        k_threads = threads_per_block if threads_per_block is not None else t_map.get(raw_sym)
        k_stats = analyze_kernel(
            raw_sym,
            disp,
            insns,
            resources=res_map.get(raw_sym),
            arch=fn_arch or resolved_arch,
            threads_per_block=k_threads,
            smem_includes_reserved=smem_includes_reserved,
        )
        kernels.append(k_stats)

    if rx is not None and not kernels:
        sample = ", ".join(display_map.get(s, s) for s in raw_symbols[:6])
        more = f" (+{len(raw_symbols) - 6} more)" if len(raw_symbols) > 6 else ""
        raise ValueError(
            f"No kernel matched --kernels {kernels_regex!r} in {artifact} "
            f"(available: {sample}{more})."
        )

    return SassReport(
        artifact=artifact,
        artifact_kind=artifact_kind,
        arch=resolved_arch,
        kernels=kernels,
    )


def analyze_artifact(
    path: str | Path,
    *,
    arch: str | None = None,
    kernels_regex: str | None = None,
    threads_per_block: int | None = None,
    ptxas_args: Sequence[str] | None = None,
) -> SassReport:
    """Audit a `.ptx`, `.cubin`, fatbin, or CUDA executable on CPU."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Artifact not found: {p}")

    if p.suffix.lower() == ".ptx":
        ptx_text = p.read_text(encoding="utf-8")
        ptx_arch, threads_by_fn = parse_ptx_metadata(ptx_text)
        resolved_arch = arch or ptx_arch
        if not resolved_arch:
            raise ValueError(
                f"Could not detect '.target sm_XX' in {p.name}; pass --arch <sm_XX>."
            )

        ptxas_bin = _require_tool("ptxas")
        cuobjdump_bin = _require_tool("cuobjdump")

        with tempfile.TemporaryDirectory(prefix="infer_gpu_sass_") as tmpdir:
            cubin_path = Path(tmpdir) / f"{p.stem}.cubin"
            ptxas_cmd = [
                ptxas_bin,
                "-v",
                "-O3",
                f"-arch={resolved_arch}",
                *(list(ptxas_args) if ptxas_args else []),
                str(p),
                "-o",
                str(cubin_path),
            ]
            ptxas_proc = _run_cmd(ptxas_cmd)
            res_by_fn = parse_ptxas_verbose(
                (ptxas_proc.stderr or "") + "\n" + (ptxas_proc.stdout or "")
            )
            sass_proc = _run_cmd([cuobjdump_bin, "--dump-sass", str(cubin_path)])

        return analyze_sass_text(
            sass_proc.stdout,
            artifact=str(p),
            artifact_kind="ptx",
            arch=resolved_arch,
            resources_by_fn=res_by_fn,
            kernels_regex=kernels_regex,
            threads_per_block=threads_per_block,
            threads_by_fn=threads_by_fn,
        )

    # CUDA binary / fatbin / .cubin
    cuobjdump_bin = _require_tool("cuobjdump")
    arch_flags = ["-arch", arch] if arch else []

    res_proc = _run_cmd([cuobjdump_bin, *arch_flags, "--dump-resource-usage", str(p)])
    res_archs, res_by_fn = parse_resource_usage(res_proc.stdout)
    if arch is None and len(res_archs) > 1:
        raise ValueError(
            f"Multiple GPU architectures found in {p.name}: {', '.join(res_archs)}. "
            "Pass --arch <sm_XX> to select one."
        )

    sass_proc = _run_cmd([cuobjdump_bin, *arch_flags, "--dump-sass", str(p)])
    return analyze_sass_text(
        sass_proc.stdout,
        artifact=str(p),
        artifact_kind="binary",
        arch=arch or (res_archs[0] if res_archs else None),
        resources_by_fn=res_by_fn,
        kernels_regex=kernels_regex,
        threads_per_block=threads_per_block,
        smem_includes_reserved=_cuobjdump_smem_includes_reserved(
            arch or (res_archs[0] if res_archs else None)
        ),
    )


def load_report_json(path: str | Path) -> SassReport:
    """Load a `SassReport` previously exported by `infer-gpu sass show --json`."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"SASS JSON report not found: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"SASS JSON report is empty: {p}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {p}: {exc}") from exc
    return SassReport.from_dict(data)


def load_or_analyze(
    path: str | Path,
    *,
    arch: str | None = None,
    kernels_regex: str | None = None,
    threads_per_block: int | None = None,
    ptxas_args: Sequence[str] | None = None,
) -> SassReport:
    """Auto-dispatch `.json` reports vs live binaries / `.cubin` / `.ptx`."""
    p = Path(path).expanduser()
    if p.suffix.lower() == ".json":
        rep = load_report_json(p)
        if kernels_regex is not None:
            try:
                rx = re.compile(kernels_regex)
            except re.error as exc:
                raise ValueError(f"Invalid --kernels regex {kernels_regex!r}: {exc}") from exc
            filtered = [
                k for k in rep.kernels if rx.search(k.raw_symbol) or rx.search(k.display_name)
            ]
            if not filtered:
                raise ValueError(f"No kernel matched --kernels {kernels_regex!r} in {p}.")
            rep = SassReport(
                artifact=rep.artifact,
                artifact_kind=rep.artifact_kind,
                arch=rep.arch,
                kernels=filtered,
                schema_version=rep.schema_version,
            )
        return rep
    return analyze_artifact(
        p,
        arch=arch,
        kernels_regex=kernels_regex,
        threads_per_block=threads_per_block,
        ptxas_args=ptxas_args,
    )


# ---------------------------------------------------------------------------
# Diff engine
# ---------------------------------------------------------------------------

def _delta_int(a: int | None, b: int | None) -> int | None:
    return (b - a) if (a is not None and b is not None) else None


def _delta_float(a: float | None, b: float | None) -> float | None:
    return round(b - a, 2) if (a is not None and b is not None) else None


def _diff_pair(
    a: KernelSassStats | None,
    b: KernelSassStats | None,
    *,
    renamed: bool = False,
) -> KernelSassDiff:
    status: Literal["common", "added", "removed"]
    if a is not None and b is not None:
        status = "common"
    elif a is not None:
        status = "removed"
    else:
        status = "added"

    a_f_keys = {(f.severity, f.code) for f in (a.findings if a else [])}
    b_f_keys = {(f.severity, f.code) for f in (b.findings if b else [])}
    findings_added = [f for f in (b.findings if b else []) if (f.severity, f.code) not in a_f_keys]
    findings_resolved = [f for f in (a.findings if a else []) if (f.severity, f.code) not in b_f_keys]

    return KernelSassDiff(
        status=status,
        renamed=renamed,
        ref_raw_symbol=a.raw_symbol if a else None,
        cand_raw_symbol=b.raw_symbol if b else None,
        ref_display_name=a.display_name if a else None,
        cand_display_name=b.display_name if b else None,
        ref_sha256=a.sass_sha256 if a else None,
        cand_sha256=b.sass_sha256 if b else None,
        sass_identical=(a.sass_sha256 == b.sass_sha256) if (a and b) else None,
        ref_regs=a.regs if a else None,
        cand_regs=b.regs if b else None,
        delta_regs=_delta_int(a.regs if a else None, b.regs if b else None),
        ref_stack_bytes=a.stack_bytes if a else None,
        cand_stack_bytes=b.stack_bytes if b else None,
        delta_stack_bytes=_delta_int(a.stack_bytes if a else None, b.stack_bytes if b else None),
        ref_ldl=a.ldl_count if a else None,
        cand_ldl=b.ldl_count if b else None,
        delta_ldl=_delta_int(a.ldl_count if a else None, b.ldl_count if b else None),
        ref_stl=a.stl_count if a else None,
        cand_stl=b.stl_count if b else None,
        delta_stl=_delta_int(a.stl_count if a else None, b.stl_count if b else None),
        ref_has_spill=a.has_spill if a else None,
        cand_has_spill=b.has_spill if b else None,
        ref_total_insns=a.total_insns if a else None,
        cand_total_insns=b.total_insns if b else None,
        delta_total_insns=_delta_int(a.total_insns if a else None, b.total_insns if b else None),
        ref_hot_loop_insns=a.hot_loop_insns if a else None,
        cand_hot_loop_insns=b.hot_loop_insns if b else None,
        delta_hot_loop_insns=_delta_int(
            a.hot_loop_insns if a else None, b.hot_loop_insns if b else None
        ),
        ref_mov_rr_hot=a.mov_rr_hot if a else None,
        cand_mov_rr_hot=b.mov_rr_hot if b else None,
        delta_mov_rr_hot=_delta_int(a.mov_rr_hot if a else None, b.mov_rr_hot if b else None),
        ref_ldgsts_total=a.ldgsts_total if a else None,
        cand_ldgsts_total=b.ldgsts_total if b else None,
        ref_ldgsts_ltc128b=a.ldgsts_ltc128b if a else None,
        cand_ldgsts_ltc128b=b.ldgsts_ltc128b if b else None,
        delta_ldgsts_ltc128b=_delta_int(
            a.ldgsts_ltc128b if a else None, b.ldgsts_ltc128b if b else None
        ),
        ref_yield_hot=a.yield_hot if a else None,
        cand_yield_hot=b.yield_hot if b else None,
        delta_yield_hot=_delta_int(a.yield_hot if a else None, b.yield_hot if b else None),
        ref_avg_stall_hot=a.avg_stall_hot if a else None,
        cand_avg_stall_hot=b.avg_stall_hot if b else None,
        delta_avg_stall_hot=_delta_float(
            a.avg_stall_hot if a else None, b.avg_stall_hot if b else None
        ),
        ref_cutlass_bias=a.cutlass_name_bias if a else None,
        cand_cutlass_bias=b.cutlass_name_bias if b else None,
        findings_added=findings_added,
        findings_resolved=findings_resolved,
    )


def diff_reports(ref: SassReport, cand: SassReport) -> SassDiff:
    """Compare two `SassReport`s, matching by raw_symbol, display_name, or 1-vs-1 rename."""
    pairs: list[tuple[KernelSassStats | None, KernelSassStats | None, bool]] = []
    used_ref: set[int] = set()
    used_cand: set[int] = set()

    # Pass 1: exact raw_symbol match
    cand_by_raw: dict[str, list[int]] = {}
    for j, k in enumerate(cand.kernels):
        cand_by_raw.setdefault(k.raw_symbol, []).append(j)

    for i, rk in enumerate(ref.kernels):
        matches = [j for j in cand_by_raw.get(rk.raw_symbol, []) if j not in used_cand]
        if matches:
            j = matches[0]
            used_ref.add(i)
            used_cand.add(j)
            pairs.append((rk, cand.kernels[j], False))

    # Pass 2: display_name match for remaining kernels
    cand_by_disp: dict[str, list[int]] = {}
    for j, k in enumerate(cand.kernels):
        if j not in used_cand:
            cand_by_disp.setdefault(k.display_name, []).append(j)

    for i, rk in enumerate(ref.kernels):
        if i in used_ref:
            continue
        matches = [j for j in cand_by_disp.get(rk.display_name, []) if j not in used_cand]
        if matches:
            j = matches[0]
            used_ref.add(i)
            used_cand.add(j)
            pairs.append((rk, cand.kernels[j], False))

    # Pass 3: 1-vs-1 auto-pairing for renamed single kernels (e.g. base vs cutlass_...)
    rem_ref = [i for i in range(len(ref.kernels)) if i not in used_ref]
    rem_cand = [j for j in range(len(cand.kernels)) if j not in used_cand]
    if len(rem_ref) == 1 and len(rem_cand) == 1:
        pairs.append((ref.kernels[rem_ref[0]], cand.kernels[rem_cand[0]], True))
        used_ref.add(rem_ref[0])
        used_cand.add(rem_cand[0])
    else:
        for i in rem_ref:
            pairs.append((ref.kernels[i], None, False))
        for j in rem_cand:
            pairs.append((None, cand.kernels[j], False))

    rows = [_diff_pair(a, b, renamed=ren) for a, b, ren in pairs]
    return SassDiff(
        ref_artifact=ref.artifact,
        cand_artifact=cand.artifact,
        ref_arch=ref.arch,
        cand_arch=cand.arch,
        kernels=rows,
    )


# ---------------------------------------------------------------------------
# Compact text formatters
# ---------------------------------------------------------------------------

def _fmt_opt_int(v: int | None) -> str:
    return "-" if v is None else str(v)


def format_report(report: SassReport) -> str:
    """Format a compact 1-line-per-kernel table plus actionable findings."""
    arch_s = report.arch or "unknown"
    lines: list[str] = [
        f"SASS audit: {report.artifact}  (arch={arch_s}, kernels={len(report.kernels)})",
        f"{'regs':>4} {'spill(stk/ld/st)':>16} {'insns(hot)':>11} {'movRR':>5} "
        f"{'LTC128B':>7} {'Y%':>5} {'occ/tier':>15} {'bias':>4}  kernel",
    ]

    for k in report.kernels:
        stk = k.stack_bytes if k.stack_bytes is not None else 0
        spill_s = f"{stk}/{k.ldl_count}/{k.stl_count}"
        if k.has_spill:
            spill_s = "!" + spill_s
        insns_s = f"{k.total_insns}({k.hot_loop_insns})"
        ltc_s = f"{k.ldgsts_ltc128b}/{k.ldgsts_total}" if k.ldgsts_total > 0 else "-"

        if k.control_codes_available:
            y_den = (k.yield_hot + k.no_yield_hot) if k.hot_loop_insns > 0 else (k.yield_total + k.no_yield_total)
            y_num = k.yield_hot if k.hot_loop_insns > 0 else k.yield_total
            y_s = f"{(100.0 * y_num / y_den):.0f}%" if y_den > 0 else "-"
        else:
            y_s = "-"

        if k.occupancy is not None:
            o = k.occupancy
            if o.regs_to_next_tier is not None:
                tag = f"(-{o.regs_to_next_tier})"
            elif "smem" in o.limited_by:
                tag = "(smem)"
            elif o.limited_by in ("warps", "blocks"):
                tag = f"({o.limited_by})"
            else:
                tag = "(max)"
            occ_s = f"{o.blk_per_sm}b/{o.theoretical_occ_pct:.0f}%{tag}"
        else:
            occ_s = "-"

        bias_s = "YES" if k.cutlass_name_bias else "-"
        lines.append(
            f"{_fmt_opt_int(k.regs):>4} {spill_s:>16} {insns_s:>11} {k.mov_rr_hot:>5} "
            f"{ltc_s:>7} {y_s:>5} {occ_s:>15} {bias_s:>4}  {k.display_name[:64]}"
        )

    finding_lines: list[str] = []
    for k in report.kernels:
        if not k.findings:
            continue
        finding_lines.append(f"  {k.display_name[:72]}:")
        for f in k.findings:
            finding_lines.append(f"    [{f.severity}] ({f.code}) {f.message}")

    if finding_lines:
        lines.append("\nFindings:")
        lines.extend(finding_lines)

    return "\n".join(lines)


def _fmt_pair_int(a: int | None, b: int | None) -> str:
    if a is None and b is None:
        return "-"
    if a is None:
        return f"->{b}"
    if b is None:
        return f"{a}->-"
    if a == b:
        return str(a)
    return f"{a}->{b}"


def format_diff(diff: SassDiff) -> str:
    """Format a compact differential table plus findings evolution."""
    arch_s = diff.ref_arch if diff.ref_arch == diff.cand_arch else f"{diff.ref_arch}->{diff.cand_arch}"
    lines: list[str] = [
        f"SASS diff: {diff.ref_artifact}  vs  {diff.cand_artifact}  (arch={arch_s})",
        f"{'regs':>7} {'spill':>11} {'insns':>10} {'hot':>9} {'movRR':>7} "
        f"{'LTC128B':>9} {'Y_hot':>7} {'sha':>5}  kernel",
    ]

    for r in diff.kernels:
        def _sp(has_sp: bool | None, stk: int | None, ldl: int | None, stl: int | None) -> str:
            if has_sp is None:
                return "-"
            if not has_sp:
                return "0"
            return f"!{stk or 0}/{ldl or 0}/{stl or 0}"

        sp_a = _sp(r.ref_has_spill, r.ref_stack_bytes, r.ref_ldl, r.ref_stl)
        sp_b = _sp(r.cand_has_spill, r.cand_stack_bytes, r.cand_ldl, r.cand_stl)
        spill_s = sp_a if sp_a == sp_b else f"{sp_a}->{sp_b}"

        ltc_s = _fmt_pair_int(r.ref_ldgsts_ltc128b, r.cand_ldgsts_ltc128b)
        sha_s = "-" if r.sass_identical is None else ("same" if r.sass_identical else "DIFF")

        if r.renamed:
            a_name = r.ref_display_name or r.ref_raw_symbol or ""
            b_name = r.cand_display_name or r.cand_raw_symbol or ""
            if len(a_name) + len(b_name) + 14 > 68:
                a_name = a_name[:26] + ("…" if len(a_name) > 26 else "")
                b_name = b_name[:26] + ("…" if len(b_name) > 26 else "")
            name_s = f"{a_name} -> {b_name} [renamed]"
        elif r.status == "common":
            raw_n = r.cand_display_name or r.ref_display_name or ""
            name_s = raw_n[:64]
        else:
            raw_n = r.ref_display_name or r.cand_display_name or ""
            name_s = f"{raw_n[:54]} [{r.status}]"

        lines.append(
            f"{_fmt_pair_int(r.ref_regs, r.cand_regs):>7} {spill_s:>11} "
            f"{_fmt_pair_int(r.ref_total_insns, r.cand_total_insns):>10} "
            f"{_fmt_pair_int(r.ref_hot_loop_insns, r.cand_hot_loop_insns):>9} "
            f"{_fmt_pair_int(r.ref_mov_rr_hot, r.cand_mov_rr_hot):>7} "
            f"{ltc_s:>9} {_fmt_pair_int(r.ref_yield_hot, r.cand_yield_hot):>7} "
            f"{sha_s:>5}  {name_s}"
        )

    f_lines: list[str] = []
    for r in diff.kernels:
        if not r.findings_added and not r.findings_resolved:
            continue
        label = r.cand_display_name or r.ref_display_name or ""
        f_lines.append(f"  {label[:72]}:")
        for f in r.findings_resolved:
            f_lines.append(f"    [-] [{f.severity}] ({f.code}) {f.message}")
        for f in r.findings_added:
            f_lines.append(f"    [+] [{f.severity}] ({f.code}) {f.message}")

    if f_lines:
        lines.append("\nFindings evolution:")
        lines.extend(f_lines)

    return "\n".join(lines)
