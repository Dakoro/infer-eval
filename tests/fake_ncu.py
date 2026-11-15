"""Stand-in for the `ncu` CLI: profile (writes a report) and --import --csv --page raw."""

import os
import sys
from pathlib import Path

RAW = """==PROF== Connected to process
"ID","Process ID","Process Name","Kernel Name","gpu__time_duration.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","lts__throughput.avg.pct_of_peak_sustained_elapsed","sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active","sm__warps_active.avg.pct_of_peak_sustained_active","launch__grid_size","launch__block_size"
"","","","","nsecond","%","%","%","%","%","%","",""
"0","1","llama-batched-bench","mul_mat_vec_q","40,000","22.5","88.0","86.1","30.2","0.0","45.0","4096","128"
"1","1","llama-batched-bench","mul_mat_vec_q","40,000","23.5","90.0","88.1","31.2","0.0","47.0","4096","128"
"2","1","llama-batched-bench","flash_attn_ext_f16","10,000","35.0","20.0","12.0","25.0","18.0","20.0","32","128"
"3","1","llama-batched-bench","ampere_bf16_s16816gemm","10,000","78.0","40.0","35.0","50.0","72.0","60.0","512","256"
"""


# Decode at 16 users on an RTX 4070 Laptop (Bonsai-8B, llama.cpp MMQ), with the Occupancy and
# LaunchStats sections: figures of the 15/11/2026 session, formatted as ncu 2025.4.1 prints them
# under LANG=fr_FR.UTF-8 (units "Kbyte/block", waves with a decimal comma).
_MMQ_COLS = [
    ("gpu__time_duration.sum", "usecond"),
    ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    ("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "%"),
    ("sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active", "%"),
    ("sm__warps_active.avg.pct_of_peak_sustained_active", "%"),
    ("sm__maximum_warps_per_active_cycle_pct", "%"),
    ("sm__warps_active.avg.per_cycle_active", "warp"),
    ("sm__maximum_warps_avg_per_active_cycle", "warp"),
    ("launch__occupancy_limit_registers", "block"),
    ("launch__occupancy_limit_shared_mem", "block"),
    ("launch__occupancy_limit_warps", "block"),
    ("launch__occupancy_limit_blocks", "block"),
    ("launch__grid_size", ""), ("launch__block_size", ""), ("launch__registers_per_thread", "register/thread"),
    ("launch__shared_mem_per_block", "Kbyte/block"),
    ("launch__shared_mem_per_block_dynamic", "Kbyte/block"), ("launch__shared_mem_per_block_static", "byte/block"),
    ("launch__sm_count", "SM"), ("launch__waves_per_multiprocessor", ""),
]
_MMQ_ROWS = [
    ("mul_mat_q<(ggml_type)41, 16, false>",
     [690, 48, 53, 27, 4, 16.67, 33.33, 8, 16, 2, 2, 6, 24, 36, 256, 96, "43.072000", "42.048000", "0", 36, "0,50"]),
    ("flash_attn_ext_f16<128, 128, 4, 16, false>",
     [170, 8, 86, 86, 2, 8.3, 8.3, 4, 4, 2, 1, 12, 24, 36, 128, 190, "58.368000", "57.344000", "0", 36, "1"]),
    ("mul_mat_q_stream_k_fixup<(ggml_type)41, 16>",
     [70, 9, 28, 28, 0, 23.4, 100, 11.2, 48, 12, 28, 12, 24, 144, 128, 39, "1.088000", "0.000000", "64", 36, "0,33"]),
    ("quantize_mmq_q8_1<(mmq_q8_1_ds_layout)1>",
     [50, 10, 32, 32, 0, 30, 100, 14.4, 48, 16, 28, 12, 24, 512, 128, 28, "1.024000", "0.000000", "0", 36, "1,19"]),
]


def _csv(cols, rows):
    head = ["ID", "Process ID", "Process Name", "Kernel Name", *[c for c, _ in cols]]
    units = ["", "", "", "", *[u for _, u in cols]]
    lines = [",".join(f'"{x}"' for x in head), ",".join(f'"{x}"' for x in units)]
    for i, (name, vals) in enumerate(rows):
        lines.append(",".join(f'"{x}"' for x in [i, 1, "llama-batched-bench", name, *vals]))
    return "\n".join(lines) + "\n"


RAW_MMQ = _csv(_MMQ_COLS, _MMQ_ROWS)


def main():
    a = sys.argv[1:]
    if "--import" in a:
        print(RAW_MMQ if os.environ.get("FAKE_NCU_RAW") == "mmq" else RAW)
        return 0
    out = a[a.index("--export") + 1]
    Path(out + ".ncu-rep").write_text("fake ncu report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
