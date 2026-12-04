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


# Decode at 16 users on an RTX 4070 Laptop (Bonsai-8B, llama.cpp MMQ), with Occupancy,
# LaunchStats, InstructionStats, SchedulerStats and WarpStateStats, formatted as ncu 2025.4.1
# prints them under LANG=fr_FR.UTF-8 (units "Kbyte/block", waves/ratios with a decimal comma).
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
    ("smsp__inst_executed.sum", "inst"),
    ("smsp__sass_inst_executed_op_global_ld.sum", "inst"),
    ("smsp__sass_inst_executed_op_shared_ld.sum", "inst"),
    ("smsp__sass_inst_executed_op_shared_st.sum", "inst"),
    ("smsp__sass_inst_executed_op_ldsm.sum", "inst"),
    ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", ""),
    ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", ""),
    ("smsp__warps_active.avg.per_cycle_active", "warp"),
    ("smsp__warps_eligible.avg.per_cycle_active", "warp"),
    ("smsp__issue_active.avg.per_cycle_active", "inst"),
    ("smsp__issue_inst0.avg.pct_of_peak_sustained_active", "%"),
    ("smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio", ""),
    ("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio", ""),
    ("smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio", ""),
    ("smsp__average_warps_issue_stalled_wait_per_issue_active.ratio", ""),
    ("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio", ""),
    ("smsp__average_warps_issue_stalled_selected_per_issue_active.ratio", ""),
]
_MMQ_ROWS = [
    ("mul_mat_q<(ggml_type)41, 16, false>",
     [690, 48, 53, 27, 4, 16.67, 33.33, 8, 16, 2, 2, 6, 24, 36, 256, 96, "43.072000", "42.048000", "0", 36, "0,50",
      "2,000,000", "180,000", "320,000", "64,000", "128,000", "45,000", "5,000",
      "8.0", "0.85", "0.42", "58.0", "3,20", "2.50", "1.10", "0.80", "0.40", "1.00"]),
    ("flash_attn_ext_f16<128, 128, 4, 16, false>",
     [170, 8, 86, 86, 2, 8.3, 8.3, 4, 4, 2, 1, 12, 24, 36, 128, 190, "58.368000", "57.344000", "0", 36, "1",
      "400,000", "90,000", "20,000", "10,000", "0", "0", "0",
      "4.0", "0.40", "0.25", "75.0", "0.50", "6.00", "0.30", "0.20", "0.10", "1.00"]),
    ("mul_mat_q_stream_k_fixup<(ggml_type)41, 16>",
     [70, 9, 28, 28, 0, 23.4, 100, 11.2, 48, 12, 28, 12, 24, 144, 128, 39, "1.088000", "0.000000", "64", 36, "0,33",
      "120,000", "30,000", "0", "0", "0", "0", "0",
      "11.2", "1.10", "0.50", "50.0", "0.10", "4.00", "0.20", "0.50", "0.10", "1.00"]),
    ("quantize_mmq_q8_1<(mmq_q8_1_ds_layout)1>",
     [50, 10, 32, 32, 0, 30, 100, 14.4, 48, 16, 28, 12, 24, 512, 128, 28, "1.024000", "0.000000", "0", 36, "1,19",
      "150,000", "25,000", "15,000", "15,000", "0", "200", "0",
      "14.4", "1.50", "0.60", "40.0", "0.20", "1.80", "0.40", "0.30", "0.20", "1.00"]),
]

# Candidate B: optimised mul_mat_q (-40% instructions, -90% bank conflicts, higher mio_throttle
# ratio per instruction [3.20 -> 3.50] yet much lower absolute mio_throttle cycles [6.4M -> 4.2M]).
_MMQ_NEW_ROWS = [
    ("mul_mat_q<(ggml_type)41, 16, false>",
     [520, 56, 64, 34, 6, 25.0, 50.0, 12, 24, 3, 3, 6, 24, 36, 256, 80, "30.000000", "28.976000", "0", 36, "0,33",
      "1,200,000", "180,000", "160,000", "32,000", "128,000", "4,000", "1,000",
      "12.0", "1.40", "0.60", "40.0", "3.50", "3.00", "1.00", "0.80", "0.40", "1.00"]),
    ("flash_attn_ext_f16<128, 128, 4, 16, false>",
     [170, 8, 86, 86, 2, 8.3, 8.3, 4, 4, 2, 1, 12, 24, 36, 128, 190, "58.368000", "57.344000", "0", 36, "1",
      "400,000", "90,000", "20,000", "10,000", "0", "0", "0",
      "4.0", "0.40", "0.25", "75.0", "0.50", "6.00", "0.30", "0.20", "0.10", "1.00"]),
    ("mul_mat_q_stream_k_fixup<(ggml_type)41, 16>",
     [70, 9, 28, 28, 0, 23.4, 100, 11.2, 48, 12, 28, 12, 24, 144, 128, 39, "1.088000", "0.000000", "64", 36, "0,33",
      "120,000", "30,000", "0", "0", "0", "0", "0",
      "11.2", "1.10", "0.50", "50.0", "0.10", "4.00", "0.20", "0.50", "0.10", "1.00"]),
    ("quantize_mmq_q8_1<(mmq_q8_1_ds_layout)1>",
     [50, 10, 32, 32, 0, 30, 100, 14.4, 48, 16, 28, 12, 24, 512, 128, 28, "1.024000", "0.000000", "0", 36, "1,19",
      "150,000", "25,000", "15,000", "15,000", "0", "200", "0",
      "14.4", "1.50", "0.60", "40.0", "0.20", "1.80", "0.40", "0.30", "0.20", "1.00"]),
]


def _csv(cols, rows):
    head = ["ID", "Process ID", "Process Name", "Kernel Name", *[c for c, _ in cols]]
    units = ["", "", "", "", *[u for _, u in cols]]
    lines = [",".join(f'"{x}"' for x in head), ",".join(f'"{x}"' for x in units)]
    for i, (name, vals) in enumerate(rows):
        lines.append(",".join(f'"{x}"' for x in [i, 1, "llama-batched-bench", name, *vals]))
    return "\n".join(lines) + "\n"


RAW_MMQ = _csv(_MMQ_COLS, _MMQ_ROWS)
RAW_MMQ_NEW = _csv(_MMQ_COLS, _MMQ_NEW_ROWS)

DATASETS = {
    "default": RAW,
    "mmq": RAW_MMQ,
    "mmq_new": RAW_MMQ_NEW,
}


def main():
    a = sys.argv[1:]
    if "--import" in a:
        rep = Path(a[a.index("--import") + 1])
        if rep.exists():
            txt = rep.read_text(encoding="utf-8", errors="ignore")
            if txt.startswith("FAKE_NCU_CSV:\n"):
                print(txt[len("FAKE_NCU_CSV:\n"):])
                return 0
            if txt.startswith("FAKE_NCU_DATASET:"):
                key = txt.split(":", 1)[1].strip()
                print(DATASETS.get(key, RAW))
                return 0
        key = os.environ.get("FAKE_NCU_RAW", "default")
        print(DATASETS.get(key, RAW))
        return 0
    out = a[a.index("--export") + 1]
    ds = os.environ.get("FAKE_NCU_RAW", "default")
    Path(out + ".ncu-rep").write_text(f"FAKE_NCU_DATASET:{ds}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
