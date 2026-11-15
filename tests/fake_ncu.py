"""Stand-in for the `ncu` CLI: profile (writes a report) and --import --csv --page raw."""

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


def main():
    a = sys.argv[1:]
    if "--import" in a:
        print(RAW)
        return 0
    out = a[a.index("--export") + 1]
    Path(out + ".ncu-rep").write_text("fake ncu report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
