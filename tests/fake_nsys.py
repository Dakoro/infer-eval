"""Stand-in for the `nsys` CLI: enough of launch / start / stop / shutdown / stats for the tests."""

import os
import sys
from pathlib import Path

STATE = Path(os.environ.get("FAKE_NSYS_STATE", "/tmp/fake-nsys"))

KERN = '''Generating SQLite file report.sqlite from report.nsys-rep
Processing [report.sqlite] with [cuda_gpu_kern_sum.py]...

 ** CUDA GPU Kernel Summary (cuda_gpu_kern_sum):

"Time (%)","Total Time (ns)","Instances","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Name"
"55.0","550000000","1000","550000.0","550000.0","1","1","0","void mul_mat_vec_q<(ggml_type)8, 1>(const void *, const void *, float *, int, int, int, int)"
"20.0","200000000","500","400000.0","400000.0","1","1","0","void flash_attn_ext_f16<128, 128, 4>(const char *, ...)"
"10.0","100000000","2000","50000.0","50000.0","1","1","0","void rms_norm_f32<1024>(const float *, float *, int, float)"
"5.0","50000000","1000","50000.0","50000.0","1","1","0","void rope_neox<float>(const float *, float *, int)"
"5.0","50000000","1000","50000.0","50000.0","1","1","0","void quantize_q8_1(const float *, void *, int, int)"
"5.0","50000000","1000","50000.0","50000.0","1","1","0","void k_bin_bcast<op_add, float, float, float>(...)"

'''
MEM = '''
 ** CUDA GPU MemOps Summary (by Time) (cuda_gpu_mem_time_sum):

"Time (%)","Total Time (ns)","Count","Avg (ns)","Med (ns)","Min (ns)","Max (ns)","StdDev (ns)","Operation"
"100.0","10000000","100","100000.0","100000.0","1","1","0","[CUDA memcpy Host-to-Device]"
'''


def write_sqlite(path, with_metrics, start_unix=None):
    import sqlite3
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    if with_metrics:
        con.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INTEGER, sourceId INTEGER, typeName TEXT, "
                    "metricId INTEGER, metricName TEXT)")
        con.execute("CREATE TABLE GPU_METRICS (rawTimestamp INTEGER, timestamp INTEGER, typeId INTEGER, "
                    "metricId INTEGER, value INTEGER)")
        # Names as reported by nsys 2025.5 on an RTX 4070 Laptop (AD106), several units per metric.
        names = ["GR Active [Throughput %]", "SMs Active [Throughput %]", "SM Issue [Throughput %]",
                 "Tensor Active [Throughput %]", "DRAM Read Bandwidth [Throughput %]",
                 "DRAM Write Bandwidth [Throughput %]", "Compute Warps in Flight [Throughput %]",
                 "PCIe RX Throughput [Throughput %]", "PCIe TX Throughput [Throughput %]",
                 "GR Active [Cycles Active]", "Compute Warps in Flight [Avg Warps per Cycle]",
                 "PCIe Read Requests to BAR1 [Requests]", "GPC Clock Frequency [MHz]"]
        con.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1, 0, 'GPU 0', ?, ?)", enumerate(names))
        # 2 s at 1 kHz: SMs busy 90 % except a 10 % idle stretch; decode-like counters.
        vals = {0: 95, 1: 90, 2: 40, 3: 12, 4: 70, 5: 5, 6: 30, 7: 2, 8: 1, 9: 4900, 10: 12, 11: 3,
                12: 1_305_000_000}
        rows = []
        for i in range(2000):
            ts = 1_000_000_000 + i * 1_000_000
            for mid, v in vals.items():
                if mid == 1 and 1000 <= i < 1200:
                    v = 0
                rows.append((ts, ts, 1, mid, v))
        con.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?, ?)", rows)
        if start_unix is not None:
            # Timestamps count from the session start; the first sample above is 1 s after it.
            con.execute("CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INTEGER, utcTime TEXT, "
                        "localTime TEXT)")
            con.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (?, '', '')",
                        (int((start_unix - 1.0) * 1e9),))
    else:
        con.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER)")
    con.commit()
    con.close()


def opt(args, name):
    for a in args:
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "calls.log").open("a").write(" ".join(sys.argv[1:]) + "\n")
    if cmd == "launch":
        i = 0
        while i < len(args) and args[i].startswith("--"):
            i += 1
        os.execvp(args[i], args[i:])
    if cmd == "start":
        kind = "metrics" if opt(args, "--gpu-metrics-devices") else "trace"
        (STATE / opt(args, "--session")).write_text(opt(args, "--output") + "\n" + kind)
        return 0
    if cmd == "stop":
        f = STATE / opt(args, "--session")
        if f.exists():
            out, kind = f.read_text().split("\n")
            Path(out + ".nsys-rep").write_text(kind)
            f.unlink()
        return 0
    if cmd == "profile":
        import time
        Path(opt(args, "--output") + ".nsys-rep").write_text(f"metrics\n{time.time() + 0.3}")
        # Like the real one: the application killed at the end of --duration gives exit code 143.
        return 143 if opt(args, "--duration") else 0
    if cmd == "export":
        rep, out = Path(args[-1]), opt(args, "--output")
        kind, _, start = rep.read_text().partition("\n")
        write_sqlite(Path(out), kind == "metrics", float(start) if start else None)
        return 0
    if cmd == "shutdown":
        return 0
    if cmd == "stats":
        print(KERN if "cuda_gpu_kern_sum" in args else MEM)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
