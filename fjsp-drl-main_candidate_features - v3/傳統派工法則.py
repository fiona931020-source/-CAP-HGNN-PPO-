import argparse
import os
import time
from pathlib import Path
import pandas as pd


def parse_fjs(path):
    """Read a .fjs instance.
    Returns: jobs = list[list[list[tuple(machine_index, processing_time)]]]
    machine_index is 0-based.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip()]

    first = lines[0].split()
    num_jobs = int(first[0])
    num_machines = int(first[1])

    jobs = []
    for line in lines[1:1 + num_jobs]:
        nums = list(map(int, line.split()))
        pos = 0
        num_ops = nums[pos]
        pos += 1
        job_ops = []
        for _ in range(num_ops):
            num_options = nums[pos]
            pos += 1
            options = []
            for _ in range(num_options):
                machine = nums[pos] - 1
                proc_time = nums[pos + 1]
                pos += 2
                options.append((machine, proc_time))
            job_ops.append(options)
        jobs.append(job_ops)

    return jobs, num_jobs, num_machines


def avg_proc_time(options):
    return sum(p for _, p in options) / len(options)


def best_idle_machine(options, machine_ready, current_time):
    idle = [(m, p) for m, p in options if machine_ready[m] <= current_time]
    if not idle:
        return None
    # all idle now; choose shortest processing time, tie by machine id
    return min(idle, key=lambda x: (x[1], x[0]))


def remaining_work(jobs, job_id, next_op_idx):
    total = 0.0
    for op in jobs[job_id][next_op_idx:]:
        total += avg_proc_time(op)
    return total


def solve_dispatch(jobs, num_jobs, num_machines, rule):
    job_next = [0] * num_jobs
    job_ready = [0.0] * num_jobs
    machine_ready = [0.0] * num_machines
    scheduled_ops = 0
    total_ops = sum(len(job) for job in jobs)
    current_time = 0.0

    schedule_records = []

    while scheduled_ops < total_ops:
        candidates = []
        for j in range(num_jobs):
            if job_next[j] >= len(jobs[j]):
                continue
            if job_ready[j] > current_time:
                continue
            op_idx = job_next[j]
            options = jobs[j][op_idx]

            for m, p in options:
                if machine_ready[m] <= current_time:
                    candidates.append({
                        "job": j,
                        "op": op_idx,
                        "machine": m,
                        "proc": p,
                        "job_ready": job_ready[j],
                        "remaining_ops": len(jobs[j]) - op_idx,
                        "remaining_work": remaining_work(jobs, j, op_idx),
                    })

        if not candidates:
            # Jump to the earliest feasible start time for any next operation.
            next_times = []
            for j in range(num_jobs):
                if job_next[j] >= len(jobs[j]):
                    continue
                options = jobs[j][job_next[j]]
                for m, _ in options:
                    next_times.append(max(job_ready[j], machine_ready[m]))
            current_time = min(t for t in next_times if t > current_time or t == current_time)
            continue

        if rule == "FIFO":
            # Earliest ready job first; tie by job id, then choose the shortest idle machine option.
            chosen_job = min(c["job"] for c in candidates if c["job_ready"] == min(x["job_ready"] for x in candidates))
            job_candidates = [c for c in candidates if c["job"] == chosen_job]
            chosen = min(job_candidates, key=lambda c: (c["proc"], c["machine"]))
        elif rule == "SPT":
            # Shortest processing time among all feasible operation-machine pairs.
            chosen = min(candidates, key=lambda c: (c["proc"], c["job"], c["machine"]))
        elif rule == "MOR":
            # Most operations remaining; tie by shorter processing time.
            chosen = max(candidates, key=lambda c: (c["remaining_ops"], -c["proc"], -c["job"], -c["machine"]))
        elif rule == "MWKR":
            # Most work remaining; tie by shorter processing time.
            chosen = max(candidates, key=lambda c: (c["remaining_work"], -c["proc"], -c["job"], -c["machine"]))
        else:
            raise ValueError(f"Unknown rule: {rule}")

        j = chosen["job"]
        op = chosen["op"]
        m = chosen["machine"]
        p = chosen["proc"]
        start = current_time
        end = start + p

        job_next[j] += 1
        job_ready[j] = end
        machine_ready[m] = end
        scheduled_ops += 1

        schedule_records.append({
            "job": j + 1,
            "operation": op + 1,
            "machine": m + 1,
            "start": start,
            "end": end,
            "processing_time": p,
        })

    makespan = max(machine_ready)
    return makespan, schedule_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Folder containing .fjs files, e.g. data_test/4010")
    parser.add_argument("--out", default="dispatching_results.xlsx", help="Output Excel file")
    parser.add_argument("--rules", nargs="+", default=["FIFO", "SPT", "MOR", "MWKR"])
    args = parser.parse_args()

    data_dir = Path(args.data)
    files = sorted(data_dir.glob("*.fjs"))
    if not files:
        raise FileNotFoundError(f"No .fjs files found in {data_dir}")

    rows = []
    start_all = time.time()
    for file in files:
        jobs, n, m = parse_fjs(file)
        row = {"file_name": file.name, "num_jobs": n, "num_machines": m}
        for rule in args.rules:
            t0 = time.time()
            makespan, _ = solve_dispatch(jobs, n, m, rule)
            row[f"{rule}_makespan"] = makespan
            row[f"{rule}_time_sec"] = time.time() - t0
        rows.append(row)
        print(f"finished {file.name}")

    df = pd.DataFrame(rows)

    summary_rows = []
    for rule in args.rules:
        summary_rows.append({
            "rule": rule,
            "avg_makespan": df[f"{rule}_makespan"].mean(),
            "min_makespan": df[f"{rule}_makespan"].min(),
            "max_makespan": df[f"{rule}_makespan"].max(),
            "avg_time_sec": df[f"{rule}_time_sec"].mean(),
        })
    summary = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(args.out, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="detail", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)

    print("\nSaved:", args.out)
    print(summary)
    print("Total time:", time.time() - start_all, "sec")


if __name__ == "__main__":
    main()
