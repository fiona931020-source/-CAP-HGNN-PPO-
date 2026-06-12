import os
import pandas as pd
from pyjobshop import Model


def parse_fjs_file(file_path):
    """
    Parse FJSP .fjs file.

    Return:
        jobs: list[job]
              each job = list[operation]
              each operation = list[(duration, machine_id_0_based)]
        num_jobs: int
        num_machines: int
    """
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    first = lines[0].split()
    num_jobs = int(first[0])
    num_machines = int(first[1])

    jobs = []
    for i in range(1, num_jobs + 1):
        tokens = list(map(int, lines[i].split()))
        idx = 0
        num_ops = tokens[idx]
        idx += 1

        job = []
        for _ in range(num_ops):
            num_alts = tokens[idx]
            idx += 1
            op = []
            for _ in range(num_alts):
                machine = tokens[idx] - 1  # convert to 0-based
                proc_time = tokens[idx + 1]
                idx += 2
                op.append((proc_time, machine))
            job.append(op)
        jobs.append(job)

    return jobs, num_jobs, num_machines


def solve_one_with_pyjobshop(file_path, time_limit=300, num_workers=8):
    jobs_data, num_jobs, num_machines = parse_fjs_file(file_path)

    m = Model()

    machines = [m.add_machine(name=f"M{idx}") for idx in range(num_machines)]

    jobs = {}
    tasks = {}

    # Create jobs and tasks
    for job_idx, job_data in enumerate(jobs_data):
        job = m.add_job(name=f"Job {job_idx}")
        jobs[job_idx] = job

        for task_idx in range(len(job_data)):
            key = (job_idx, task_idx)
            tasks[key] = m.add_task(job=job, name=f"Task {key}")

    # Add alternative modes and precedence constraints
    for job_idx, job_data in enumerate(jobs_data):
        for task_idx, task_data in enumerate(job_data):
            task = tasks[(job_idx, task_idx)]

            for duration, machine_idx in task_data:
                machine = machines[machine_idx]
                m.add_mode(task, machine, duration)

        for task_idx in range(len(job_data) - 1):
            first = tasks[(job_idx, task_idx)]
            second = tasks[(job_idx, task_idx + 1)]
            m.add_end_before_start(first, second)

    # Solve with OR-Tools backend
    result = m.solve(
        solver="ortools",
        time_limit=time_limit,
        display=False,
        num_workers=num_workers,
    )

    return {
        "file_name": os.path.basename(file_path),
        "status": str(result.status),
        "objective": float(result.objective),
        "lower_bound": float(result.lower_bound),
        "runtime_sec": float(result.runtime),
    }


def main():
    data_dir = "./data_test/4010"
    out_dir = "./save/pyjobshop_4010"
    os.makedirs(out_dir, exist_ok=True)

    test_files = sorted(
        [f for f in os.listdir(data_dir) if f.endswith(".fjs")],
        key=lambda x: x[:-4]
    )

    # 先做 sanity check：只跑前 100 題
    test_files = test_files[:100]

    TIME_LIMIT = 1800
    NUM_WORKERS = 8

    results = []
    for idx, file_name in enumerate(test_files, 1):
        file_path = os.path.join(data_dir, file_name)
        print(f"[{idx}/{len(test_files)}] solving {file_name} ...")

        res = solve_one_with_pyjobshop(
            file_path=file_path,
            time_limit=TIME_LIMIT,
            num_workers=NUM_WORKERS,
        )
        results.append(res)

        print(
            f"  status={res['status']}, "
            f"obj={res['objective']}, "
            f"lb={res['lower_bound']}, "
            f"time={res['runtime_sec']:.2f}s"
        )

    df = pd.DataFrame(results)

    print("\n===== SUMMARY =====")
    print(f"instances solved with solution = {df['objective'].notna().sum()} / {len(df)}")
    print(f"average objective = {df['objective'].mean():.4f}")
    print(f"average lower bound = {df['lower_bound'].mean():.4f}")
    print(f"average runtime = {df['runtime_sec'].mean():.2f} sec")

    out_xlsx = os.path.join(out_dir, "pyjobshop_4010_results.xlsx")
    df.to_excel(out_xlsx, index=False)
    print(f"\nSaved to: {out_xlsx}")


if __name__ == "__main__":
    main()