import copy
import json
import os
import random
import time
from collections import deque
from env.fjsp_env import FJSPEnv

import gym
import pandas as pd
import torch
import numpy as np
from visdom import Visdom

import PPO_model
from env.case_generator import CaseGenerator
from validate import validate, get_validate_env


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_piecewise_value(cur_iter, schedule_iters, schedule_values, default_value):
    """
    Piecewise-constant schedule.

    Example:
        schedule_iters  = [300, 700]
        schedule_values = [2e-4, 1e-4, 5e-5]

    Meaning:
        iter <= 300  -> 2e-4
        301~700      -> 1e-4
        >700         -> 5e-5
    """
    if not schedule_iters or not schedule_values:
        return default_value

    if len(schedule_values) != len(schedule_iters) + 1:
        raise ValueError(
            "schedule_values length must equal schedule_iters length + 1. "
            f"Got schedule_iters={schedule_iters}, schedule_values={schedule_values}"
        )

    for idx, bound in enumerate(schedule_iters):
        if cur_iter <= bound:
            return schedule_values[idx]
    return schedule_values[-1]


def apply_training_schedules(model, train_paras, cur_iter):
    """
    Update optimizer LR and PPO entropy coefficient according to schedules in config.
    """
    # LR schedule
    lr_schedule_iters = train_paras.get("lr_schedule_iters", [])
    lr_schedule_values = train_paras.get("lr_schedule_values", [])
    new_lr = get_piecewise_value(
        cur_iter=cur_iter,
        schedule_iters=lr_schedule_iters,
        schedule_values=lr_schedule_values,
        default_value=train_paras["lr"],
    )

    for param_group in model.optimizer.param_groups:
        param_group["lr"] = new_lr

    # Entropy schedule
    entropy_schedule_iters = train_paras.get("entropy_schedule_iters", [])
    entropy_schedule_values = train_paras.get("entropy_schedule_values", [])
    new_entropy = get_piecewise_value(
        cur_iter=cur_iter,
        schedule_iters=entropy_schedule_iters,
        schedule_values=entropy_schedule_values,
        default_value=train_paras["entropy_coeff"],
    )
    model.entropy_coeff = new_entropy

    return new_lr, new_entropy


def main():
    # PyTorch initialization
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        torch.set_default_tensor_type('torch.FloatTensor')

    print("PyTorch device: ", device.type)
    torch.set_printoptions(
        precision=None,
        threshold=np.inf,
        edgeitems=None,
        linewidth=None,
        profile=None,
        sci_mode=False
    )

    # Load config
    with open("./config.json", 'r') as load_f:
        load_dict = json.load(load_f)

    env_paras = load_dict["env_paras"]
    model_paras = load_dict["model_paras"]
    train_paras = load_dict["train_paras"]

    setup_seed(train_paras["seed"])

    env_paras["device"] = device
    model_paras["device"] = device

    env_valid_paras = copy.deepcopy(env_paras)
    env_valid_paras["batch_size"] = env_paras["valid_batch_size"]

    model_paras["actor_in_dim"] = PPO_model.get_pair_actor_input_dim(model_paras)
    model_paras["critic_in_dim"] = PPO_model.get_bottleneck_critic_input_dim(model_paras)

    num_jobs = env_paras["num_jobs"]
    num_mas = env_paras["num_mas"]
    opes_per_job_min = int(num_mas * 0.8)
    opes_per_job_max = int(num_mas * 1.2)

    memories = PPO_model.Memory()
    model = PPO_model.PPO(model_paras, train_paras, num_envs=env_paras["batch_size"])

    # ---------------------------------------------------------
    # Validation env: only create if validation folder exists
    # ---------------------------------------------------------
    valid_folder = "./data_dev/{0}{1}/".format(
        env_valid_paras["num_jobs"],
        str(env_valid_paras["num_mas"]).zfill(2)
    )

    enable_validation = os.path.isdir(valid_folder)
    env_valid = None

    if enable_validation:
        env_valid = get_validate_env(env_valid_paras)
        print(f"Validation enabled. Folder found: {valid_folder}")
    else:
        print(f"Validation skipped. Folder not found: {valid_folder}")

    maxlen = 1
    best_models = deque()
    makespan_best = float('inf')

    # Visdom
    is_viz = train_paras["viz"]
    if is_viz:
        viz = Visdom(env=train_paras["viz_name"])

    # Save directory
    str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
    save_path = './save/train_{0}'.format(str_time)
    os.makedirs(save_path)

    # Save a copy of current config for traceability
    config_to_save = copy.deepcopy(load_dict)
    config_to_save["env_paras"].pop("device", None)
    config_to_save["model_paras"].pop("device", None)

    with open(os.path.join(save_path, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(config_to_save, f, indent=2, ensure_ascii=False)

    # Validation result logging (only if validation exists)
    writer_ave = None
    writer_100 = None
    valid_results = []
    valid_results_100 = []

    if enable_validation:
        writer_ave = pd.ExcelWriter(
            '{0}/training_ave_{1}.xlsx'.format(save_path, str_time),
            engine="openpyxl"
        )
        writer_100 = pd.ExcelWriter(
            '{0}/training_100_{1}.xlsx'.format(save_path, str_time),
            engine="openpyxl"
        )

        # Make x-axis reflect actual validation checkpoints
        val_iters = np.arange(
            train_paras["save_timestep"],
            train_paras["max_iterations"] + 1,
            train_paras["save_timestep"]
        )
        data_file = pd.DataFrame(val_iters, columns=["iterations"])
        data_file.to_excel(writer_ave, sheet_name='Sheet1', index=False)

        data_file = pd.DataFrame(val_iters, columns=["iterations"])
        data_file.to_excel(writer_100, sheet_name='Sheet1', index=False)

    # Start training
    start_time = time.time()
    env = None

    for i in range(1, train_paras["max_iterations"] + 1):
        iter_start_time = time.time()

        # Apply LR / entropy schedules
        current_lr, current_entropy = apply_training_schedules(model, train_paras, i)

        # Replace training instances every x iteration
        if (i - 1) % train_paras["parallel_iter"] == 0:
            nums_ope = [random.randint(opes_per_job_min, opes_per_job_max) for _ in range(num_jobs)]
            case = CaseGenerator(
                num_jobs,
                num_mas,
                opes_per_job_min,
                opes_per_job_max,
                nums_ope=nums_ope
            )
            env = FJSPEnv(case=case, env_paras=env_paras)
            print(
                'num_job: ', num_jobs,
                '\tnum_mas: ', num_mas,
                '\tnum_opes: ', sum(nums_ope),
                '\tlr: ', f"{current_lr:.6f}",
                '\tentropy: ', f"{current_entropy:.6f}",
            )

        # Get state and done flags
        state = env.state
        done = False
        dones = env.done_batch
        rollout_start_time = time.time()

        # Schedule in parallel
        while not done:
            with torch.no_grad():
                actions = model.policy_old.act(state, memories, dones)
            state, rewards, dones = env.step(actions)
            done = dones.all()
            memories.rewards.append(rewards)
            memories.is_terminals.append(dones)

        rollout_time = time.time() - rollout_start_time
        print("rollout_time: ", rollout_time)

        # Verify gantt feasibility
        gantt_start_time = time.time()
        gantt_result = env.validate_gantt()[0]
        gantt_time = time.time() - gantt_start_time
        if not gantt_result:
            print("Scheduling Error！！！！！！")

        env.reset()

        # PPO update
        if i % train_paras["update_timestep"] == 0:
            update_start_time = time.time()
            loss, reward = model.update(memories, env_paras, train_paras)
            update_time = time.time() - update_start_time
            print(
                "iter:", i,
                "| reward:", '%.3f' % reward,
                "| loss:", '%.3f' % loss,
                "| lr:", f"{current_lr:.6f}",
                "| entropy:", f"{current_entropy:.6f}",
                "| update_time:", f"{update_time:.3f}",
                "| gantt_time:", f"{gantt_time:.3f}",
                "| iter_total:", f"{time.time() - iter_start_time:.3f}",
            )
            memories.clear_memory()

            if is_viz:
                viz.line(
                    X=np.array([i]),
                    Y=np.array([reward]),
                    win='window{}'.format(0),
                    update='append',
                    opts=dict(title='reward of envs')
                )
                viz.line(
                    X=np.array([i]),
                    Y=np.array([loss]),
                    win='window{}'.format(1),
                    update='append',
                    opts=dict(title='loss of envs')
                )
                viz.line(
                    X=np.array([i]),
                    Y=np.array([current_lr]),
                    win='window{}'.format(3),
                    update='append',
                    opts=dict(title='learning rate')
                )
                viz.line(
                    X=np.array([i]),
                    Y=np.array([current_entropy]),
                    win='window{}'.format(4),
                    update='append',
                    opts=dict(title='entropy coefficient')
                )

        # Validation
        if enable_validation and (i % train_paras["save_timestep"] == 0):
            print('\nStart validating')
            vali_result, vali_result_100 = validate(env_valid_paras, env_valid, model.policy_old)
            valid_results.append(vali_result.item())
            valid_results_100.append(vali_result_100)

            if vali_result < makespan_best:
                makespan_best = vali_result
                if len(best_models) == maxlen:
                    delete_file = best_models.popleft()
                    os.remove(delete_file)

                save_file = '{0}/save_best_{1}_{2}_{3}.pt'.format(save_path, num_jobs, num_mas, i)
                best_models.append(save_file)
                torch.save(model.policy.state_dict(), save_file)
                print(f"New best checkpoint saved: {save_file} | best makespan = {float(vali_result):.4f}")

            if is_viz:
                viz.line(
                    X=np.array([i]),
                    Y=np.array([vali_result.item()]),
                    win='window{}'.format(2),
                    update='append',
                    opts=dict(title='makespan of valid')
                )

    # Save validation logs if validation was enabled and actually ran
    if enable_validation and writer_ave is not None and writer_100 is not None:
        data = pd.DataFrame(np.array(valid_results).transpose(), columns=["res"])
        data.to_excel(writer_ave, sheet_name='Sheet1', index=False, startcol=1)

        if len(valid_results_100) > 0:
            stacked = torch.stack(valid_results_100, dim=0).to('cpu').numpy()
            num_cols = int(stacked.shape[1])
            column = [i_col for i_col in range(num_cols)]
            data = pd.DataFrame(stacked, columns=column)
            data.to_excel(writer_100, sheet_name='Sheet1', index=False, startcol=1)

        writer_ave.close()
        writer_100.close()

    print("total_time: ", time.time() - start_time)


if __name__ == '__main__':
    main()
