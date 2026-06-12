import copy
import json
import os
import random
import time as time

import gym
import pandas as pd
import torch
import numpy as np

import PPO_model
from env.load_data import nums_detec
from env.fjsp_env import FJSPEnv


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    # PyTorch / GPU initialization
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    handle = None
    if device.type == "cuda":
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        torch.cuda.set_device(device)
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")

    print("PyTorch device: ", device.type)
    torch.set_printoptions(
        precision=None,
        threshold=np.inf,
        edgeitems=None,
        linewidth=None,
        profile=None,
        sci_mode=False,
    )

    # Load config
    with open("./config.json", "r") as load_f:
        load_dict = json.load(load_f)

    env_paras = load_dict["env_paras"]
    model_paras = load_dict["model_paras"]
    train_paras = load_dict["train_paras"]
    test_paras = load_dict["test_paras"]

    setup_seed(train_paras["seed"])

    env_paras["device"] = device
    model_paras["device"] = device
    env_test_paras = copy.deepcopy(env_paras)

    num_ins = test_paras["num_ins"]
    if test_paras["sample"]:
        env_test_paras["batch_size"] = test_paras["num_sample"]
    else:
        env_test_paras["batch_size"] = 1

    model_paras["actor_in_dim"] = PPO_model.get_pair_actor_input_dim(model_paras)
    model_paras["critic_in_dim"] = PPO_model.get_bottleneck_critic_input_dim(model_paras)

    # Resolve test data path
    data_path = "./data_test/{0}/".format(test_paras["data_path"])
    if not os.path.isdir(data_path):
        raise FileNotFoundError("Test data folder not found: {}".format(data_path))

    test_files = [file_name for file_name in os.listdir(data_path) if file_name.endswith(".fjs")]
    test_files.sort(key=lambda x: x[:-4])
    test_files = test_files[:num_ins]

    # Load model
    memories = PPO_model.Memory()
    model = PPO_model.PPO(model_paras, train_paras)
    rules = test_paras["rules"][:]
    envs = []

    # Detect and add models to "rules"
    if "DRL" in rules:
        model_files = []
        for f in os.listdir("./model/"):
            if f.endswith(".pt"):
                model_files.append(f)
        model_files.sort()
        rules.extend(model_files)

    if len(rules) != 1 and "DRL" in rules:
        rules.remove("DRL")

    if len(rules) == 0:
        raise FileNotFoundError("No testing rule found. Please check test_paras['rules'].")

    # Save path
    str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
    save_path = "./save/test_{0}".format(str_time)
    os.makedirs(save_path, exist_ok=True)

    writer = pd.ExcelWriter(
        "{0}/makespan_{1}.xlsx".format(save_path, str_time),
        engine="openpyxl",
    )
    writer_time = pd.ExcelWriter(
        "{0}/time_{1}.xlsx".format(save_path, str_time),
        engine="openpyxl",
    )

    file_name = [test_files[i] for i in range(len(test_files))]
    data_file = pd.DataFrame(file_name, columns=["file_name"])
    data_file.to_excel(writer, sheet_name="Sheet1", index=False)
    data_file.to_excel(writer_time, sheet_name="Sheet1", index=False)

    # Rule-by-rule / model-by-model testing
    start = time.time()

    for i_rules, rule in enumerate(rules):
        # Load trained model
        if rule.endswith(".pt"):
            ckpt_path = os.path.join("./model/", rule)
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError("Checkpoint not found: {}".format(ckpt_path))

            if device.type == "cuda":
                model_ckpt = torch.load(ckpt_path)
            else:
                model_ckpt = torch.load(ckpt_path, map_location="cpu")

            print("\nloading checkpoint:", ckpt_path)
            PPO_model.load_compatible_state_dict(model.policy, model_ckpt, "policy")
            model.policy_old.load_state_dict(model.policy.state_dict())

        print("rule:", rule)

        step_time_last = time.time()
        makespans = []
        times = []

        for i_ins in range(len(test_files)):
            test_file = data_path + test_files[i_ins]

            with open(test_file) as file_object:
                line = file_object.readlines()
                ins_num_jobs, ins_num_mas, _ = nums_detec(line)

            env_test_paras["num_jobs"] = ins_num_jobs
            env_test_paras["num_mas"] = ins_num_mas

            # Reuse environment if already created
            if len(envs) == len(test_files):
                env = envs[i_ins]
            else:
                if handle is not None:
                    meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    if meminfo.used / meminfo.total > 0.7:
                        envs.clear()

                if test_paras["sample"]:
                    # DRL-S
                    env = FJSPEnv(
                        case=[test_file] * test_paras["num_sample"],
                        env_paras=env_test_paras,
                        data_source="file",
                    )
                else:
                    # DRL-G
                    env = FJSPEnv(
                        case=[test_file],
                        env_paras=env_test_paras,
                        data_source="file",
                    )

                envs.append(copy.deepcopy(env))
                print("Create env[{0}]".format(i_ins))

            # Schedule one instance/environment
            if test_paras["sample"]:
                makespan, time_re = schedule(
                    env, model, memories, flag_sample=test_paras["sample"]
                )
                makespans.append(torch.min(makespan))
                times.append(time_re)
            else:
                time_s = []
                makespan_s = []

                for _ in range(test_paras["num_average"]):
                    makespan, time_re = schedule(env, model, memories)
                    makespan_s.append(makespan)
                    time_s.append(time_re)
                    env.reset()

                makespans.append(torch.mean(torch.tensor(makespan_s)))
                times.append(torch.mean(torch.tensor(time_s)))

            print("finish env {0}".format(i_ins))

        print("rule_spend_time: ", time.time() - step_time_last)

        # Save makespan
        data = pd.DataFrame(torch.tensor(makespans).t().tolist(), columns=[rule])
        data.to_excel(
            writer,
            sheet_name="Sheet1",
            index=False,
            startcol=i_rules + 1,
        )

        # Save time
        data = pd.DataFrame(torch.tensor(times).t().tolist(), columns=[rule])
        data.to_excel(
            writer_time,
            sheet_name="Sheet1",
            index=False,
            startcol=i_rules + 1,
        )

        for env in envs:
            env.reset()

    writer.close()
    writer_time.close()
    print("total_spend_time: ", time.time() - start)


def schedule(env, model, memories, flag_sample=False):
    state = env.state
    dones = env.done_batch
    done = False
    last_time = time.time()

    while not done:
        with torch.no_grad():
            actions = model.policy_old.act(
                state,
                memories,
                dones,
                flag_sample=flag_sample,
                flag_train=False,
            )
        state, rewards, dones = env.step(actions)
        done = dones.all()

    spend_time = time.time() - last_time

    gantt_result = env.validate_gantt()[0]
    if not gantt_result:
        print("Scheduling Error！！！！！！")

    return copy.deepcopy(env.makespan_batch), spend_time


if __name__ == "__main__":
    main()
