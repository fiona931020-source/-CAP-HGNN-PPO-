import gym
import env
import PPO_model
import torch
import time
import os
import copy
from env.fjsp_env import FJSPEnv

def get_validate_env(env_paras):
    '''
    Generate and return the validation environment from the validation set ()
    '''
    file_path = "./data_dev/{0}{1}/".format(env_paras["num_jobs"], str.zfill(str(env_paras["num_mas"]),2))
    valid_data_files = [
        os.path.join(file_path, file_name)
        for file_name in os.listdir(file_path)
        if file_name.endswith(".fjs")
    ]
    valid_data_files.sort()
    if len(valid_data_files) < env_paras["batch_size"]:
        raise ValueError(
            f"Validation folder {file_path} has only {len(valid_data_files)} .fjs files, "
            f"but batch_size is {env_paras['batch_size']}."
        )
    valid_data_files = valid_data_files[:env_paras["batch_size"]]
    env = FJSPEnv(case=valid_data_files, env_paras=env_paras, data_source='file')
    return env

def validate(env_paras, env, model_policy):
    '''
    Validate the policy during training, and the process is similar to test
    '''
    start = time.time()
    batch_size = env_paras["batch_size"]
    memory = PPO_model.Memory()
    print('There are {0} dev instances.'.format(batch_size))  # validation set is also called development set
    state = env.state
    done = False
    dones = env.done_batch
    while not done:
        with torch.no_grad():
            actions = model_policy.act(state, memory, dones, flag_sample=False, flag_train=False)
        state, rewards, dones = env.step(actions)
        done = dones.all()
    gantt_result = env.validate_gantt()[0]
    if not gantt_result:
        print("Scheduling Error！！！！！！")
    makespan = copy.deepcopy(env.makespan_batch.mean())
    makespan_batch = copy.deepcopy(env.makespan_batch)
    env.reset()
    print('validating time: ', time.time() - start, '\n')
    return makespan, makespan_batch
