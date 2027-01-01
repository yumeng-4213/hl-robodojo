"""Episode loop. The policy returns short chunks of joint commands; it sees a fresh observation before each chunk."""


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        envs = list(TASK_ENV.get_running_env_idx_list())
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(envs))
        chunks = []
        for i in range(len(envs)):          # one by one: planning takes a while and a single call has a time limit
            c = model_client.call(func_name="get_action_batch", obs=[i])
            if not c or not c[0]:
                return  # probe mode: only the first observation was wanted; or all done
            chunks += c
        for k in range(len(chunks[0])):
            TASK_ENV.take_action_batch([c[k] for c in chunks], envs)
            if TASK_ENV.is_episode_end():
                return
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [i for i, e in enumerate(envs) if e in running]
            chunks, envs = [chunks[i] for i in keep], [envs[i] for i in keep]


def eval_one_episode(TASK_ENV, model_client):
    raise RuntimeError("HLKitA_imitate_sorting_sequence_v2 runs with eval_batch: true")
