"""Episode loop. The policy returns short chunks of joint commands; it sees a fresh observation before each chunk."""


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        envs = list(TASK_ENV.get_running_env_idx_list())
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(envs))
        chunks = model_client.call(func_name="get_action_batch", obs=envs)
        if not chunks or not chunks[0]:
            return  # probe mode: only the first observation was wanted
        for k in range(len(chunks[0])):
            TASK_ENV.take_action_batch([c[k] for c in chunks], envs)
            if TASK_ENV.is_episode_end():
                return
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [i for i, e in enumerate(envs) if e in running]
            chunks, envs = [chunks[i] for i in keep], [envs[i] for i in keep]


def eval_one_episode(TASK_ENV, model_client):
    raise RuntimeError("HLKitC_match_and_pick_from_conveyor_v2 runs with eval_batch: true")
