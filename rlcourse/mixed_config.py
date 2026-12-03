"""Hydra overrides for the three mixed-task runs (verl 76e837e0bfcb). Writes overrides.json; never launches.

Shared by OPD / RLVR / RM: same data, seed, batch (20 tasks x 4 rollouts; 5,000 / 20 = 250 updates, so the
drop_last=True train dataloader drops nothing), lr, lengths, sampling, validation and checkpoint policy.
Method differences: the learning signal (teacher token scores / verifier / frozen RM); the regulariser
(RLVR and RM add a KL loss to the frozen initial policy, coef 0.001; OPD has no extra KL loss, its reverse-KL
to the teacher is the objective, as in our earlier math-only OPD run; OPD also needs rollout log-probs); and the GPU
split (RLVR: 4 actor GPUs; OPD and RM: 2 actor GPUs + 2 GPUs for the 8B teacher / RM), which changes speed only.
Checkpoints: every 50 updates, only the latest kept (max_actor_ckpt_to_keep=1), resume_mode=auto, so a crash
resumes instead of restarting and only the final checkpoint remains at the end (user decision: final only).
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def q(v):
    return json.dumps(str(v))


def overrides(method, data_dir, run_dir, student, teacher, rm, steps_total=250, seed=42,
              batch=20, rollouts=4, prompt_len=4096, response_len=2048, test_freq=50, logger="console", save_freq=50):
    actor_gpus = 4 if method == "rlvr" else 2
    total = prompt_len + response_len
    tok_per_gpu = 4 * total
    o = [
        f"data.train_files={q(Path(data_dir) / 'train.parquet')}",
        f"data.val_files={q(Path(data_dir) / 'dev.parquet')}",
        f"data.train_batch_size={batch}",
        "data.train_max_samples=-1", "data.val_max_samples=-1",
        "data.filter_overlong_prompts=false", "data.truncation=error",
        f"data.max_prompt_length={prompt_len}", f"data.max_response_length={response_len}",
        f"data.seed={seed}", "data.shuffle=true", "data.return_raw_chat=true",
        "+data.apply_chat_template_kwargs.enable_thinking=false",
        f"actor_rollout_ref.model.path={q(student)}",
        "actor_rollout_ref.model.use_remove_padding=true",
        "actor_rollout_ref.model.enable_gradient_checkpointing=true",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={batch}",
        "actor_rollout_ref.actor.ppo_epochs=1",
        f"actor_rollout_ref.actor.data_loader_seed={seed}",
        "actor_rollout_ref.actor.use_dynamic_bsz=true",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={tok_per_gpu}",
        "actor_rollout_ref.actor.fsdp_config.param_offload=false",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
        f"actor_rollout_ref.actor.fsdp_config.seed={seed}",
        "actor_rollout_ref.actor.entropy_coeff=0.0",
        "actor_rollout_ref.actor.use_kl_loss=" + ("false" if method == "opd" else "true"),
        "actor_rollout_ref.actor.kl_loss_coef=0.001",
        "actor_rollout_ref.ref.strategy=fsdp2",
        "actor_rollout_ref.ref.fsdp_config.param_offload=false",
        f"actor_rollout_ref.ref.fsdp_config.seed={seed}",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true",
        f"actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={tok_per_gpu}",
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
        f"actor_rollout_ref.rollout.seed={seed}",
        f"actor_rollout_ref.rollout.n={rollouts}",
        "actor_rollout_ref.rollout.temperature=1.0",
        f"actor_rollout_ref.rollout.prompt_length={prompt_len}",
        f"actor_rollout_ref.rollout.response_length={response_len}",
        f"actor_rollout_ref.rollout.max_model_len={total + 1}",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true",
        f"actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu={tok_per_gpu}",
        "actor_rollout_ref.rollout.val_kwargs.temperature=0",
        "actor_rollout_ref.rollout.val_kwargs.do_sample=false",
        "actor_rollout_ref.rollout.val_kwargs.n=1",
        "actor_rollout_ref.rollout.agent.num_workers=8",
        "actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent",
        "algorithm.adv_estimator=grpo", "algorithm.use_kl_in_reward=false",
        "algorithm.filter_groups.enable=false",
        f"trainer.logger={logger}", "trainer.project_name=RLCourse",
        f"trainer.experiment_name={Path(run_dir).name}",
        f"trainer.default_local_dir={q(Path(run_dir) / 'checkpoints')}",
        f"trainer.validation_data_dir={q(Path(run_dir) / 'dev_generations')}",
        f"trainer.rollout_data_dir={q(Path(run_dir) / 'train_generations')}",
        f"trainer.n_gpus_per_node={actor_gpus}", "trainer.nnodes=1",
        "trainer.total_epochs=1", "trainer.total_training_steps=null",
        "trainer.val_before_train=true", f"trainer.test_freq={test_freq}",
        f"trainer.save_freq={save_freq}", "trainer.resume_mode=auto", "trainer.max_actor_ckpt_to_keep=1",
        "trainer.balance_batch=true",
        f"reward.custom_reward_function.path={q(HERE / 'rlc_rewards.py')}",
        "reward.custom_reward_function.name=" + {"rlvr": "compute_score_rlvr", "opd": "compute_score_opd",
                                                 "rm": "compute_score_rm"}[method],
        "reward.reward_model.enable=" + ("true" if method == "rm" else "false"),
        "distillation.enabled=" + ("true" if method == "opd" else "false"),
    ]
    if method == "rm":
        o += [
            "reward.reward_model.enable_resource_pool=true",
            "reward.reward_model.n_gpus_per_node=2", "reward.reward_model.nnodes=1",
            f"reward.reward_model.model_path={q(rm)}",
            "reward.reward_model.rollout.name=vllm",
            "reward.reward_model.rollout.tensor_model_parallel_size=1",
            "reward.reward_model.rollout.gpu_memory_utilization=0.8",
            "reward.reward_model.rollout.max_model_len=8192",
            # Observed in an earlier RM run: a dedicated RM pool initialised asleep unless the cache engine is kept.
            "reward.reward_model.rollout.free_cache_engine=false",
            f"reward.reward_model.rollout.seed={seed}",
        ]
    if method == "opd":
        o += [
            "actor_rollout_ref.rollout.calculate_log_probs=true",
            "distillation.nnodes=1", "distillation.n_gpus_per_node=2",
            f"distillation.teacher_models.teacher_model.model_path={q(teacher)}",
            "distillation.teacher_models.teacher_model.inference.name=vllm",
            "distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1",
            "distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.8",
            f"distillation.teacher_models.teacher_model.inference.max_model_len={total + 1}",
            "distillation.distillation_loss.loss_mode=k1",
            "distillation.distillation_loss.use_policy_gradient=true",
            "distillation.distillation_loss.use_task_rewards=false",
            "distillation.distillation_loss.policy_loss_mode=vanilla",
        ]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["rlvr", "opd", "rm"], required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--rm", required=True)
    ap.add_argument("--steps-total", type=int, default=250)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--test-freq", type=int, default=50)
    ap.add_argument("--logger", default="console")
    ap.add_argument("--extra", nargs="*", default=[], help="additional overrides (e.g. smoke limits)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--validate-with", help="verl source dir: compose with Hydra and save resolved yaml")
    a = ap.parse_args()
    o = overrides(a.method, a.data_dir, a.run_dir, a.student, a.teacher, a.rm, steps_total=a.steps_total,
                  batch=a.batch, test_freq=a.test_freq, logger=a.logger) + list(a.extra)
    Path(a.out).write_text(json.dumps(o, indent=1) + "\n")
    if a.validate_with:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        with initialize_config_dir(config_dir=str(Path(a.validate_with) / "verl/trainer/config"), version_base=None):
            cfg = compose(config_name="ppo_trainer", overrides=o)
        Path(a.out).with_suffix(".resolved.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    print(a.out, len(o))


if __name__ == "__main__":
    main()
