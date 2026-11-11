"""Project-local W&B logger compatible with W&B 0.30 and RSL-RL 5."""

from dataclasses import asdict
import os
from pathlib import Path

from rsl_rl.utils.wandb_log_writer import WandbLogWriter
from torch.utils.tensorboard import SummaryWriter


class LocalWandbLogWriter(WandbLogWriter):
    """Keep RSL-RL metrics/uploads without the removed start_method setting."""

    def __init__(self, log_dir: str, project_name: str, resume_run_id: str | None = None, resume_entity: str | None = None) -> None:
        import wandb

        SummaryWriter.__init__(self, log_dir, flush_secs=10)
        try:
            wandb.init(
                project=project_name,
                entity=resume_entity or os.environ.get("WANDB_ENTITY") or os.environ.get("WANDB_USERNAME"),
                id=resume_run_id,
                resume="must" if resume_run_id else None,
                name=os.environ.get("WANDB_NAME") or Path(log_dir).name,
                dir=log_dir,
                config={"log_dir": log_dir},
            )
        except Exception:
            self.close()
            raise
        self.run_id = wandb.run.id
        self.run_entity = wandb.run.entity
        self.project_name = project_name
        self.logged_videos = set()
        wandb.define_metric("metric_step")
        wandb.define_metric("*", step_metric="metric_step")
        print(f"WANDB_RUN_URL {wandb.run.url}", flush=True)

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False):
        import wandb

        SummaryWriter.add_scalar(
            self, tag, scalar_value, global_step=global_step,
            walltime=walltime, new_style=new_style,
        )
        # RSL-RL mixes iteration and elapsed-time coordinates. Explicit W&B
        # history steps would discard later scalars with smaller coordinates.
        metrics = {tag: scalar_value}
        if global_step is not None:
            metrics["metric_step"] = global_step
        wandb.log(metrics)

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        import wandb
        config = env_cfg if isinstance(env_cfg, dict) else (env_cfg.to_dict() if hasattr(env_cfg, "to_dict") else asdict(env_cfg))
        # Resume kwargs/logging settings may change while PPO settings are
        # separately checked against the checkpoint's run signature.
        wandb.config.update({"train_cfg": train_cfg, "env_cfg": config}, allow_val_change=True)
