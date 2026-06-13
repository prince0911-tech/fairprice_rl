"""Training loop for FairPrice-RL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from fairprice_rl.agent import PPOLagrangianAgent
from fairprice_rl.environment import DynamicPricingEnv
from fairprice_rl.scenarios import ScenarioScheduler, create_scenario_from_config
from fairprice_rl.utils import load_config, set_seed, setup_logging

console = Console()
app = typer.Typer()


class Trainer:
    """Orchestrates the training process."""

    def __init__(self, config: dict):
        self.config = config
        train_cfg = config["training"]
        agent_cfg = config["agent"]

        self.total_timesteps = train_cfg["total_timesteps"]
        self.eval_frequency = train_cfg["eval_frequency"]
        self.eval_episodes = train_cfg["eval_episodes"]
        self.checkpoint_frequency = train_cfg["checkpoint_frequency"]
        self.rollout_steps = agent_cfg["rollout_steps"]
        self.log_dir = Path(train_cfg["log_dir"])
        self.checkpoint_dir = Path(train_cfg["checkpoint_dir"])
        self.seed = train_cfg["seed"]

        set_seed(self.seed)

        # Create training environment with random scenario injection
        self.train_scheduler = ScenarioScheduler(
            rng=np.random.default_rng(self.seed)
        )
        self.env = DynamicPricingEnv(config, self.train_scheduler)

        # Create evaluation environments for each scenario
        self.eval_envs: dict[str, DynamicPricingEnv] = {}
        scenarios_cfg = config.get("scenarios", {})
        rng = np.random.default_rng(self.seed + 1000)
        for name, scen_cfg in scenarios_cfg.items():
            scheduler = ScenarioScheduler(rng=rng)
            scenario = create_scenario_from_config(name, scen_cfg, rng=rng)
            scheduler.add_scenario(scenario)
            self.eval_envs[name] = DynamicPricingEnv(config, scheduler)

        obs_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.shape[0]
        self.agent = PPOLagrangianAgent(config, obs_dim, action_dim)
        self.writer = setup_logging(self.log_dir)
        self.best_eval_reward = -float("inf")

    def train(self) -> dict[str, Any]:
        """Run the full training loop."""
        console.print("[bold green]Starting FairPrice-RL Training[/bold green]")
        console.print(f"  Total timesteps: {self.total_timesteps:,}")
        console.print(f"  Rollout steps: {self.rollout_steps}")
        console.print(f"  Seed: {self.seed}")

        global_step = 0
        num_updates = 0
        training_stats: list[dict[str, float]] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Training...", total=self.total_timesteps)

            while global_step < self.total_timesteps:
                # Inject random scenarios during training
                self._maybe_inject_scenario(global_step)

                # Collect rollout
                obs, _ = self.env.reset(seed=self.seed + global_step)
                episode_reward = 0.0

                for _ in range(self.rollout_steps):
                    action, log_prob, value, constraint_value = (
                        self.agent.select_action(obs)
                    )
                    next_obs, reward, terminated, truncated, info = self.env.step(action)
                    done = terminated or truncated

                    self.agent.buffer.add(
                        state=obs,
                        action=action,
                        reward=reward,
                        constraint_cost=info.get("constraint_cost", 0.0),
                        log_prob=log_prob,
                        value=value,
                        constraint_value=constraint_value,
                        done=done,
                    )

                    obs = next_obs
                    episode_reward += reward
                    global_step += 1

                    if done:
                        obs, _ = self.env.reset(seed=self.seed + global_step)
                        episode_reward = 0.0

                    if global_step >= self.total_timesteps:
                        break

                # PPO update
                update_stats = self.agent.update()
                num_updates += 1

                if update_stats:
                    training_stats.append(update_stats)
                    self._log_training(update_stats, global_step)

                # Evaluation
                if global_step % self.eval_frequency < self.rollout_steps:
                    eval_results = self._evaluate()
                    self._log_evaluation(eval_results, global_step)

                    avg_eval_reward = np.mean(
                        [r["mean_reward"] for r in eval_results.values()]
                    )
                    if avg_eval_reward > self.best_eval_reward:
                        self.best_eval_reward = avg_eval_reward
                        self.agent.save(self.checkpoint_dir / "best_model.pt")

                # Checkpoint
                if global_step % self.checkpoint_frequency < self.rollout_steps:
                    self.agent.save(
                        self.checkpoint_dir / f"checkpoint_{global_step}.pt"
                    )

                progress.update(task, completed=min(global_step, self.total_timesteps))

        # Final save
        self.agent.save(self.checkpoint_dir / "final_model.pt")
        self.writer.close()

        console.print("[bold green]Training complete![/bold green]")
        return {"training_stats": training_stats, "total_updates": num_updates}

    def _maybe_inject_scenario(self, step: int) -> None:
        """Randomly inject scenarios during training for robustness."""
        rng = np.random.default_rng(self.seed + step)
        self.train_scheduler.clear()
        scenarios_cfg = self.config.get("scenarios", {})
        for name, scen_cfg in scenarios_cfg.items():
            if rng.random() < 0.3:  # 30% chance each scenario is active
                scenario = create_scenario_from_config(name, scen_cfg, rng=rng)
                self.train_scheduler.add_scenario(scenario)

    def _evaluate(self) -> dict[str, dict[str, float]]:
        """Evaluate agent on all scenario environments."""
        results: dict[str, dict[str, float]] = {}
        for name, env in self.eval_envs.items():
            rewards = []
            violations = []
            revenues = []
            for ep in range(self.eval_episodes):
                obs, _ = env.reset(seed=self.seed + 10000 + ep)
                ep_reward = 0.0
                ep_revenue = 0.0
                done = False
                while not done:
                    action, _, _, _ = self.agent.select_action(obs)
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    ep_revenue += info.get("revenue", 0.0)
                    done = terminated or truncated
                rewards.append(ep_reward)
                violations.append(info.get("violation_rate", 0.0))
                revenues.append(ep_revenue)

            results[name] = {
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "mean_violation_rate": float(np.mean(violations)),
                "mean_revenue": float(np.mean(revenues)),
            }
        return results

    def _log_training(self, stats: dict[str, float], step: int) -> None:
        for key, value in stats.items():
            self.writer.add_scalar(f"train/{key}", value, step)

    def _log_evaluation(
        self, results: dict[str, dict[str, float]], step: int
    ) -> None:
        for scenario_name, metrics in results.items():
            for key, value in metrics.items():
                self.writer.add_scalar(f"eval/{scenario_name}/{key}", value, step)


@app.command()
def train(config: str = typer.Option("configs/default.yaml", help="Path to config file")):
    """Train the FairPrice-RL agent."""
    cfg = load_config(config)
    trainer = Trainer(cfg)
    trainer.train()


def cli():
    app()


if __name__ == "__main__":
    cli()
