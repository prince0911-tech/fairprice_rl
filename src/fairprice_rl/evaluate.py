"""Evaluation and analysis for FairPrice-RL."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from fairprice_rl.agent import PPOLagrangianAgent
from fairprice_rl.environment import DynamicPricingEnv
from fairprice_rl.scenarios import ScenarioScheduler, create_scenario_from_config
from fairprice_rl.utils import load_config, set_seed

console = Console()
app = typer.Typer()


class Evaluator:
    """Evaluates trained agents and compares against baselines."""

    def __init__(self, config: dict, checkpoint_path: str | Path | None = None):
        self.config = config
        self.seed = config["training"]["seed"]
        set_seed(self.seed)

        obs_dim = config["environment"]["num_products"] * 7
        action_dim = config["environment"]["num_products"]

        self.agent: PPOLagrangianAgent | None = None
        if checkpoint_path is not None:
            self.agent = PPOLagrangianAgent(config, obs_dim, action_dim)
            self.agent.load(checkpoint_path)

    def evaluate_scenario(
        self,
        scenario_name: str,
        num_episodes: int = 20,
        agent: PPOLagrangianAgent | None = None,
    ) -> dict[str, Any]:
        """Evaluate on a specific scenario."""
        agent = agent or self.agent
        scenarios_cfg = self.config.get("scenarios", {})
        rng = np.random.default_rng(self.seed)

        scheduler = ScenarioScheduler(rng=rng)
        if scenario_name in scenarios_cfg:
            scenario = create_scenario_from_config(
                scenario_name, scenarios_cfg[scenario_name], rng=rng
            )
            scheduler.add_scenario(scenario)

        env = DynamicPricingEnv(self.config, scheduler)

        all_rewards: list[float] = []
        all_revenues: list[float] = []
        all_violations: list[float] = []
        all_essential_markups: list[float] = []
        all_non_essential_markups: list[float] = []
        price_trajectories: list[list[np.ndarray]] = []

        for ep in range(num_episodes):
            obs, _ = env.reset(seed=self.seed + ep)
            ep_reward = 0.0
            ep_revenue = 0.0
            ep_prices: list[np.ndarray] = []
            done = False

            while not done:
                if agent is not None:
                    action, _, _, _ = agent.select_action(obs)
                else:
                    action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_revenue += info.get("revenue", 0.0)
                ep_prices.append(info.get("prices", np.zeros(1)))
                done = terminated or truncated

            all_rewards.append(ep_reward)
            all_revenues.append(ep_revenue)
            all_violations.append(info.get("violation_rate", 0.0))
            details = info.get("constraint_details", {})
            all_essential_markups.append(details.get("mean_essential_markup", 0.0))
            all_non_essential_markups.append(details.get("mean_non_essential_markup", 0.0))
            price_trajectories.append(ep_prices)

        return {
            "scenario": scenario_name,
            "mean_reward": float(np.mean(all_rewards)),
            "std_reward": float(np.std(all_rewards)),
            "mean_revenue": float(np.mean(all_revenues)),
            "std_revenue": float(np.std(all_revenues)),
            "mean_violation_rate": float(np.mean(all_violations)),
            "mean_essential_markup": float(np.mean(all_essential_markups)),
            "mean_non_essential_markup": float(np.mean(all_non_essential_markups)),
            "price_trajectories": price_trajectories,
        }

    def evaluate_all_scenarios(
        self, num_episodes: int = 20
    ) -> dict[str, dict[str, Any]]:
        """Evaluate on all configured scenarios."""
        results = {}
        scenarios_cfg = self.config.get("scenarios", {})
        for name in scenarios_cfg:
            console.print(f"  Evaluating scenario: [cyan]{name}[/cyan]")
            results[name] = self.evaluate_scenario(name, num_episodes)
        return results

    def evaluate_random_baseline(
        self, num_episodes: int = 20
    ) -> dict[str, dict[str, Any]]:
        """Evaluate random pricing baseline on all scenarios."""
        return self._evaluate_baseline("random", num_episodes)

    def evaluate_rule_based_baseline(
        self, num_episodes: int = 20
    ) -> dict[str, dict[str, Any]]:
        """Evaluate rule-based price cap baseline on all scenarios."""
        return self._evaluate_baseline("rule_based", num_episodes)

    def evaluate_hard_clip_baseline(
        self, num_episodes: int = 20
    ) -> dict[str, dict[str, Any]]:
        """Evaluate a fairness-safe hard-clip baseline on all scenarios."""
        return self._evaluate_baseline("hard_clip", num_episodes)

    def _evaluate_baseline(
        self, baseline_type: str, num_episodes: int
    ) -> dict[str, dict[str, Any]]:
        """Evaluate a baseline strategy."""
        results = {}
        scenarios_cfg = self.config.get("scenarios", {})
        rng = np.random.default_rng(self.seed + 5000)
        env_config = self.config
        if baseline_type == "hard_clip":
            env_config = deepcopy(self.config)
            env_config["fairness"]["constraint_type"] = "hard_clip"

        for scenario_name, scen_cfg in scenarios_cfg.items():
            scheduler = ScenarioScheduler(rng=rng)
            scenario = create_scenario_from_config(scenario_name, scen_cfg, rng=rng)
            scheduler.add_scenario(scenario)
            env = DynamicPricingEnv(env_config, scheduler)

            all_rewards: list[float] = []
            all_revenues: list[float] = []
            all_violations: list[float] = []
            all_essential_markups: list[float] = []
            all_non_essential_markups: list[float] = []

            for ep in range(num_episodes):
                obs, _ = env.reset(seed=self.seed + ep)
                ep_reward = 0.0
                ep_revenue = 0.0
                done = False

                while not done:
                    if baseline_type == "random":
                        action = env.action_space.sample()
                    else:
                        # Keep essentials slightly below the configured cap to avoid
                        # floating-point equality issues while staying fairness-safe.
                        action = np.ones(env.num_products, dtype=np.float32)
                        essential_cap = self.config["fairness"]["max_essential_markup"]
                        action[env.is_essential] = 1.0 + max(essential_cap - 0.01, 0.0)
                        action[~env.is_essential] = 1.5

                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_reward += reward
                    ep_revenue += info.get("revenue", 0.0)
                    done = terminated or truncated

                all_rewards.append(ep_reward)
                all_revenues.append(ep_revenue)
                all_violations.append(info.get("violation_rate", 0.0))
                details = info.get("constraint_details", {})
                all_essential_markups.append(details.get("mean_essential_markup", 0.0))
                all_non_essential_markups.append(
                    details.get("mean_non_essential_markup", 0.0)
                )

            results[scenario_name] = {
                "scenario": scenario_name,
                "baseline": baseline_type,
                "mean_reward": float(np.mean(all_rewards)),
                "std_reward": float(np.std(all_rewards)),
                "mean_revenue": float(np.mean(all_revenues)),
                "mean_violation_rate": float(np.mean(all_violations)),
                "mean_essential_markup": float(np.mean(all_essential_markups)),
                "mean_non_essential_markup": float(np.mean(all_non_essential_markups)),
            }
        return results

    @staticmethod
    def results_to_dataframe(
        results: dict[str, dict[str, Any]]
    ) -> pd.DataFrame:
        """Convert evaluation results to a pandas DataFrame."""
        rows = []
        for scenario_name, metrics in results.items():
            row = {"scenario": scenario_name}
            for key, value in metrics.items():
                if not isinstance(value, (list, np.ndarray)):
                    row[key] = value
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def print_results_table(results: dict[str, dict[str, Any]], title: str = "Results") -> None:
        """Print results as a Rich table."""
        table = Table(title=title)
        table.add_column("Scenario", style="cyan")
        table.add_column("Mean Reward", justify="right")
        table.add_column("Mean Revenue", justify="right")
        table.add_column("Violation Rate", justify="right", style="red")
        table.add_column("Ess. Markup", justify="right")

        for name, metrics in results.items():
            table.add_row(
                name,
                f"{metrics.get('mean_reward', 0):.2f}",
                f"{metrics.get('mean_revenue', 0):.0f}",
                f"{metrics.get('mean_violation_rate', 0):.4f}",
                f"{metrics.get('mean_essential_markup', 0):.4f}",
            )
        console.print(table)


@app.command()
def evaluate(
    config: str = typer.Option("configs/default.yaml", help="Path to config file"),
    checkpoint: str = typer.Option(..., help="Path to model checkpoint"),
    episodes: int = typer.Option(20, help="Number of evaluation episodes"),
):
    """Evaluate a trained FairPrice-RL agent."""
    cfg = load_config(config)
    evaluator = Evaluator(cfg, checkpoint)
    console.print("[bold green]Evaluating FairPrice-RL Agent[/bold green]")
    results = evaluator.evaluate_all_scenarios(episodes)
    evaluator.print_results_table(results, "FairPrice-RL Results")


def cli():
    app()


if __name__ == "__main__":
    cli()
