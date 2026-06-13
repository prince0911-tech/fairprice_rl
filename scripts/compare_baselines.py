"""Baseline comparison script for FairPrice-RL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from fairprice_rl.agent import PPOLagrangianAgent
from fairprice_rl.evaluate import Evaluator
from fairprice_rl.train import Trainer
from fairprice_rl.utils import load_config
from fairprice_rl.visualization import plot_pareto_frontier

console = Console()
app = typer.Typer(help="FairPrice-RL Baseline Comparison")


@app.command()
def compare(
    config: str = typer.Option("configs/default.yaml", help="Path to config file"),
    checkpoint: str = typer.Option(
        "", help="Path to pre-trained model. If empty, trains a new one."
    ),
    episodes: int = typer.Option(20, help="Number of evaluation episodes"),
    output_dir: str = typer.Option("plots", help="Output directory for plots"),
    skip_training: bool = typer.Option(False, help="Skip training, use checkpoint only"),
):
    """Compare FairPrice-RL against baselines."""
    cfg = load_config(config)

    # Train or load FairPrice-RL agent
    if not skip_training and not checkpoint:
        console.print("[bold]=== Training FairPrice-RL ===[/bold]")
        trainer = Trainer(cfg)
        trainer.train()
        checkpoint = str(
            Path(cfg["training"]["checkpoint_dir"]) / "best_model.pt"
        )

    # Evaluate all methods
    console.print("\n[bold]=== Evaluating All Methods ===[/bold]")

    evaluator = Evaluator(cfg, checkpoint if checkpoint else None)

    # FairPrice-RL
    console.print("\n[cyan]FairPrice-RL (PPO-Lagrangian):[/cyan]")
    if checkpoint:
        fairprice_results = evaluator.evaluate_all_scenarios(episodes)
        evaluator.print_results_table(fairprice_results, "FairPrice-RL")
    else:
        fairprice_results = {}
        console.print("  [yellow]Skipped (no checkpoint)[/yellow]")

    # Random baseline
    console.print("\n[cyan]Random Pricing Baseline:[/cyan]")
    random_results = evaluator.evaluate_random_baseline(episodes)
    evaluator.print_results_table(random_results, "Random Baseline")

    # Rule-based baseline
    console.print("\n[cyan]Rule-Based Price Cap Baseline:[/cyan]")
    rule_results = evaluator.evaluate_rule_based_baseline(episodes)
    evaluator.print_results_table(rule_results, "Rule-Based Baseline")

    # Hard-clip baseline
    console.print("\n[cyan]Hard-Clip Safety Baseline:[/cyan]")
    hard_clip_results = evaluator.evaluate_hard_clip_baseline(episodes)
    evaluator.print_results_table(hard_clip_results, "Hard-Clip Baseline")

    # Comparison table
    console.print("\n[bold]=== Comparison Summary ===[/bold]")
    table = Table(title="Method Comparison (averaged across scenarios)")
    table.add_column("Method", style="cyan")
    table.add_column("Avg Revenue", justify="right")
    table.add_column("Avg Violation Rate", justify="right", style="red")

    methods = [
        ("FairPrice-RL", fairprice_results),
        ("Random", random_results),
        ("Rule-Based", rule_results),
        ("Hard-Clip", hard_clip_results),
    ]

    pareto_points = []
    for name, results in methods:
        if not results:
            continue
        avg_rev = np.mean([r.get("mean_revenue", 0) for r in results.values()])
        avg_viol = np.mean([r.get("mean_violation_rate", 0) for r in results.values()])
        table.add_row(name, f"{avg_rev:,.0f}", f"{avg_viol:.4f}")
        pareto_points.append({
            "label": name,
            "mean_revenue": float(avg_rev),
            "mean_violation_rate": float(avg_viol),
        })

    console.print(table)

    # Pareto frontier plot
    if pareto_points:
        plot_pareto_frontier(pareto_points, output_dir)
        console.print(f"\nPareto frontier plot saved to {output_dir}/pareto_frontier.png")


if __name__ == "__main__":
    app()
