"""End-to-end experiment runner for FairPrice-RL."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from fairprice_rl.evaluate import Evaluator
from fairprice_rl.train import Trainer
from fairprice_rl.utils import load_config
from fairprice_rl.visualization import (
    plot_demand_surge_response,
    plot_price_trajectories,
    plot_revenue_decomposition,
    plot_training_curves,
)

console = Console()
app = typer.Typer(help="FairPrice-RL Experiment Runner")


@app.command()
def train(
    config: str = typer.Option("configs/default.yaml", help="Path to config file"),
):
    """Train the FairPrice-RL agent."""
    cfg = load_config(config)
    trainer = Trainer(cfg)
    result = trainer.train()

    console.print(f"\n[bold]Training complete. Total updates: {result['total_updates']}[/bold]")
    plot_training_curves(result["training_stats"])
    console.print("Training curves saved to plots/")


@app.command()
def evaluate(
    config: str = typer.Option("configs/default.yaml", help="Path to config file"),
    checkpoint: str = typer.Option(
        "checkpoints/best_model.pt", help="Path to model checkpoint"
    ),
    episodes: int = typer.Option(20, help="Number of evaluation episodes"),
    output_dir: str = typer.Option("plots", help="Output directory for plots"),
):
    """Evaluate a trained agent on all scenarios."""
    cfg = load_config(config)
    evaluator = Evaluator(cfg, checkpoint)

    console.print("[bold green]Evaluating FairPrice-RL Agent[/bold green]")
    results = evaluator.evaluate_all_scenarios(episodes)
    evaluator.print_results_table(results, "FairPrice-RL Evaluation")

    # Generate plots
    num_essential = cfg["environment"]["num_essential"]
    for name, res in results.items():
        plot_price_trajectories(res, num_essential, output_dir)
        plot_demand_surge_response(res, num_essential, output_dir)
    plot_revenue_decomposition(results, output_dir)

    console.print(f"Plots saved to {output_dir}/")


@app.command()
def run_all(
    config: str = typer.Option("configs/default.yaml", help="Path to config file"),
    output_dir: str = typer.Option("plots", help="Output directory for plots"),
):
    """Train, evaluate, and generate all plots."""
    cfg = load_config(config)

    # Train
    console.print("[bold]=== Phase 1: Training ===[/bold]")
    trainer = Trainer(cfg)
    train_result = trainer.train()
    plot_training_curves(train_result["training_stats"], output_dir)

    # Evaluate
    console.print("\n[bold]=== Phase 2: Evaluation ===[/bold]")
    checkpoint_path = Path(cfg["training"]["checkpoint_dir"]) / "best_model.pt"
    evaluator = Evaluator(cfg, checkpoint_path)
    results = evaluator.evaluate_all_scenarios()
    evaluator.print_results_table(results, "FairPrice-RL Results")

    # Generate plots
    num_essential = cfg["environment"]["num_essential"]
    for name, res in results.items():
        plot_price_trajectories(res, num_essential, output_dir)
        plot_demand_surge_response(res, num_essential, output_dir)
    plot_revenue_decomposition(results, output_dir)

    # Summary
    console.print("\n[bold]=== Summary ===[/bold]")
    table = Table(title="Final Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Total Updates", str(train_result["total_updates"]))
    if train_result["training_stats"]:
        last = train_result["training_stats"][-1]
        table.add_row("Final \u03bb", f"{last.get('lagrange_lambda', 0):.4f}")
        table.add_row("Final Avg Reward", f"{last.get('avg_reward', 0):.2f}")
        table.add_row("Final Constraint Cost", f"{last.get('avg_constraint_cost', 0):.4f}")
    console.print(table)
    console.print(f"\nAll plots saved to {output_dir}/")


if __name__ == "__main__":
    app()
