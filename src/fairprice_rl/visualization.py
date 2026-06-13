"""Plotting utilities for FairPrice-RL."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_training_curves(
    training_stats: list[dict[str, float]],
    output_dir: str | Path = "plots",
) -> None:
    """Plot reward, constraint cost, and lambda over training."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    if not training_stats:
        return

    steps = list(range(len(training_stats)))
    rewards = [s.get("avg_reward", 0) for s in training_stats]
    costs = [s.get("avg_constraint_cost", 0) for s in training_stats]
    lambdas = [s.get("lagrange_lambda", 0) for s in training_stats]
    policy_losses = [s.get("policy_loss", 0) for s in training_stats]
    entropies = [s.get("entropy", 0) for s in training_stats]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("FairPrice-RL Training Curves", fontsize=16)

    axes[0, 0].plot(steps, rewards, color="#2196F3", alpha=0.7)
    axes[0, 0].set_title("Average Reward")
    axes[0, 0].set_xlabel("Update")
    axes[0, 0].set_ylabel("Reward")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(steps, costs, color="#F44336", alpha=0.7)
    axes[0, 1].set_title("Average Constraint Cost")
    axes[0, 1].set_xlabel("Update")
    axes[0, 1].set_ylabel("Cost")
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(steps, lambdas, color="#4CAF50", alpha=0.7)
    axes[0, 2].set_title("Lagrangian Multiplier (\u03bb)")
    axes[0, 2].set_xlabel("Update")
    axes[0, 2].set_ylabel("\u03bb")
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].plot(steps, policy_losses, color="#FF9800", alpha=0.7)
    axes[1, 0].set_title("Policy Loss")
    axes[1, 0].set_xlabel("Update")
    axes[1, 0].set_ylabel("Loss")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(steps, entropies, color="#9C27B0", alpha=0.7)
    axes[1, 1].set_title("Entropy")
    axes[1, 1].set_xlabel("Update")
    axes[1, 1].set_ylabel("Entropy")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].scatter(costs, rewards, alpha=0.3, s=10, color="#607D8B")
    axes[1, 2].set_title("Reward vs Constraint Cost")
    axes[1, 2].set_xlabel("Constraint Cost")
    axes[1, 2].set_ylabel("Reward")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_price_trajectories(
    eval_results: dict[str, Any],
    num_essential: int = 15,
    output_dir: str | Path = "plots",
) -> None:
    """Plot price trajectories for essential vs non-essential during a scenario."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    trajectories = eval_results.get("price_trajectories", [])
    if not trajectories:
        return

    prices_over_time = trajectories[0]
    if not prices_over_time:
        return

    steps = list(range(len(prices_over_time)))
    essential_prices = [p[:num_essential].mean() for p in prices_over_time]
    non_essential_prices = [p[num_essential:].mean() for p in prices_over_time]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(steps, essential_prices, label="Essential (avg)", color="#F44336", linewidth=2)
    ax.plot(steps, non_essential_prices, label="Non-Essential (avg)", color="#2196F3", linewidth=2)
    ax.set_title(f"Price Trajectories - {eval_results.get('scenario', 'Unknown')}")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Average Price")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    scenario = eval_results.get("scenario", "unknown")
    plt.savefig(output_dir / f"prices_{scenario}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_pareto_frontier(
    results: list[dict[str, float]],
    output_dir: str | Path = "plots",
) -> None:
    """Plot revenue vs fairness violation rate (Pareto frontier)."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    if not results:
        return

    revenues = [r["mean_revenue"] for r in results]
    violations = [r["mean_violation_rate"] for r in results]
    labels = [r.get("label", f"Point {i}") for i, r in enumerate(results)]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, len(results)))
    for i, (rev, viol, label) in enumerate(zip(revenues, violations, labels)):
        ax.scatter(viol, rev, color=colors[i], s=100, zorder=5)
        ax.annotate(label, (viol, rev), textcoords="offset points", xytext=(10, 5), fontsize=9)

    points = sorted(zip(violations, revenues), key=lambda p: p[0])
    pareto_v, pareto_r = [points[0][0]], [points[0][1]]
    best_rev = points[0][1]
    for v, r in points[1:]:
        if r >= best_rev:
            pareto_v.append(v)
            pareto_r.append(r)
            best_rev = r
    ax.plot(pareto_v, pareto_r, "--", color="#F44336", alpha=0.5, label="Pareto Frontier")

    ax.set_title("Revenue vs Fairness Violation Rate (Pareto Frontier)")
    ax.set_xlabel("Fairness Violation Rate")
    ax.set_ylabel("Mean Revenue")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "pareto_frontier.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_demand_surge_response(
    eval_results: dict[str, Any],
    num_essential: int = 15,
    output_dir: str | Path = "plots",
) -> None:
    """Plot how the agent responds to demand spikes."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    trajectories = eval_results.get("price_trajectories", [])
    if not trajectories or not trajectories[0]:
        return

    prices_over_time = trajectories[0]
    steps = list(range(len(prices_over_time)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for i in range(min(5, num_essential)):
        prices = [p[i] for p in prices_over_time]
        axes[0].plot(steps, prices, alpha=0.6, linewidth=1)
    axes[0].set_title("Essential Products (sample)")
    axes[0].set_xlabel("Timestep")
    axes[0].set_ylabel("Price")
    axes[0].grid(True, alpha=0.3)

    total = len(prices_over_time[0])
    for i in range(num_essential, min(num_essential + 5, total)):
        prices = [p[i] for p in prices_over_time]
        axes[1].plot(steps, prices, alpha=0.6, linewidth=1)
    axes[1].set_title("Non-Essential Products (sample)")
    axes[1].set_xlabel("Timestep")
    axes[1].set_ylabel("Price")
    axes[1].grid(True, alpha=0.3)

    scenario = eval_results.get("scenario", "unknown")
    fig.suptitle(f"Demand Surge Response - {scenario}", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"surge_response_{scenario}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_revenue_decomposition(
    eval_results: dict[str, dict[str, Any]],
    output_dir: str | Path = "plots",
) -> None:
    """Plot revenue breakdown from essential vs non-essential across scenarios."""
    output_dir = Path(output_dir)
    _ensure_dir(output_dir)

    scenarios = list(eval_results.keys())
    if not scenarios:
        return

    essential_markups = [eval_results[s].get("mean_essential_markup", 0) for s in scenarios]
    non_essential_markups = [eval_results[s].get("mean_non_essential_markup", 0) for s in scenarios]
    revenues = [eval_results[s].get("mean_revenue", 0) for s in scenarios]

    x = np.arange(len(scenarios))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.bar(x - width / 2, essential_markups, width, label="Essential", color="#F44336")
    ax1.bar(x + width / 2, non_essential_markups, width, label="Non-Essential", color="#2196F3")
    ax1.set_title("Average Markup by Category")
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, rotation=15)
    ax1.set_ylabel("Mean Markup")
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    ax2.bar(x, revenues, color="#4CAF50")
    ax2.set_title("Total Revenue by Scenario")
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenarios, rotation=15)
    ax2.set_ylabel("Mean Revenue")
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "revenue_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()
