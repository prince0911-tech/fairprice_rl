"""Tests for fairness constraints."""

import numpy as np
import pytest

from fairprice_rl.constraint import (
    HardClipConstraint,
    LagrangianConstraint,
    create_constraint,
)


@pytest.fixture
def lagrangian_constraint():
    return LagrangianConstraint(
        max_essential_markup=0.15,
        fairness_budget=0.05,
        surge_threshold=1.5,
    )


@pytest.fixture
def hard_clip_constraint():
    return HardClipConstraint(
        max_essential_markup=0.15,
        fairness_budget=0.05,
        surge_threshold=1.5,
    )


class TestLagrangianConstraint:
    """Test Lagrangian (soft) constraint."""

    def test_no_violation_when_prices_at_base(self, lagrangian_constraint):
        base_prices = np.array([10.0, 20.0, 30.0, 40.0])
        prices = base_prices.copy()  # No markup
        is_essential = np.array([True, True, False, False])
        surge_active = np.array([True, True, True, True])

        result = lagrangian_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.constraint_cost == pytest.approx(0.0)
        assert not np.any(result.violations)

    def test_violation_when_essential_exceeds_cap_during_surge(self, lagrangian_constraint):
        base_prices = np.array([10.0, 20.0, 30.0, 40.0])
        prices = np.array([15.0, 20.0, 60.0, 40.0])  # 50% markup on essential
        is_essential = np.array([True, True, False, False])
        surge_active = np.array([True, True, True, True])

        result = lagrangian_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.constraint_cost > 0
        assert result.violations[0]  # First essential product violated
        assert not result.violations[1]  # Second essential is at base

    def test_no_violation_for_non_essential_during_surge(self, lagrangian_constraint):
        base_prices = np.array([10.0, 20.0, 30.0, 40.0])
        prices = np.array([10.0, 20.0, 90.0, 120.0])  # 3x markup on non-essential
        is_essential = np.array([True, True, False, False])
        surge_active = np.array([True, True, True, True])

        result = lagrangian_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        # Non-essential products should not be flagged
        assert not result.violations[2]
        assert not result.violations[3]

    def test_no_violation_when_no_surge(self, lagrangian_constraint):
        base_prices = np.array([10.0, 20.0, 30.0, 40.0])
        prices = np.array([15.0, 30.0, 60.0, 80.0])  # High markups everywhere
        is_essential = np.array([True, True, False, False])
        surge_active = np.array([False, False, False, False])  # No surge

        result = lagrangian_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.constraint_cost == pytest.approx(0.0)
        assert not np.any(result.violations)

    def test_does_not_clip_prices(self, lagrangian_constraint):
        base_prices = np.array([10.0, 20.0])
        prices = np.array([20.0, 40.0])
        is_essential = np.array([True, False])
        surge_active = np.array([True, True])

        result = lagrangian_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.clipped_prices is None


class TestHardClipConstraint:
    """Test hard clip constraint."""

    def test_clips_essential_prices_during_surge(self, hard_clip_constraint):
        base_prices = np.array([10.0, 20.0, 30.0, 40.0])
        prices = np.array([15.0, 30.0, 90.0, 120.0])  # 50% markup on essentials
        is_essential = np.array([True, True, False, False])
        surge_active = np.array([True, True, True, True])

        result = hard_clip_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.clipped_prices is not None
        # Essential prices should be clipped to base * 1.15
        assert result.clipped_prices[0] == pytest.approx(11.5)  # 10 * 1.15
        assert result.clipped_prices[1] == pytest.approx(23.0)  # 20 * 1.15
        # Non-essential should not be clipped
        assert result.clipped_prices[2] == pytest.approx(90.0)
        assert result.clipped_prices[3] == pytest.approx(120.0)

    def test_no_clip_when_under_cap(self, hard_clip_constraint):
        base_prices = np.array([10.0, 20.0])
        prices = np.array([11.0, 22.0])  # 10% markup, under 15% cap
        is_essential = np.array([True, True])
        surge_active = np.array([True, True])

        result = hard_clip_constraint.evaluate(prices, base_prices, is_essential, surge_active)
        assert result.clipped_prices is not None
        assert np.allclose(result.clipped_prices, prices)


class TestViolationTracking:
    """Test cumulative violation tracking."""

    def test_violation_rate_tracking(self, lagrangian_constraint):
        lagrangian_constraint.reset()
        base = np.array([10.0, 20.0])
        is_ess = np.array([True, False])
        surge = np.array([True, True])

        # Step with no violation
        lagrangian_constraint.evaluate(base, base, is_ess, surge)
        assert lagrangian_constraint.cumulative_violation_rate == pytest.approx(0.0)

        # Step with violation
        high_prices = np.array([20.0, 20.0])  # 100% markup on essential
        lagrangian_constraint.evaluate(high_prices, base, is_ess, surge)
        assert lagrangian_constraint.cumulative_violation_rate == pytest.approx(0.5)

    def test_violation_rate_tracks_fraction_of_constrained_products(self, lagrangian_constraint):
        lagrangian_constraint.reset()
        base = np.array([10.0, 20.0, 30.0])
        is_ess = np.array([True, True, False])
        surge = np.array([True, True, True])
        prices = np.array([20.0, 20.0, 30.0])  # Only first essential violates

        result = lagrangian_constraint.evaluate(prices, base, is_ess, surge)

        assert result.details["violation_fraction"] == pytest.approx(0.5)
        assert lagrangian_constraint.cumulative_violation_rate == pytest.approx(0.5)

    def test_reset_clears_history(self, lagrangian_constraint):
        base = np.array([10.0])
        lagrangian_constraint.evaluate(
            np.array([20.0]), base, np.array([True]), np.array([True])
        )
        assert lagrangian_constraint.cumulative_violation_rate > 0
        lagrangian_constraint.reset()
        assert lagrangian_constraint.cumulative_violation_rate == pytest.approx(0.0)


class TestConstraintFactory:
    """Test constraint creation from config."""

    def test_create_lagrangian(self):
        config = {
            "constraint_type": "lagrangian",
            "max_essential_markup": 0.15,
            "fairness_budget": 0.05,
            "surge_detection_threshold": 1.5,
        }
        constraint = create_constraint(config)
        assert isinstance(constraint, LagrangianConstraint)

    def test_create_hard_clip(self):
        config = {
            "constraint_type": "hard_clip",
            "max_essential_markup": 0.15,
            "fairness_budget": 0.05,
            "surge_detection_threshold": 1.5,
        }
        constraint = create_constraint(config)
        assert isinstance(constraint, HardClipConstraint)

    def test_unknown_type_raises(self):
        config = {
            "constraint_type": "unknown",
            "max_essential_markup": 0.15,
            "fairness_budget": 0.05,
            "surge_detection_threshold": 1.5,
        }
        with pytest.raises(ValueError, match="Unknown constraint type"):
            create_constraint(config)
