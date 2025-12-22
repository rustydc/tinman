"""Tests for the timer module."""

import asyncio
from time import time_ns

import pytest

from tinman.timer import (
    FastForwardTimer,
    ScaledTimer,
    Timer,
    create_timer,
)


# =============================================================================
# ScaledTimer Tests
# =============================================================================


class TestScaledTimer:
    """Tests for ScaledTimer."""

    def test_time_ns_realtime(self) -> None:
        """With speed=1.0, time_ns tracks wall clock."""
        timer = ScaledTimer(speed=1.0)
        before = time_ns()
        t = timer.time_ns()
        after = time_ns()
        assert before <= t <= after

    def test_time_ns_with_start_time(self) -> None:
        """start_time offsets the virtual time."""
        start = 1_000_000_000_000  # 1000 seconds in the future
        timer = ScaledTimer(speed=1.0, start_time=start)
        t = timer.time_ns()
        # Should be close to start_time (within a few ms)
        assert abs(t - start) < 10_000_000  # 10ms tolerance

    def test_invalid_speed_raises(self) -> None:
        """Speed <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="positive"):
            ScaledTimer(speed=0)
        with pytest.raises(ValueError, match="positive"):
            ScaledTimer(speed=-1.0)

    @pytest.mark.asyncio
    async def test_sleep_zero_returns_immediately(self) -> None:
        """sleep(0) returns immediately."""
        timer = ScaledTimer()
        await asyncio.wait_for(timer.sleep(0), timeout=0.1)

    @pytest.mark.asyncio
    async def test_sleep_negative_returns_immediately(self) -> None:
        """sleep with negative value returns immediately."""
        timer = ScaledTimer()
        await asyncio.wait_for(timer.sleep(-1.0), timeout=0.1)

    @pytest.mark.asyncio
    async def test_sleep_scaled(self) -> None:
        """sleep duration is scaled by speed."""
        timer = ScaledTimer(speed=10.0)  # 10x speed
        start = time_ns()
        await timer.sleep(0.1)  # Should sleep ~10ms real time
        elapsed = time_ns() - start
        # Allow generous tolerance for CI variability
        assert elapsed < 50_000_000  # Less than 50ms

    @pytest.mark.asyncio
    async def test_sleep_until_past(self) -> None:
        """sleep_until with past time returns immediately."""
        timer = ScaledTimer(speed=1.0, start_time=1000)
        await asyncio.wait_for(timer.sleep_until(500), timeout=0.1)

    def test_conforms_to_protocol(self) -> None:
        """ScaledTimer conforms to Timer protocol."""
        timer = ScaledTimer()
        assert isinstance(timer, Timer)


# =============================================================================
# FastForwardTimer Tests
# =============================================================================


class TestFastForwardTimer:
    """Tests for FastForwardTimer."""

    def test_time_ns_from_start_time(self) -> None:
        """time_ns returns initial time from start_time."""
        timer = FastForwardTimer(start_time=12345)
        assert timer.time_ns() == 12345

    @pytest.mark.asyncio
    async def test_sleep_schedules_and_completes(self) -> None:
        """sleep schedules an event and completes when driver advances time."""
        timer = FastForwardTimer(start_time=0)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())
        
        try:
            # In the event-driven model, sleep() schedules and waits
            await timer.sleep(1.0)  # 1 second = 1_000_000_000 ns
            
            # After sleep completes, clock should have advanced
            assert timer.time_ns() == 1_000_000_000
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass

    @pytest.mark.asyncio
    async def test_sleep_zero_returns_immediately(self) -> None:
        """sleep(0) returns immediately without scheduling."""
        timer = FastForwardTimer(start_time=0)
        await timer.sleep(0)
        assert timer.pending_count() == 0

    @pytest.mark.asyncio
    async def test_sleep_until_past_returns_immediately(self) -> None:
        """sleep_until with past time returns immediately."""
        timer = FastForwardTimer(start_time=100)
        await asyncio.wait_for(timer.sleep_until(50), timeout=0.1)

    @pytest.mark.asyncio
    async def test_sleep_until_future_schedules(self) -> None:
        """sleep_until with future time schedules event."""
        timer = FastForwardTimer(start_time=100)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())
        
        try:
            await timer.sleep_until(500)
            assert timer.time_ns() == 500
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass

    def test_conforms_to_protocol(self) -> None:
        """FastForwardTimer conforms to Timer protocol."""
        timer = FastForwardTimer()
        assert isinstance(timer, Timer)


# =============================================================================
# Periodic Tests
# =============================================================================


class TestPeriodic:
    """Tests for the periodic async iterator."""

    @pytest.mark.asyncio
    async def test_periodic_yields_timestamps(self) -> None:
        """periodic yields timestamps at intervals (event-driven)."""
        timer = FastForwardTimer(start_time=0)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())
        try:
            timestamps: list[int] = []
            async def collector() -> None:
                async for t in timer.periodic(1.0):
                    timestamps.append(t)
                    if len(timestamps) >= 3:
                        break
            await collector()
            assert timestamps == [1_000_000_000, 2_000_000_000, 3_000_000_000]
            assert timer.time_ns() == 3_000_000_000
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass


# =============================================================================
# Factory Tests
# =============================================================================


class TestCreateTimer:
    """Tests for create_timer factory."""

    def test_default_is_scaled_timer(self) -> None:
        """Default creates ScaledTimer with speed=1.0."""
        timer = create_timer()
        assert isinstance(timer, ScaledTimer)

    def test_speed_creates_scaled_timer(self) -> None:
        """Non-inf speed creates ScaledTimer."""
        timer = create_timer(speed=2.0)
        assert isinstance(timer, ScaledTimer)

    def test_inf_speed_creates_fast_forward_timer(self) -> None:
        """speed=inf creates FastForwardTimer."""
        timer = create_timer(speed=float("inf"))
        assert isinstance(timer, FastForwardTimer)

    def test_inf_speed_with_start_time(self) -> None:
        """speed=inf with start_time creates FastForwardTimer with that time."""
        timer = create_timer(speed=float("inf"), start_time=12345)
        assert isinstance(timer, FastForwardTimer)
        assert timer.time_ns() == 12345

    def test_start_time_passed_to_scaled_timer(self) -> None:
        """start_time is passed to ScaledTimer."""
        timer = create_timer(speed=1.0, start_time=1000)
        assert isinstance(timer, ScaledTimer)
        # Time should be close to start_time
        assert abs(timer.time_ns() - 1000) < 10_000_000


# =============================================================================
# Integration Tests
# =============================================================================


class TestTimerIntegration:
    """Integration tests for timer system."""

    @pytest.mark.asyncio
    async def test_deterministic_ordering(self) -> None:
        """Fast-forward mode ensures deterministic timer/message ordering."""
        timer = FastForwardTimer(start_time=0)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())
        try:
            events: list[str] = []
            async def periodic_task() -> None:
                count = 0
                async for t in timer.periodic(0.1):
                    events.append(f"tick@{t // 1_000_000}")
                    count += 1
                    if count >= 5:
                        break
            await periodic_task()
            expected = [
                "tick@100",
                "tick@200",
                "tick@300",
                "tick@400",
                "tick@500",
            ]
            assert events == expected
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass

    @pytest.mark.asyncio
    async def test_multiple_periodic_timers(self) -> None:
        """Multiple periodic timers interleave correctly."""
        timer = FastForwardTimer(start_time=0)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())
        try:
            events: list[str] = []
            async def fast_ticker() -> None:
                count = 0
                async for _t in timer.periodic(0.1):
                    events.append(f"fast@{timer.time_ns() // 1_000_000}")
                    count += 1
                    if count >= 4:
                        break
            async def slow_ticker() -> None:
                count = 0
                async for _t in timer.periodic(0.25):
                    events.append(f"slow@{timer.time_ns() // 1_000_000}")
                    count += 1
                    if count >= 2:
                        break
            await asyncio.gather(fast_ticker(), slow_ticker())
            assert len(events) == 6
            assert timer.time_ns() == 500_000_000
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass
