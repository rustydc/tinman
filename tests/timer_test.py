"""Tests for the timer module."""

import asyncio
from time import time_ns

import pytest

from tinman import timer as timer_module
from tinman.timer import (
    FastForwardTimer,
    ScaledTimer,
    Timer,
    _timer_context,
    create_timer,
    get_timer,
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
        """time_ns returns initial time from start_time (approximately)."""
        timer = FastForwardTimer(start_time=12345)
        # Time advances at wall-clock rate, so allow small delta
        assert abs(timer.time_ns() - 12345) < 10_000_000  # Within 10ms

    @pytest.mark.asyncio
    async def test_sleep_schedules_and_completes(self) -> None:
        """sleep schedules an event and completes when driver advances time."""
        timer = FastForwardTimer(start_time=0)
        driver_spec = timer.driver_node()
        driver_task = asyncio.create_task(driver_spec.node_fn())

        try:
            # In the event-driven model, sleep() schedules and waits
            await timer.sleep(1.0)  # 1 second = 1_000_000_000 ns

            # After sleep completes, clock should have advanced to at least the target
            # (and possibly a bit more due to wall-clock advancement)
            time_after = timer.time_ns()
            assert time_after >= 1_000_000_000
            assert time_after < 1_010_000_000  # Within 10ms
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
            time_after = timer.time_ns()
            assert time_after >= 500
            assert time_after < 500 + 10_000_000  # Within 10ms tolerance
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
            # Check that timestamps are approximately correct (allow for wall-clock advancement)
            assert all(abs(timestamps[i] - (i + 1) * 1_000_000_000) < 10_000_000 for i in range(3))
            assert timer.time_ns() >= 3_000_000_000
            assert timer.time_ns() < 3_010_000_000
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
        # Time advances at wall-clock rate
        assert abs(timer.time_ns() - 12345) < 10_000_000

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
            events: list[int] = []

            async def periodic_task() -> None:
                count = 0
                async for t in timer.periodic(0.1):
                    events.append(t)
                    count += 1
                    if count >= 5:
                        break

            await periodic_task()
            # Check that timestamps are in order and approximately correct
            assert len(events) == 5
            for i, timestamp in enumerate(events):
                expected_ns = (i + 1) * 100_000_000  # 100ms
                assert abs(timestamp - expected_ns) < 10_000_000  # Within 10ms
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
            events: list[tuple[str, int]] = []

            async def fast_ticker() -> None:
                count = 0
                async for _t in timer.periodic(0.1):
                    events.append(("fast", timer.time_ns()))
                    count += 1
                    if count >= 4:
                        break

            async def slow_ticker() -> None:
                count = 0
                async for _t in timer.periodic(0.25):
                    events.append(("slow", timer.time_ns()))
                    count += 1
                    if count >= 2:
                        break

            await asyncio.gather(fast_ticker(), slow_ticker())
            assert len(events) == 6
            # Check final time is approximately 500ms
            assert abs(timer.time_ns() - 500_000_000) < 10_000_000
            # Check that events are ordered by type
            fast_events = [t for label, t in events if label == "fast"]
            slow_events = [t for label, t in events if label == "slow"]
            assert len(fast_events) == 4
            assert len(slow_events) == 2
            # Check approximate timestamps for fast events (100ms intervals)
            for i, timestamp in enumerate(fast_events):
                expected_ns = (i + 1) * 100_000_000
                assert abs(timestamp - expected_ns) < 10_000_000
            # Check approximate timestamps for slow events (250ms intervals)
            for i, timestamp in enumerate(slow_events):
                expected_ns = (i + 1) * 250_000_000
                assert abs(timestamp - expected_ns) < 10_000_000
        finally:
            driver_task.cancel()
            try:
                await driver_task
            except asyncio.CancelledError:
                pass


# =============================================================================
# Module-level timer functions (contextvar-based)
# =============================================================================


class TestModuleLevelTimerFunctions:
    """Tests for the module-level timer functions using contextvar."""

    def test_default_timer_is_wall_clock(self) -> None:
        """Default timer returns wall clock time."""
        now = timer_module.time_ns()
        wall = time_ns()
        assert abs(now - wall) < 100_000_000  # Within 100ms

    def test_context_overrides_timer(self) -> None:
        """Timer context overrides the default timer."""
        t = ScaledTimer(start_time=1_000_000_000)
        with _timer_context(t):
            assert get_timer() is t
            # Should use the custom start time
            result = timer_module.time_ns()
            assert abs(result - 1_000_000_000) < 10_000_000

    def test_context_restores_default(self) -> None:
        """Timer context restores default after exit."""
        default = get_timer()
        t = ScaledTimer(start_time=5_000_000_000)

        with _timer_context(t):
            assert get_timer() is t

        assert get_timer() is default

    def test_nested_contexts(self) -> None:
        """Nested timer contexts work correctly."""
        t1 = ScaledTimer(start_time=1_000_000_000)
        t2 = ScaledTimer(start_time=2_000_000_000)

        with _timer_context(t1):
            assert get_timer() is t1
            with _timer_context(t2):
                assert get_timer() is t2
            assert get_timer() is t1
