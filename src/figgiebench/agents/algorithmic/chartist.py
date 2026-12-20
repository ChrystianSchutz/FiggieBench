"""Chartist: the control baseline that is supposed to fail.

DiSilvio et al. (2021) found that chartist strategies blow up in Figgie's tiny market.
With four traders and four assets, the "current price" is often the chartist's own last
order, so an overestimate feeds directly into the next estimate and the price series
diverges -- in their implementation, past the range of a double.

The strategy is included for three reasons: it reproduces a published qualitative
finding, it demonstrates that the benchmark is sensitive to endogenous price feedback
rather than smoothing it away, and it gives the market-quality metrics a known-positive
control for detecting runaway loops. The divergence is *not* patched out. It is clamped
at :attr:`~figgiebench.engine.state.GameRules.max_quote_price` and counted, so
``feedback_clamps`` appears in the results as a measurement.
"""

from __future__ import annotations

from collections import defaultdict
from math import exp, log
from typing import ClassVar, Literal

from figgiebench.agents.algorithmic.ev_trader import ExpectedValues, ExpectedValueTrader
from figgiebench.agents.algorithmic.reference import DEFAULT_FALLBACK_PRICE
from figgiebench.agents.registry import register_agent
from figgiebench.engine.cards import Suit
from figgiebench.engine.config import GameContext
from figgiebench.engine.events import PublicEvent, Trade
from figgiebench.engine.state import Observation

__all__ = ["ChartistTrader"]

_MIN_SERIES = 2


@register_agent("chartist")
class ChartistTrader(ExpectedValueTrader):
    """Extrapolate the recent trend of printed prices.

    Two estimators from the literature are available. ``telescoping`` is the closed
    form of the Chiarella average spot return, which reduces to the log ratio of the
    endpoints of the horizon::

        r_bar = (1 / tau) * log(p_{t-1} / p_{t-tau-1})
        p_hat = p_t * exp(r_bar * tau)

    ``regression`` fits ``log p_t = b0 + b1 * t`` over the horizon, which is more robust
    to a single outlier but still feeds its own orders back into the series.

    Attributes:
        horizon: Number of past prints used, the ``tau`` of the estimator.
        estimator: Which of the two forms to use.
        exclude_own_trades: Drop prints the agent was party to. The paper suggests this
            as a possible remedy and notes it is unlikely to be sufficient; leaving it
            configurable lets the benchmark show whether that is so.
    """

    kind: ClassVar[str] = "chartist"

    def __init__(
        self,
        agent_id: str,
        *,
        horizon: int = 5,
        estimator: Literal["telescoping", "regression"] = "telescoping",
        exclude_own_trades: bool = False,
        fallback_price: float = DEFAULT_FALLBACK_PRICE,
        aggression: float = 1.0,
    ) -> None:
        super().__init__(agent_id, aggression=aggression)
        if horizon < _MIN_SERIES:
            msg = f"horizon must be at least {_MIN_SERIES}, got {horizon}"
            raise ValueError(msg)
        self.horizon = horizon
        self.estimator = estimator
        self.exclude_own_trades = exclude_own_trades
        self.fallback_price = fallback_price
        self._series: dict[Suit, list[float]] = defaultdict(list)
        self._clamps = 0

    async def reset(self, context: GameContext) -> None:
        """Clear the price series."""
        await super().reset(context)
        self._series = defaultdict(list)
        self._clamps = 0

    async def observe(self, event: PublicEvent) -> None:
        """Append prints to the per-suit price series."""
        if not isinstance(event, Trade):
            return
        if self.exclude_own_trades and self.agent_id in (event.buyer, event.seller):
            return
        self._series[event.suit].append(float(max(1, event.price)))

    @property
    def feedback_clamps(self) -> int:
        """How often the estimate had to be clamped to the price ceiling."""
        return self._clamps

    def _forecast(self, suit: Suit) -> float:
        series = self._series[suit][-(self.horizon + 1) :]
        if len(series) < _MIN_SERIES:
            return self.fallback_price
        span = len(series) - 1
        if self.estimator == "telescoping":
            mean_return = log(series[-1] / series[0]) / span
        else:
            times = range(len(series))
            mean_t = sum(times) / len(series)
            mean_y = sum(log(p) for p in series) / len(series)
            covariance = sum(
                (t - mean_t) * (log(p) - mean_y) for t, p in zip(times, series, strict=True)
            )
            variance = sum((t - mean_t) ** 2 for t in times)
            mean_return = covariance / variance if variance else 0.0
        try:
            return series[-1] * exp(mean_return * span)
        except OverflowError:
            return float("inf")

    def expected_values(self, observation: Observation, suit: Suit) -> ExpectedValues:
        """Project the trend forward, clamping divergence at the rules ceiling."""
        forecast = self._forecast(suit)
        ceiling = float(observation.rules.max_quote_price)
        if forecast > ceiling or forecast != forecast:  # noqa: PLR0124 - NaN check
            self._clamps += 1
            forecast = ceiling
        return ExpectedValues.symmetric(max(0.0, forecast))

    def params(self) -> dict[str, object]:
        """Configuration recorded in the run manifest."""
        return {
            "horizon": self.horizon,
            "estimator": self.estimator,
            "exclude_own_trades": self.exclude_own_trades,
            "fallback_price": self.fallback_price,
            "aggression": self.aggression,
        }
