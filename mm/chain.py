"""
The option chain quoted in a session: a small, fixed grid of strikes,
calls and puts, one common expiry that decays tick by tick.

Same strike -> same fair vol for the call and the put (put-call parity
makes that a no-arbitrage fact under Black-Scholes, not a design choice),
but the two legs have different deltas/gammas, so mixing them is what
makes the hedging side of the game non-trivial.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    strike: float
    cp: int          # +1 call, -1 put

    @property
    def label(self) -> str:
        return f"{self.strike:.0f}{'C' if self.cp == 1 else 'P'}"


def build_chain(spot: float, moneyness_pcts=(-0.10, -0.05, 0.0, 0.05, 0.10),
                strike_round: float = 5.0) -> list:
    """5 strikes x {call, put} = 10 quotable instruments, centred on spot."""
    strikes = sorted({round(spot * (1 + m) / strike_round) * strike_round
                      for m in moneyness_pcts})
    return [Instrument(K, cp) for K in strikes for cp in (1, -1)]
