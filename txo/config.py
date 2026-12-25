from dataclasses import dataclass

MULT = 50.0        # NT$ per index point
TAX = 0.001        # of premium, each side
SETTLE_TAX = 0.00002

SEGMENTS = {
    "monthly": {"dev": ("2009-01-01", "2018-12-31"), "val": ("2019-01-01", "2022-12-31"),
                "test": ("2023-01-01", "2026-11-30")},
    "weekly": {"dev": ("2013-01-01", "2018-12-31"), "val": ("2019-01-01", "2022-12-31"),
               "test": ("2023-01-01", "2026-11-30")},
}
LOCK_DATE = "2022-12-31"   # nothing after this is loaded unless the final test is unlocked


@dataclass(frozen=True)
class Params:
    kind: str = "monthly"
    iv_pct: float = 0.20       # >= 1 disables the filter (benchmark)
    stop: float = 0.50         # exit when value <= (1-stop) * premium
    take: float = 1.00         # exit when value >= (1+take) * premium
    fee: float = 25.0          # NT$ per contract per side
    slip_ticks: float = 2.0
    slip_pct: float = 0.01
    fill: str = "open"         # "open" or "close" of T+1
    window: int = 252

    @property
    def dte(self):
        return (20, 45) if self.kind == "monthly" else (4, 8)
