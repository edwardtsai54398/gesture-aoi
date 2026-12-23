import time
import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class StatsResult:
    median_ms: float
    count: int       # 這段時間的樣本數
    elapsed_ms: int  # 這段時間的實際長度

    @property
    def fps(self) -> float:
        """這段時間呼叫 add() 的頻率（次/秒）"""
        return self.count * 1_000 / self.elapsed_ms


class IntervalStats:
    """累積耗時樣本，每隔 interval_ms 結算一次中位數。

    add() 平常回傳 None，滿一個區間時回傳 StatsResult 並開始收集下一段。
    沒有加鎖：每個實例只能給單一執行緒使用。
    """

    def __init__(self, interval_ms: int = 500):
        self.interval_ms = interval_ms
        self._samples: list[float] = []
        self._last_ms: int | None = None

    def add(self, value_ms: float) -> StatsResult | None:
        now = time.monotonic_ns() // 1_000_000

        if self._last_ms is None:
            # 第一次呼叫只當計時起點，避免從 0 起算讓第一次 FPS 失真
            self._last_ms = now
            return None

        self._samples.append(value_ms)
        elapsed = now - self._last_ms
        if elapsed < self.interval_ms:
            return None

        samples, self._samples = self._samples, []
        self._last_ms = now
        return StatsResult(statistics.median(samples), len(samples), elapsed)
