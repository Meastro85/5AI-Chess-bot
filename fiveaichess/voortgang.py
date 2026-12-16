"""Voortgang van de datapipeline: een balk met tijd, tempo en resterende tijd, en elke minuut een regel in een logbestand."""
import csv
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

LOG_KOLOMMEN = ("tijd", "stap", "gelezen", "over", "per_seconde", "redenen")


class Voortgang:
    """`tel(n, over, redenen)` na elk afgewerkt stuk. `n` is de stap van de balk; `gelezen` (standaard n) het aantal
    gelezen rijen, voor het percentage dat overblijft en het tempo in het logbestand."""

    def __init__(self, stap: str, totaal: int | None = None, log_pad=None, interval: float = 60, eenheid: str = " rijen"):
        self.stap, self.log_pad, self.interval = stap, Path(log_pad) if log_pad else None, interval
        self.gelezen = self.over = 0
        self.redenen: Counter = Counter()
        self.t0 = self.laatste = time.time()
        self.balk = tqdm(total=totaal, desc=stap, unit=eenheid, unit_scale=True, smoothing=0.05,
                         bar_format="{desc} | {n_fmt}/{total_fmt} | {postfix} | {elapsed} | {rate_fmt} | nog {remaining}")

    def tel(self, n: int, over: int | None = None, redenen: dict | None = None, gelezen: int | None = None) -> None:
        self.gelezen += n if gelezen is None else gelezen
        self.over += n if over is None else over
        self.redenen.update(redenen or {})
        self.balk.update(n)
        self.balk.set_postfix_str(f"over {self.over:,} ({self.over / max(1, self.gelezen):.0%})")
        if time.time() - self.laatste >= self.interval:
            self._log()

    def _log(self) -> None:
        self.laatste = time.time()
        if not self.log_pad:
            return
        try:  # een vergrendeld logbestand (Excel, virusscanner) mag de run niet laten mislukken: volgende keer opnieuw
            self.log_pad.parent.mkdir(parents=True, exist_ok=True)
            new = not self.log_pad.exists()
            with open(self.log_pad, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(LOG_KOLOMMEN)
                writer.writerow([datetime.now().isoformat(timespec="seconds"), self.stap, self.gelezen, self.over,
                                 round(self.gelezen / max(1e-9, time.time() - self.t0), 1), json.dumps(dict(self.redenen))])
        except OSError as e:
            self.balk.write(f"waarschuwing: logbestand {self.log_pad} niet beschreven ({e}); de run gaat door")

    def sluit(self) -> dict:
        self._log()
        self.balk.close()
        summary = {"gelezen": self.gelezen, "over": self.over, "redenen": dict(self.redenen),
                   "seconden": round(time.time() - self.t0)}
        print(f"{self.stap}: {self.gelezen:,} gelezen, {self.over:,} over, weg: "
              + (", ".join(f"{k} {v:,}" for k, v in sorted(self.redenen.items())) or "niets")
              + f", {summary['seconden']} s")
        return summary
