"""Keep failed attempts separate from successful measurement records."""

from contextlib import contextmanager
from datetime import datetime, timezone
from uuid import uuid4


@contextmanager
def track_attempt(experiment, job):
    from optimizer.experiments import save_json

    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:
        save_json(experiment.output / "failures" / f"{uuid4().hex}.json", {
            **job, "fingerprint": experiment.identity, "run_id": experiment.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error_type": type(exc).__name__, "error": str(exc),
        })
        raise
