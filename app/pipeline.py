"""End-to-end pipeline: data -> models -> SQL database.

Run:  python -m app.pipeline
"""
import time

from . import db
from .data import FEATURES, load_engine_data, make_maintenance_logs


def run(path=None):
    from .ml import run_models  # imported here so the API starts fast when the DB exists

    t0 = time.time()
    train, fleet, true_rul, source = load_engine_data()
    engines, readings, metrics = run_models(train, fleet, true_rul)

    life_used = {r.unit: 1 - r.predicted_rul / (r.predicted_rul + r.last_cycle)
                 for r in engines.itertuples()}
    # Scale so the most worn engine is near end of life, the freshest near new
    lo, hi = min(life_used.values()), max(life_used.values())
    life_used = {u: (v - lo) / (hi - lo + 1e-9) for u, v in life_used.items()}
    logs = make_maintenance_logs(fleet, life_used)

    meta = {"data_source": source, "model_metrics": metrics,
            "built_in_seconds": round(time.time() - t0, 1)}
    db.build(engines, readings, logs, meta, FEATURES, path)
    print(f"Built database from {source}: {len(engines)} engines, "
          f"{len(readings)} readings, {len(logs)} logs. Metrics: {metrics}")
    return meta


if __name__ == "__main__":
    run()
