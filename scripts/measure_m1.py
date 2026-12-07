"""M1 report: measured ASR error rates and confidence AUROC per type/profile.

    python scripts/measure_m1.py --config configs/default.yaml --n 10000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from entitygym.asr import SimulatedASR, _auroc  # noqa: E402
from entitygym.caller import CallerFactory  # noqa: E402
from entitygym.config import load_config, make_rng  # noqa: E402
from entitygym.entities import ENTITY_TYPES, generate_entity  # noqa: E402


def measure(cfg: dict, n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = make_rng(seed)
    asr = SimulatedASR(cfg["asr"])
    factory = CallerFactory(cfg["callers"], cfg["noise"])

    # 1. Error rate per entity type x caller profile (medium noise, initial pass).
    rows = []
    for etype in ENTITY_TYPES:
        for profile in cfg["callers"]["profiles"]:
            caller = factory.sample(rng, profile=profile, noise="medium")
            errors = 0
            for _ in range(n):
                entity = generate_entity(etype, rng, cfg["entities"])
                result = asr.transcribe(entity, "initial", caller.error_multiplier, rng)
                errors += not result.correct
            rows.append({"entity_type": etype, "caller_profile": profile,
                         "error_rate": errors / n})
    per_profile = pd.DataFrame(rows).pivot(
        index="entity_type", columns="caller_profile", values="error_rate"
    ).reindex(ENTITY_TYPES)

    # 2. Error rate per entity type x mode (average caller, medium noise).
    rows = []
    caller = factory.sample(rng, profile="average", noise="medium")
    for etype in ENTITY_TYPES:
        row = {"entity_type": etype,
               "target_initial": cfg["asr"]["targets_average_medium_initial"][etype]}
        lengths = []
        for mode in ("initial", "repeat", "spell"):
            errors = 0
            for _ in range(n):
                entity = generate_entity(etype, rng, cfg["entities"])
                lengths.append(entity.length)
                result = asr.transcribe(entity, mode, caller.error_multiplier, rng)
                errors += not result.correct
            row[mode] = errors / n
        row["mean_length"] = float(np.mean(lengths))
        rows.append(row)
    per_mode = pd.DataFrame(rows).set_index("entity_type").reindex(ENTITY_TYPES)

    # 3. Confidence AUROC, overall and per entity type.
    rows = []
    for etype in list(ENTITY_TYPES) + ["ALL"]:
        confs, correctness = [], []
        for _ in range(n * 2):
            if etype == "ALL":
                from entitygym.entities import sample_entity_type
                et = sample_entity_type(rng, cfg["entities"])
            else:
                et = etype
            caller = factory.sample(rng)
            entity = generate_entity(et, rng, cfg["entities"])
            mode = str(rng.choice(["initial", "repeat", "spell"]))
            result = asr.transcribe(entity, mode, caller.error_multiplier, rng)
            confs.append(result.confidence)
            correctness.append(result.correct)
        confs = np.asarray(confs)
        correctness = np.asarray(correctness)
        if correctness.all() or not correctness.any():
            auroc = float("nan")
        else:
            auroc = _auroc(confs[correctness], confs[~correctness])
        rows.append({"entity_type": etype, "auroc": auroc,
                     "n_wrong": int((~correctness).sum())})
    auroc_df = pd.DataFrame(rows).set_index("entity_type")

    return per_profile, per_mode, auroc_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    cfg = load_config(args.config)
    per_profile, per_mode, auroc_df = measure(cfg, args.n, args.seed)

    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nWhole-entity error rate, medium noise, initial pass (n={args.n} each)")
    print(per_profile.to_string())
    print("\nError rate by speaking mode (average caller, medium noise)")
    print(per_mode.to_string())
    print("\nConfidence AUROC (correct vs incorrect passes, mixed callers/modes)")
    print(auroc_df.to_string())
    print(f"\nconfigured AUROC target range: {cfg['asr']['confidence']['target_auroc']}")


if __name__ == "__main__":
    main()

