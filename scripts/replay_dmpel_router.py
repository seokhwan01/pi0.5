"""Refit only the multimodal DMPEL router and save a checkpoint for evaluation."""

import argparse
import json
import logging
import math
from pathlib import Path
import shutil
import tempfile

from filelock import FileLock
from flax import traverse_util
import flax.nnx as nnx
import jax
import numpy as np
import orbax.checkpoint as ocp

from openpi.models import dmpel as dmpel_model
from openpi.models import model
from openpi.models.pi0 import DmpelRouter
from openpi.training import dmpel

ROUTER_KEY = "dmpel_lora_router"
POLICY_CONFIG = "pi05_libero_dmpel_multimodal"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing multimodal DMPEL training run.")
    parser.add_argument("--stage", type=int, choices=range(1, 10), required=True, help="Zero-based training stage.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the evaluation checkpoint.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, help="Defaults to the run seed plus the stage index.")
    parser.add_argument(
        "--pre-replay", action="store_true", help="Start from the saved router before coefficient replay."
    )
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if min(args.batch_size, args.epochs) <= 0 or (args.seed is not None and args.seed < 0):
        parser.error("Batch size and epochs must be positive, and seed must be nonnegative")
    return args


def run(args):
    run_dir = args.run_dir.resolve()
    stage_dir = run_dir / f"task_{args.stage:02d}"
    marker = json.loads((stage_dir / "completed.json").read_text())
    if marker["policy_config"] != POLICY_CONFIG:
        raise ValueError(f"Expected a {POLICY_CONFIG} checkpoint in {stage_dir}")
    checkpoint = stage_dir / str(marker["checkpoint_step"])
    seed = args.seed
    if seed is None:
        seed = json.loads((run_dir / "run.json").read_text())["seed"] + args.stage

    output_dir = args.output_dir.resolve()
    if output_dir.is_relative_to(checkpoint):
        raise ValueError("Output must be outside the source checkpoint")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_dir) + ".lock"):
        if output_dir.exists():
            raise FileExistsError(f"Choose a new output directory: {output_dir}")

        logging.info("Loading inference weights from %s", checkpoint)
        params = model.restore_params(checkpoint / "params", restore_type=np.ndarray)
        router_params = params[ROUTER_KEY]
        query_width = router_params["input"]["kernel"].shape[0]
        groups = len(dmpel_model.GROUPS)
        experts = args.stage + 1
        if args.pre_replay:
            snapshot = stage_dir / dmpel.PRE_REPLAY_ROUTER_FILE
            with np.load(snapshot, allow_pickle=False) as record:
                router_params = traverse_util.unflatten_dict(dict(record), sep="/")
            logging.info("Starting from pre-replay router %s", snapshot)
        router = DmpelRouter(query_width, experts, groups=groups, rngs=nnx.Rngs(seed))
        router_state = nnx.state(router)
        router_state.replace_by_pure_dict(jax.device_put(router_params))
        nnx.update(router, router_state)

        queries, targets = [], []
        # Match the original replay order before the seeded shuffle.
        for stage in (args.stage, *range(args.stage)):
            path = run_dir / f"task_{stage:02d}" / dmpel.REPLAY_FILE
            query, coefficients = dmpel.load_replay_record(
                path, query_width=query_width, groups=groups, experts=stage + 1
            )
            queries.append(query)
            targets.append(np.pad(coefficients, ((0, 0), (0, 0), (0, args.stage - stage))))

        logging.info(
            "Starting router replay for stage %02d with %d contexts, batch size %d, and learning rate %g",
            args.stage,
            sum(map(len, queries)),
            args.batch_size,
            args.learning_rate,
        )
        dmpel.fit_router_epochs(
            router,
            np.concatenate(queries),
            np.concatenate(targets),
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=seed,
            learning_rate=args.learning_rate,
        )
        params[ROUTER_KEY] = jax.tree.map(np.asarray, nnx.state(router).to_pure_dict())

        logging.info("Saving evaluation checkpoint to %s", output_dir / checkpoint.name)
        with tempfile.TemporaryDirectory(dir=output_dir.parent) as staging:
            staged_run = Path(staging) / "run"
            staged_checkpoint = staged_run / checkpoint.name
            shutil.copytree(checkpoint / "assets", staged_checkpoint / "assets")
            with ocp.PyTreeCheckpointer() as checkpointer:
                checkpointer.save(staged_checkpoint / "params", args=ocp.args.PyTreeSave({"params": params}))
            marker["router_replay"] = {
                "source_checkpoint": str(checkpoint),
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "seed": seed,
                "pre_replay": args.pre_replay,
            }
            (staged_run / "completed.json").write_text(json.dumps(marker, indent=2) + "\n")
            staged_run.rename(output_dir)

    print(output_dir / checkpoint.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    logging.getLogger("absl").setLevel(logging.WARNING)
    run(parse_args())
