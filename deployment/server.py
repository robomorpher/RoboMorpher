"""Websocket policy server."""
from __future__ import annotations

import argparse
import logging
import sys
import traceback

from deployment.checkpoint import resolve_checkpoint, read_meta
from deployment.wire import pack, unpack

log = logging.getLogger("robomorpher.server")


def dry_run(ckpt: str) -> None:
    path = resolve_checkpoint(ckpt)
    meta = read_meta(path)
    config = meta["config"]
    data = config["data"] if isinstance(config, dict) else config.data
    cameras = list(data["camera_names"])
    step = int(meta["global_step"])
    print(f"checkpoint: {path}")
    print(f"global_step: {step}")
    print(f"cameras: {cameras}")


def serve(ckpt: str, *, host: str, port: int) -> None:
    import websockets.sync.server
    from deployment.policy import Policy

    policy = Policy(ckpt)
    metadata = policy.metadata_message()
    log.info("serving %s", metadata)

    def handler(connection):
        connection.send(pack(metadata))
        for payload in connection:
            try:
                request = unpack(payload)
                method = str(request["method"])
                kwargs = request.get("kwargs") or {}
                if method == "ping":
                    result = "pong"
                elif method == "reset":
                    policy.reset()
                    result = None
                elif method == "update_obs":
                    policy.update_obs(kwargs["obs"])
                    result = None
                elif method == "update_obs_batch":
                    for obs in kwargs["obs_list"]:
                        policy.update_obs(obs)
                    result = None
                elif method == "get_action":
                    result = policy.get_action(int(kwargs.get("env_idx", 0)))
                elif method == "get_action_batch":
                    result = [policy.get_action(int(index)) for index in kwargs["env_idx_list"]]
                else:
                    raise ValueError(f"Unknown method {method}")
                connection.send(pack({"ok": True, "result": result}))
            except Exception as exc:
                log.exception("request failed")
                connection.send(pack({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}))

    with websockets.sync.server.serve(handler, host, port, max_size=None) as server:
        log.info("listening on ws://%s:%s", host, port)
        server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve a RoboMorpher checkpoint over websocket.")
    parser.add_argument("--ckpt", default="vla_robomorpher", help="Weight file, run directory, policy YAML or run name")
    parser.add_argument("--bench", choices=["RoboTwin", "EmbodiBench"], help="Training benchmark for a named run")
    parser.add_argument("--action-type", choices=["joint", "qpos"], default="joint")
    parser.add_argument("--seed", type=int, default=0, help="Training seed for a named run")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true", help="Resolve the checkpoint and print its plan")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        path = resolve_checkpoint(args.ckpt, bench=args.bench, action_type=args.action_type, seed=args.seed)
        if args.dry_run:
            dry_run(path)
            return
        serve(path, host=args.host, port=args.port)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
