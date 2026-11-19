"""Websocket client for the policy server."""
from __future__ import annotations

from deployment.wire import pack, unpack


class Client:
    def __init__(self, url: str):
        import websockets.sync.client
        self._connection = websockets.sync.client.connect(url, max_size=None)
        self.metadata = unpack(self._connection.recv())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._connection.close()

    def _call(self, method: str, **kwargs):
        self._connection.send(pack({"method": method, "kwargs": kwargs}))
        reply = unpack(self._connection.recv())
        if not reply.get("ok", False):
            raise RuntimeError(reply.get("error") or reply)
        return reply.get("result")

    def ping(self):
        return self._call("ping")

    def reset(self):
        self._call("reset")

    def update_obs(self, obs):
        self._call("update_obs", obs=obs)

    def get_action(self, env_idx: int = 0):
        return self._call("get_action", env_idx=env_idx)
