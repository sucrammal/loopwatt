r"""Client side of the Jetson bridge: makes a remote board look like a local policy.

Three ways to get latency and power into a rollout, one interface, so the rollout code is
identical in all three and the cheap ones can be validated against the expensive one:

    LocalPolicy    policy runs in this process. No real power. Development only.
    TableLatency   latency and power looked up from the measured grid in results/chunk_bench.csv.
                   Runs anywhere, scales to any CPU box, needs no board. This is how you get
                   statistical power cheaply.
    RemotePolicy   a real Jetson over a socket. One board per worker. Ground truth.

The point of TableLatency is not to avoid the hardware -- it is to make the hardware's cost
reusable. The grid is already measured; re-measuring it once per rollout buys nothing and costs a
board. RemotePolicy exists to check that the table version agrees, on a subsample.
"""

import io
import json
import math
import socket
import struct

import numpy as np
from PIL import Image

DT_MS_LIBERO = 1000.0 / 20.0


def _jpeg(a, quality=92):
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class RemotePolicy:
    """One TCP connection to one Jetson. Not thread-safe; give each worker its own."""

    def __init__(self, host, port, timeout_s=60.0):
        self.sock = socket.create_connection((host, port), timeout=timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.seq = 0
        self.rtt_ms = []

    def chunk(self, img1, img2, state, task, k, ta):
        """Returns (actions [ta,7], info). info['lat_ms'] is board time, excluding network."""
        import time
        self.seq += 1
        b1, b2 = _jpeg(img1), _jpeg(img2)
        head = json.dumps({"seq": self.seq, "task": task, "state": list(map(float, state)),
                           "k": int(k), "ta": int(ta), "n1": len(b1), "n2": len(b2)}).encode()
        t0 = time.perf_counter()
        self.sock.sendall(struct.pack(">I", len(head)) + head + b1 + b2)
        (n,) = struct.unpack(">I", self._recv(4))
        resp = json.loads(self._recv(n))
        rtt = (time.perf_counter() - t0) * 1000.0
        self.rtt_ms.append(rtt)
        # Network overhead is a property of this testbed, not of a deployed robot. Keep it
        # separate from lat_ms so it can never leak into the deadline model.
        resp["rtt_ms"] = round(rtt, 3)
        resp["net_ms"] = round(rtt - resp["lat_ms"], 3)
        return np.asarray(resp.pop("action"), dtype=np.float32), resp

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            c = self.sock.recv(n - len(buf))
            if not c:
                raise ConnectionError("server closed")
            buf += c
        return bytes(buf)

    def close(self):
        self.sock.close()


class TableLatency:
    """Latency and power from the measured Jetson grid, injected into a local rollout.

    The policy still runs locally (so the actions are real), but the TIMING is the board's. That
    is the right split: action quality is a property of the policy, while latency and power are
    properties of the hardware, and the hardware's were measured once already.
    """

    def __init__(self, grid_csv, board="agx_orin", engine="tensorrt_fp16", tag=None):
        import csv
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
        from grid_defects import clean_rows, select_board

        rows = select_board(clean_rows(list(csv.DictReader(Path(grid_csv).open()))), board)
        rows = [r for r in rows if r["engine"] == engine and r["run"] == "busy"]
        if tag:
            rows = [r for r in rows if r["tag"] == tag]
        if not rows:
            raise SystemExit(f"no grid rows for board={board} engine={engine} tag={tag}")
        self.lat = {}
        for r in rows:
            self.lat.setdefault((r["tag"], int(r["k"])), []).append(float(r["lat_med_ms"]))
        self.power = {}
        self.tags = sorted({r["tag"] for r in rows})

    def lookup_ms(self, tag, k):
        v = self.lat.get((tag, k))
        if not v:
            raise KeyError(f"grid has no latency for tag={tag} k={k}; measured tags: {self.tags}")
        return float(np.median(v))


def delay_steps(latency_ms, dt_ms=DT_MS_LIBERO):
    """d: how many control steps the async splice engine is behind by. Same definition as the
    real rig's `d = ceil(L/dt)`, recomputed at LIBERO's 20 Hz instead of the robot's 30 Hz."""
    return int(math.ceil(latency_ms / dt_ms))


def stall_steps(latency_ms, ta, dt_ms=DT_MS_LIBERO):
    """Control steps the arm spends holding because the next chunk is not ready.

    The async engine computes chunk n+1 while executing chunk n's T_a actions. If inference takes
    longer than the chunk, the arm has nothing new to execute and holds its last commanded pose.
    Those steps cost actuator energy and no progress -- see sim/servo_power.py.
    """
    return max(0, delay_steps(latency_ms, dt_ms) - ta)
