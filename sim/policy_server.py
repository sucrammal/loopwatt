r"""Policy inference server. Runs ON A JETSON; the simulator runs somewhere else.

The experiment needs real watts and simulated episodes at the same time, and those cannot live on
the same machine: the cluster has no Jetsons and the Jetson cannot run hundreds of parallel
MuJoCo environments. So the loop is split at the chunk boundary --

    cluster worker (LIBERO)  --obs-->  Jetson (SmolVLA)  --chunk + power + latency-->  worker

-- one board per worker, which keeps inference single-stream. That matters: batching inference
across workers would change per-inference energy and make every power number meaningless.

WHAT IT SENDS BACK, AND WHY EACH FIELD EXISTS

    action      the whole chunk of T_a actions, not one action. The client executes them locally,
                so the network is used once per chunk instead of once per control step.
    lat_ms      inference time measured ON THE BOARD, excluding network. This is what feeds the
                deadline model. Round-trip time is a property of this testbed, not of a deployed
                robot, and mixing the two would inflate d and fake infeasibility.
    p_busy_mw   mean rail power over exactly the inference window.
    p_window_mw mean rail power since the previous request, i.e. including the idle gap. This is
                the one E_chunk needs; p_busy alone ignores what the board costs while waiting.

  python sim/policy_server.py --port 5555 --rail auto

Bind address defaults to localhost. The Jetson is a borrowed board on a lab network -- expose it
with an SSH tunnel, not by binding 0.0.0.0 (see docs/jetson_sim_bridge.md).
"""

import argparse
import io
import json
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from chunk_bench import Tegrastats  # noqa: E402  the one tegrastats parser; do not write a second

REPO = "HuggingFaceVLA/smolvla_libero"
MAX_FRAME = 32 << 20  # refuse absurd headers rather than allocate on a bad length


def recv_exactly(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-frame")
        buf += chunk
    return bytes(buf)


def read_request(conn):
    """[4B header_len][JSON header][img1 jpeg][img2 jpeg]"""
    (hlen,) = struct.unpack(">I", recv_exactly(conn, 4))
    if not 0 < hlen < MAX_FRAME:
        raise ConnectionError(f"bad header length {hlen}")
    head = json.loads(recv_exactly(conn, hlen))
    n1, n2 = head["n1"], head["n2"]
    if not (0 < n1 < MAX_FRAME and 0 < n2 < MAX_FRAME):
        raise ConnectionError("bad image length")
    img1 = np.asarray(Image.open(io.BytesIO(recv_exactly(conn, n1))).convert("RGB"))
    img2 = np.asarray(Image.open(io.BytesIO(recv_exactly(conn, n2))).convert("RGB"))
    return head, img1, img2


def send_response(conn, payload):
    body = json.dumps(payload).encode()
    conn.sendall(struct.pack(">I", len(body)) + body)


class Server:
    def __init__(self, device, rail):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.device = device
        self.policy = SmolVLAPolicy.from_pretrained(REPO).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, pretrained_path=REPO,
            preprocessor_overrides={"device_processor": {"device": device}})
        self.ts = Tegrastats(interval_ms=20)
        self.ts.start()
        self.rail = rail
        self.last_request_end = None
        self.lock = threading.Lock()

    def resolve_rail(self):
        if self.rail != "auto":
            return self.rail
        if self.ts.samples and "VDD_IN" in self.ts.samples[-1][1]:
            return "VDD_IN"
        return "AGX_MODULE"

    def infer(self, head, img1, img2):
        """Run one chunk. Returns T_a actions plus the measurements that make them interpretable."""
        k, ta = int(head["k"]), int(head["ta"])
        # K and T_a are inference-time config, so one loaded checkpoint serves the whole grid.
        self.policy.config.num_steps = k
        self.policy.config.n_action_steps = ta

        def to_t(a):
            return torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255.0

        batch = {"observation.images.image": to_t(img1),
                 "observation.images.image2": to_t(img2),
                 "observation.state": torch.tensor(head["state"], dtype=torch.float32),
                 "task": head["task"]}

        self.policy.reset()  # force a model run; the client owns the chunk queue, not the server
        t0 = time.perf_counter()
        with torch.inference_mode():
            acts = [self.post(self.policy.select_action(self.pre(batch))).squeeze(0).cpu().numpy()
                    for _ in range(ta)]
        if self.device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        rail = self.resolve_rail()
        window_start = self.last_request_end if self.last_request_end is not None else t0
        self.last_request_end = t1
        self._trim(t1)
        return {
            "seq": head.get("seq"),
            "action": [a.tolist() for a in acts],
            "lat_ms": round((t1 - t0) * 1000.0, 3),
            "p_busy_mw": self.ts.mean_mw(t0, t1, rail),
            "p_window_mw": self.ts.mean_mw(window_start, t1, rail),
            "temp_c": self.ts.mean_temp(t0, t1),
            "rail": rail,
            "k": k, "ta": ta,
        }

    def _trim(self, now, keep_s=30.0):
        """Tegrastats.samples is unbounded by design for a short bench run. A server runs for
        hours, so old samples are dropped or it grows without limit."""
        s = self.ts.samples
        if len(s) > 20000:
            self.ts.samples = [x for x in s if x[0] > now - keep_s]

    def serve(self, conn, addr):
        print(f"[server] client {addr}")
        try:
            while True:
                head, img1, img2 = read_request(conn)
                with self.lock:          # one inference at a time: batching would change the energy
                    send_response(conn, self.infer(head, img1, img2))
        except (ConnectionError, OSError, json.JSONDecodeError) as e:
            print(f"[server] client {addr} gone: {e}")
        finally:
            conn.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1",
                   help="keep localhost and use an SSH tunnel; 0.0.0.0 exposes a borrowed board")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rail", default="auto", help="auto | VDD_IN | AGX_MODULE")
    a = p.parse_args()

    srv = Server(a.device, a.rail)
    print(f"[server] policy loaded on {a.device}; tegrastats "
          f"{'up' if srv.ts.available else 'UNAVAILABLE -- power will be null'}")

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((a.host, a.port))
    s.listen(8)
    print(f"[server] listening on {a.host}:{a.port}")

    def shutdown(*_):
        print("\n[server] stopping tegrastats and exiting")
        srv.ts.stop()
        s.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        conn, addr = s.accept()
        threading.Thread(target=srv.serve, args=(conn, addr), daemon=True).start()


if __name__ == "__main__":
    main()
