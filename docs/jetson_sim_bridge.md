# Running the sim on a cluster and the policy on a Jetson

Status: harness written, **not yet run end to end** — no cluster access as of 2026-11-25.
Code: [`sim/policy_server.py`](../sim/policy_server.py), [`sim/policy_client.py`](../sim/policy_client.py).

## The split, and why it is at the chunk boundary

```
   cluster worker                                     lab
  ┌────────────────┐    obs (2 JPEG + state)   ┌──────────────┐
  │ LIBERO / MuJoCo│ ─────────────────────────▶│ Jetson       │
  │                │                            │ SmolVLA      │
  │ executes chunk │◀───────────────────────── │ + tegrastats │
  └────────────────┘   T_a actions, lat_ms,     └──────────────┘
                       p_busy_mw, p_window_mw
```

One request per **chunk**, not per control step. At T_a=10 that is 10x less network traffic and it
matches the real async splice engine, where inference for chunk n+1 overlaps execution of chunk n.

**One board per worker, strictly.** Batching inference across workers would change per-inference
energy and make every power number meaningless. The server holds a lock for exactly this reason.

## The constraint that shapes everything: you have two boards

An AGX Orin and an Orin Nano. So hardware-in-the-loop caps at **two concurrent workers**, no
matter how large the cluster allocation is. The cluster cannot give you more real watts.

That is not a problem, it is the design:

| workers | source | measures | scale |
|---|---|---|---|
| hundreds | `TableLatency` | success rate, actuator energy, stalls | whole cluster |
| two | `RemotePolicy` | real latency, real watts | the two boards |

`TableLatency` injects latency looked up from the already-measured grid
(`results/chunk_bench.csv`, 1238 rows) into a local rollout. The policy still runs for real, so
the actions are real; only the *timing* comes from the table. Action quality is a property of the
policy; latency and power are properties of the hardware, and the hardware's were measured once.

So the cluster buys statistical power, and the two boards exist to **validate the table on a
subsample**. Plan the experiment that way rather than hoping for more boards.

## Network: the part that will actually block you

The cluster almost certainly cannot open a connection *into* your lab. Campus NAT and firewalls
mean the Jetson has to initiate, or you need an overlay network. In rough order of likelihood:

1. **Overlay VPN (Tailscale / WireGuard).** Install on both the Jetson and in the job's container.
   Both dial out, both get stable addresses. Easiest if the cluster permits it; many HPC centres
   do not allow it on compute nodes, so ask before building on it.
2. **SSH reverse tunnel via a bastion both sides can reach.**
   ```bash
   # on the Jetson, dialling out:
   ssh -N -R 5555:localhost:5555 user@bastion.example.edu
   # in the cluster job:
   ssh -N -L 5555:localhost:5555 user@bastion.example.edu
   # the worker then connects to 127.0.0.1:5555
   ```
   Needs the bastion's `GatewayPorts`/forwarding policy to allow it. Add `autossh` or a retry loop;
   a multi-hour run will outlive at least one dropped tunnel.
3. **Compute nodes with no outbound network at all.** Common. Then HIL is impossible from a batch
   job, and the Jetsons are driven from a login node or from a workstation instead, while the
   cluster runs `TableLatency` only.

**Do not bind the server to `0.0.0.0`.** The AGX is a borrowed board. The default is localhost and
it should stay that way; tunnel to it.

Bandwidth is not a concern: two 256x256 JPEGs are ~20 KB each, so ~80 KB/s per worker at T_a=10.
Latency is: the client records `rtt_ms` and `net_ms` separately from the board's `lat_ms`, because
round-trip time is a property of this testbed and not of a deployed robot. **Only `lat_ms` feeds
the deadline model.** Letting RTT into `d` would invent infeasibility that no real robot has.

## Before you have access: what to find out

Ask these first — several change the design, not just the config.

- **Outbound network from compute nodes?** Decides whether HIL is possible at all from a batch job.
- **Containers: Apptainer/Singularity, or bare modules?** LIBERO's stack (robosuite 1.4.0, mujoco
  <3.9, torch) is far easier to pin in a container. Build it locally, ship the image.
- **GPU nodes with EGL?** MuJoCo offscreen rendering on Linux wants `MUJOCO_GL=egl` and a GPU. On
  CPU-only nodes you fall back to `osmesa`, which is **much** slower — the difference between a
  2-hour sweep and an overnight one. Benchmark `smoke_render.py` on one node before requesting a
  large allocation.
- **Scratch quota and job wall-clock limit?** Sets episodes per job and how aggressively results
  must be checkpointed.
- **Is an overlay VPN permitted on compute nodes?** Decides option 1 above.

## Running it

On the Jetson:

```bash
python sim/policy_server.py --port 5555 --device cuda --rail auto
```

`--rail auto` picks `VDD_IN` on the Nano and `AGX_MODULE` (summed module rails) on the AGX. These
are **not comparable across boards** — the Nano's is the whole carrier board, the AGX's is the
module only — which is why every row carries `board` and why `grid_defects.select_board` exists.
The server reports which rail it used in every response; keep it with the data.

On the cluster, point a worker at the tunnel:

```python
from policy_client import RemotePolicy, stall_steps
pol = RemotePolicy("127.0.0.1", 5555)
actions, info = pol.chunk(agentview, wrist, state, task_text, k=4, ta=10)
# info: lat_ms (board), rtt_ms, net_ms, p_busy_mw, p_window_mw, temp_c, rail
hold = stall_steps(info["lat_ms"], ta=10)   # control steps the arm spends holding
```

## Two things to check on the first real run

- **`p_window_mw` vs `p_busy_mw`.** The first averages over the whole interval since the previous
  request, including the idle gap; the second only over inference. `E_chunk` needs the first.
  Reporting `p_busy` alone ignores what the board costs while waiting and overstates the benefit
  of finishing early.
- **Does `lat_ms` from the server match the grid's `lat_med_ms` for the same (tag, K)?** If it
  does not, `TableLatency` is lying to every cluster worker and the whole scaling plan rests on
  it. This is the single most important validation in the setup, and it is cheap: one board, one
  tag, a few K values.
