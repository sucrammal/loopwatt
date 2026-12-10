"""Patch XPolicyLab's DP model.py so LW_K=<n> evaluates the trained policy with n DDIM steps.

The checkpoint is trained with a 100-step DDPM scheduler. DDIM with the same betas samples the
same model in fewer steps without retraining, which is how K was swept on our real-arm DP too.
Idempotent: running it twice changes nothing.
"""
import sys

path = sys.argv[1]
src = open(path).read()
MARK = "# LW_K override"
if MARK in src:
    print("already patched"); sys.exit(0)
anchor = "        policy.to(device)\n"
assert anchor in src, "anchor not found; XPolicyLab DP model.py changed upstream"
patch = '''        # LW_K override: evaluate with K DDIM steps instead of the trained DDPM schedule.
        k = os.environ.get("LW_K")
        if k:
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            policy.noise_scheduler = DDIMScheduler.from_config(policy.noise_scheduler.config)
            policy.num_inference_steps = int(k)
            print(f"[LW] DDIM with K={int(k)} steps")
'''
open(path, "w").write(src.replace(anchor, patch + anchor, 1))
print("patched", path)
