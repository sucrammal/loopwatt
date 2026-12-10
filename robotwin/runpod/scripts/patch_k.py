import re
p='XPolicyLab/policy/DP/diffusion_policy/policy/diffusion_unet_image_policy.py'
s=open(p).read()
old="""        model = self.model
        scheduler = self.noise_scheduler
"""
new="""        model = self.model
        scheduler = self.noise_scheduler
        # LoopWatt K sweep: DP_K=<steps> swaps in a DDIM sampler (same trained weights)
        _k = os.environ.get("DP_K")
        if _k:
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
            self.num_inference_steps = int(_k)
            kwargs.pop("generator", None)
"""
assert s.count(old)==1
s=s.replace(old,new)
if not re.search(r'^import os', s, re.M): s='import os\n'+s
open(p,'w').write(s)
print('PATCHED')
