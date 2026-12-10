set -x
cd /workspace/RoboTwin
uv venv --seed -p 3.10 /workspace/rt
source /workspace/rt/bin/activate
export UV_LINK_MODE=copy
uv pip install -r scripts/requirements.txt
git submodule update --init --recursive XPolicyLab
uv pip install -e XPolicyLab
SAP=$(python -m pip show sapien | grep Location | awk '{print $2}')/sapien
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SAP/wrapper/urdf_loader.py
MP=$(python -m pip show mplib | grep Location | awk '{print $2}')/mplib
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MP/planner.py
cd envs && git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git && cd curobo && python -m pip install -e . --no-build-isolation && python -m pip install warp-lang==1.12.0 setuptools==69.5.1
cd /workspace/RoboTwin
echo INSTALL_DONE
