"""11-21: bench/vllm_forward_matrix.py plus one config, plugin_recipe_k8_two = plugin_recipe_k8 with the old two-launch
q prep (KV4_K8_PREP=two), so the fused prep (plugin_recipe_k8, the default now) and the old one are timed in the same
job and node. docs/c1_plugin_log.md, "fused q prep".

    KV4_SCRIPT=bench/vllm_forward_k8fuse.py ... --configs fp8_fi_xqa,plugin_recipe,plugin_recipe_k8,plugin_recipe_k8_two
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm_forward_matrix as vfm  # noqa: E402

args, env = vfm.CONFIGS["plugin_recipe_k8"]
vfm.CONFIGS["plugin_recipe_k8_two"] = (args, {**env, "KV4_K8_PREP": "two"})

if __name__ == "__main__":
    vfm.main()
