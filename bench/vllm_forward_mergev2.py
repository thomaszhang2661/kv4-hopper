"""11-22: bench/vllm_forward_matrix.py plus configs for the split merge v2 (KV4_MERGE=v2, docs/smallbatch_merge_log.md),
so the old merge and v2 (with and without a higher split count) are timed per step in the same job and node.

  plugin_recipe_mv2        the recipe with KV4_MERGE=v2 (same split rule: 16 at B = 1, 8 at B = 4)
  plugin_recipe_mv2_s33    + KV4_MAX_SPLITS=64 (the rule then gives 33 at B = 1, 16 at B = 2, 8 at B = 4)
  plugin_recipe_mv2_s64    + KV4_MAX_SPLITS=64 KV4_SPLIT_CTAS=528 (64 at B = 1, 16 at B = 4, 8 at B = 8)
  plugin_recipe_rep        plugin_recipe again (drift check; own output file)

    KV4_SCRIPT=bench/vllm_forward_mergev2.py ... --configs plugin_recipe,plugin_recipe_mv2,...,plugin_recipe_rep
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm_forward_matrix as vfm  # noqa: E402

args, env = vfm.CONFIGS["plugin_recipe"]
vfm.CONFIGS["plugin_recipe_mv2"] = (args, {**env, "KV4_MERGE": "v2"})
vfm.CONFIGS["plugin_recipe_mv2_s33"] = (args, {**env, "KV4_MERGE": "v2", "KV4_MAX_SPLITS": "64"})
vfm.CONFIGS["plugin_recipe_mv2_s64"] = (args, {**env, "KV4_MERGE": "v2", "KV4_MAX_SPLITS": "64",
                                               "KV4_SPLIT_CTAS": "528"})
vfm.CONFIGS["plugin_recipe_rep"] = (args, dict(env))
# 11-22 (default switch): explicit old path, and v2 with the B = 1 cap of 33 (the proposed default), whatever the
# defaults are when this runs
vfm.CONFIGS["plugin_recipe_mv1"] = (args, {**env, "KV4_MERGE": "v1", "KV4_MAX_SPLITS_B1": "16"})
vfm.CONFIGS["plugin_recipe_mv1_rep"] = (args, {**env, "KV4_MERGE": "v1", "KV4_MAX_SPLITS_B1": "16"})
vfm.CONFIGS["plugin_recipe_mv2_16"] = (args, {**env, "KV4_MERGE": "v2", "KV4_MAX_SPLITS_B1": "16"})
vfm.CONFIGS["plugin_recipe_mv2_b1"] = (args, {**env, "KV4_MERGE": "v2", "KV4_MAX_SPLITS_B1": "33"})

if __name__ == "__main__":
    vfm.main()
