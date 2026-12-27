"""Exact H14 (1.101.0) -> 1.116.0 deltas for earlier reviewed exports.

The workflow, link and accepted-media digests are NOT advanced. The registry
has appended nodes and the package includes more sources. Spark and Token
LoRA now warn and delegate on foreign model classes (not hard exclusions).
Retain both ends of each transition; all other source pins stay exact.
"""

RUNTIME_SUCCESSORS = {
    '__init__.py': (
        'd64c7d0521ca7aabb03806040148982798866fa0bf89dfb95dcd9e3b329aefab',
        'a1ba5355b04f8b890b54e7c07ea512815f2bc63f4b5287c21946a82b23ac0bff',
    ),
    'pyproject.toml': (
        '28ba313ad3fafab7abebccd5e84905c2e352735d79ed5746a33183ebae5a8485',
        'fb4a9fe858d4e4d82d371be910af312cb912cafb7f836fc906cd96d15ef0fc32',
    ),
    'h3_t8/spark_runtime.py': (
        'e26bfdd5bd52deda0b6408fbae4a669e1f7c512aaaf56817261ab9135f8669cd',
        '3f0d4d1bddf0d882c3457c96d04f14ba25c1e41b38223f77a8befa0b6643dd7d',
    ),
    'h3_t8/token_lora.py': (
        'bed6df1de9230a140185fb1c71290d158c8df2cd5c6a89a0416bb0d1821c37fd',
        '19c3ccc35080490a3a51fe195e14fb85abbf57a4a40393547464bd676797fa0a',
    ),
}


def reviewed_runtime_digest(path, previous):
    if path not in RUNTIME_SUCCESSORS:
        return previous
    historical, current = RUNTIME_SUCCESSORS[path]
    if previous != historical:
        raise ValueError(f"Unexpected H14 source pin for {path}")
    return current
