"""
Phase 5 rule 1 (docs/explainability_protocol.md §8): no sweep, input swap or SHAP value on any trained agent
before the code is frozen (step B6, tag phase5-code-frozen).

    from guard import frozen_policy
    f = frozen_policy(1)        # refused until models/explainability_spec.json exists and matches

Every Phase 5 script that sweeps, swaps or explains gets its agents only through frozen_policy(). The
self-tests use made-up policies and never call it.
"""

import policy_fn                                                          # sets threads and import paths first
from state_set import REPO_ROOT

SPEC = REPO_ROOT / "models" / "explainability_spec.json"
_CHECKED = []                                                             # once per process


def require_code_freeze():
    if _CHECKED:
        return
    if not SPEC.exists():
        raise RuntimeError("models/explainability_spec.json is missing: the Phase 5 code is not frozen yet, so no "
                           "trained agent may be swept or explained (rule 1)")
    from freeze_phase5 import check_phase5_spec                           # written at B6
    check_phase5_spec()
    _CHECKED.append(True)


def frozen_policy(run):
    require_code_freeze()
    return policy_fn.load_policy(run)


def main():
    try:
        require_code_freeze()
        print("Phase 5 code freeze: in place and matching")
    except RuntimeError as e:
        print(f"Phase 5 code freeze: NOT in place ({e})")


if __name__ == "__main__":
    main()
