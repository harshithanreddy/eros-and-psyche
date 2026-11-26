"""One place that maps a level name to its environment and its warm-start guide."""
from envs.levels import LEVELS
from envs.plate_levels import PLATE_LEVELS
from envs.box_levels import BOX_LEVELS

ALL_LEVELS = {**LEVELS, **PLATE_LEVELS, **BOX_LEVELS}


def make_env(level, **kw):
    if level in LEVELS:
        from envs.dark_palace import DarkPalaceEnv
        return DarkPalaceEnv(level, **kw)
    if level in PLATE_LEVELS:
        from envs.plate_rooms import PlateRoomsEnv
        return PlateRoomsEnv(level, **kw)
    if level in BOX_LEVELS:
        from envs.box_world import BoxWorldEnv
        return BoxWorldEnv(level, **kw)
    raise KeyError(f"unknown level {level!r}; known: {sorted(ALL_LEVELS)}")


def guide_action(env):
    """Scripted/solver-derived Eros action (move + 6*signal) for the warm start."""
    from envs.dark_palace import DarkPalaceEnv
    if isinstance(env, DarkPalaceEnv):
        from scripts.scripted_pair import scripted_actions
        return scripted_actions(env)
    from envs.box_world import BoxWorldEnv
    if isinstance(env, BoxWorldEnv):
        from scripts.box_guide import box_guide_action
        return box_guide_action(env)
    from scripts.plate_guide import plate_guide_action
    return plate_guide_action(env)
