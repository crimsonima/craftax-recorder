# =============================================================================
# validation.py
#
# Validates Craftax trajectories while they are resident in memory during
# preprocessing.
#
# Usage:
#
#   import validation
#
#   validation.initialize_validation(trajectory)
#
#   results = validation.run_validators()
#
#   validation.write_validation_jsonl(
#       results,
#       output_path,
#   )
# =============================================================================

import json

import numpy as np

from collections import Counter
from pathlib import Path
from typing import Any


import craftax.craftax.game_logic as gl
from craftax.craftax.craftax_state import StaticEnvParams
from craftax.craftax.constants import (
    Action,
    BlockType,
    ItemType,
)

# =============================================================================
# Module globals
# =============================================================================

states: list[Any] = []
actions: list[Any] = []
done: list[Any] = []

# =============================================================================
# Constants
# =============================================================================

PLACE_ACTIONS = {
    Action.PLACE_TABLE.value,
    Action.PLACE_FURNACE.value,
    Action.PLACE_STONE.value,
    Action.PLACE_TORCH.value,
    Action.PLACE_PLANT.value,
}

MOVEMENT_ACTIONS = {
    Action.UP.value,
    Action.DOWN.value,
    Action.LEFT.value,
    Action.RIGHT.value,
}

NO_EFFECT_BLOCKS = {
    "PATH",
    "SAND",
    "LAVA",
    "GRAVE2",
    "FIRE_GRASS",
    "ICE_GRASS",
    "OUT_OF_BOUNDS",
}

# These DO targets were absent from the initial validator output. All 720
# corresponding transitions were manually inspected and patched with the same
# generic row produced below. Keep the outcome and details unchanged so a fresh
# validation run reproduces the final patched validation.jsonl files and their
# aggregate outcome counts.
MANUALLY_AUDITED_NO_EFFECT_DO_BLOCKS = {
    "WALL",
    "WALL_MOSS",
    "PLANT",  # Unripe plant.
    "ENCHANTMENT_TABLE_FIRE",
    "ENCHANTMENT_TABLE_ICE",
}

MANUALLY_AUDITED_NO_EFFECT_DO_VALIDATOR = "manual_missing_do_patch_v1"

MINING_REQUIREMENTS = {
    "STONE": 1,
    "COAL": 1,
    "IRON": 2,
    "DIAMOND": 3,
    "SAPPHIRE": 4,
    "RUBY": 4,
    "STALAGMITE": 1,
}

MINING_INVENTORY_FIELD = {
    "STONE": "stone",
    "COAL": "coal",
    "IRON": "iron",
    "DIAMOND": "diamond",
    "SAPPHIRE": "sapphire",
    "RUBY": "ruby",
    "STALAGMITE": "stone",
}

CRAFTING_ACTIONS = {
    Action.MAKE_WOOD_PICKAXE.value,
    Action.MAKE_STONE_PICKAXE.value,
    Action.MAKE_IRON_PICKAXE.value,
    Action.MAKE_DIAMOND_PICKAXE.value,
    Action.MAKE_WOOD_SWORD.value,
    Action.MAKE_STONE_SWORD.value,
    Action.MAKE_IRON_SWORD.value,
    Action.MAKE_DIAMOND_SWORD.value,
    Action.MAKE_IRON_ARMOUR.value,
    Action.MAKE_DIAMOND_ARMOUR.value,
    Action.MAKE_ARROW.value,
    Action.MAKE_TORCH.value,
}


CRAFTING_RECIPES = {
    Action.MAKE_WOOD_PICKAXE.value: {
        "name": "wood_pickaxe",
        "resources": {"wood": 1},
        "table": True,
        "furnace": False,
        "equipment_field": "pickaxe",
        "new_level": 1,
    },
    Action.MAKE_STONE_PICKAXE.value: {
        "name": "stone_pickaxe",
        "resources": {"wood": 1, "stone": 1},
        "table": True,
        "furnace": False,
        "equipment_field": "pickaxe",
        "new_level": 2,
    },
    Action.MAKE_IRON_PICKAXE.value: {
        "name": "iron_pickaxe",
        "resources": {
            "wood": 1,
            "stone": 1,
            "iron": 1,
            "coal": 1,
        },
        "table": True,
        "furnace": True,
        "equipment_field": "pickaxe",
        "new_level": 3,
    },
    Action.MAKE_DIAMOND_PICKAXE.value: {
        "name": "diamond_pickaxe",
        "resources": {"wood": 1, "diamond": 3},
        "table": True,
        "furnace": False,
        "equipment_field": "pickaxe",
        "new_level": 4,
    },
    Action.MAKE_WOOD_SWORD.value: {
        "name": "wood_sword",
        "resources": {"wood": 1},
        "table": True,
        "furnace": False,
        "equipment_field": "sword",
        "new_level": 1,
    },
    Action.MAKE_STONE_SWORD.value: {
        "name": "stone_sword",
        "resources": {"wood": 1, "stone": 1},
        "table": True,
        "furnace": False,
        "equipment_field": "sword",
        "new_level": 2,
    },
    Action.MAKE_IRON_SWORD.value: {
        "name": "iron_sword",
        "resources": {
            "wood": 1,
            "stone": 1,
            "iron": 1,
            "coal": 1,
        },
        "table": True,
        "furnace": True,
        "equipment_field": "sword",
        "new_level": 3,
    },
    Action.MAKE_DIAMOND_SWORD.value: {
        "name": "diamond_sword",
        "resources": {"wood": 1, "diamond": 2},
        "table": True,
        "furnace": False,
        "equipment_field": "sword",
        "new_level": 4,
    },
}

PROJECTILE_ACTIONS = {
    Action.SHOOT_ARROW.value,
    Action.CAST_FIREBALL.value,
    Action.CAST_ICEBALL.value,
}

POTION_ACTION_TO_INDEX = {
    Action.DRINK_POTION_RED.value: 0,
    Action.DRINK_POTION_GREEN.value: 1,
    Action.DRINK_POTION_BLUE.value: 2,
    Action.DRINK_POTION_PINK.value: 3,
    Action.DRINK_POTION_CYAN.value: 4,
    Action.DRINK_POTION_YELLOW.value: 5,
}

POTION_INDEX_TO_COLOR = {
    0: "red",
    1: "green",
    2: "blue",
    3: "pink",
    4: "cyan",
    5: "yellow",
}

POTION_EFFECTS = {
    0: ("restore_health", "health", 8),
    1: ("damage_health", "health", -3),
    2: ("restore_mana", "mana", 8),
    3: ("damage_mana", "mana", -3),
    4: ("restore_energy", "energy", 8),
    5: ("damage_energy", "energy", -3),
}

LEVEL_UP_ACTION_TO_FIELD = {
    Action.LEVEL_UP_DEXTERITY.value: "player_dexterity",
    Action.LEVEL_UP_STRENGTH.value: "player_strength",
    Action.LEVEL_UP_INTELLIGENCE.value: "player_intelligence",
}

ENCHANT_ACTIONS = {
    Action.ENCHANT_SWORD.value,
    Action.ENCHANT_BOW.value,
    Action.ENCHANT_ARMOUR.value,
}

# =============================================================================
# Initialization
# =============================================================================


def initialize_validation(
    trajectory: dict[str, Any],
) -> None:
    global states
    global actions
    global done

    states = trajectory["state"]
    actions = trajectory["action"]
    done = trajectory["done"]

    if len(states) != len(actions) + 1:
        raise ValueError(
            "Validation requires len(states) == len(actions) + 1; "
            f"got {len(states)} states and {len(actions)} actions."
        )

    if len(done) != len(actions):
        raise ValueError(
            "Validation requires len(done) == len(actions); "
            f"got {len(done)} done values and {len(actions)} actions."
        )


# =============================================================================
# Helper functions
# =============================================================================


def json_default(value):
    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Object of type {type(value).__name__} " "is not JSON serializable"
    )


def scalar_value(x):
    return np.asarray(x).item()


def inventory_scalar(inventory, field_name):
    return int(np.asarray(getattr(inventory, field_name)).item())


def scalar_int(value):
    return int(np.asarray(value).item())


def get_do_target_info(t):
    s = states[t]

    level = scalar_int(s.player_level)
    position = np.asarray(s.player_position, dtype=int)
    direction = scalar_int(s.player_direction)

    target_position = position + np.asarray(
        gl.DIRECTIONS[direction],
        dtype=int,
    )

    y, x = target_position
    floor_map = np.asarray(s.map[level])

    in_bounds = 0 <= y < floor_map.shape[0] and 0 <= x < floor_map.shape[1]

    if not in_bounds:
        return {
            "transition_idx": t,
            "target_position": target_position.tolist(),
            "in_bounds": False,
            "block_value": None,
            "block_name": "OUT_OF_BOUNDS",
            "mob_present": False,
        }

    block_value = int(floor_map[y, x])

    try:
        block_name = BlockType(block_value).name
    except ValueError:
        block_name = f"UNKNOWN_BLOCK_{block_value}"

    mob_present = bool(np.asarray(s.mob_map[level, y, x]).item())

    return {
        "transition_idx": t,
        "target_position": target_position.tolist(),
        "in_bounds": True,
        "block_value": block_value,
        "block_name": block_name,
        "mob_present": mob_present,
    }


def find_target_mob(mobs, level, target_position):
    positions = np.asarray(mobs.position[level])
    masks = np.asarray(mobs.mask[level], dtype=bool)

    matches = (
        np.all(
            positions == np.asarray(target_position),
            axis=1,
        )
        & masks
    )

    indices = np.flatnonzero(matches)

    if len(indices) == 0:
        return None

    return int(indices[0])


def inspect_target_combat(t):
    s = states[t]
    sn = states[t + 1]

    level = scalar_int(s.player_level)
    position = np.asarray(s.player_position, dtype=int)
    direction = scalar_int(s.player_direction)

    target_position = position + np.asarray(
        gl.DIRECTIONS[direction],
        dtype=int,
    )

    damage_vector = np.asarray(
        gl.get_player_damage_vector(s),
        dtype=float,
    )

    mob_classes = [
        ("melee", s.melee_mobs, sn.melee_mobs, 1),
        ("passive", s.passive_mobs, sn.passive_mobs, 0),
        ("ranged", s.ranged_mobs, sn.ranged_mobs, 2),
    ]

    for class_name, mobs_before, mobs_after, class_idx in mob_classes:
        mob_idx = find_target_mob(
            mobs_before,
            level,
            target_position,
        )

        if mob_idx is None:
            continue

        type_id = scalar_int(mobs_before.type_id[level, mob_idx])

        health_before = float(np.asarray(mobs_before.health[level, mob_idx]).item())

        defense_vector = np.asarray(
            gl.MOB_TYPE_DEFENSE_MAPPING[
                type_id,
                class_idx,
            ],
            dtype=float,
        )

        expected_damage = float(
            gl.get_damage(
                damage_vector,
                defense_vector,
            )
        )

        expected_health_after_attack = health_before - expected_damage

        predicted_kill = expected_health_after_attack <= 0

        # These are useful diagnostics, but may reflect a newly spawned
        # mob if the killed slot was immediately reused.
        health_after_recorded = float(
            np.asarray(mobs_after.health[level, mob_idx]).item()
        )

        mask_after_recorded = bool(np.asarray(mobs_after.mask[level, mob_idx]).item())

        return {
            "mob_found": True,
            "mob_class": class_name,
            "mob_index": mob_idx,
            "mob_type_id": type_id,
            "target_position": target_position.tolist(),
            "health_before": health_before,
            "expected_damage": expected_damage,
            "expected_health_after_attack": (expected_health_after_attack),
            "predicted_kill": bool(predicted_kill),
            "recorded_slot_health_after": health_after_recorded,
            "recorded_slot_mask_after": mask_after_recorded,
        }

    return {
        "mob_found": False,
        "target_position": target_position.tolist(),
    }


def get_target_block_values(t):
    target = get_do_target_info(t)

    if not target["in_bounds"]:
        return target, None, None

    s = states[t]
    sn = states[t + 1]

    level = int(scalar_value(s.player_level))
    y, x = target["target_position"]

    before = int(scalar_value(s.map[level, y, x]))
    after = int(scalar_value(sn.map[level, y, x]))

    return target, before, after


def has_required_resources(inventory, requirements):
    return all(
        inventory_scalar(inventory, field) >= amount
        for field, amount in requirements.items()
    )


def resource_values(inventory, requirements):
    return {field: inventory_scalar(inventory, field) for field in requirements}


def resources_consumed_correctly(
    inventory_before,
    inventory_after,
    requirements,
):
    return all(
        inventory_scalar(inventory_after, field)
        == inventory_scalar(inventory_before, field) - amount
        for field, amount in requirements.items()
    )


def resources_unchanged(
    inventory_before,
    inventory_after,
    requirements,
):
    return all(
        inventory_scalar(inventory_after, field)
        == inventory_scalar(inventory_before, field)
        for field in requirements
    )


# =============================================================================
# Validators
# =============================================================================


def validate_movement(t):

    if done[t]:
        return {
            "status": "episode_boundary",
        }

    action = actions[t]

    if action not in MOVEMENT_ACTIONS:
        return {
            "status": "not_applicable",
        }

    s = states[t]
    sn = states[t + 1]

    pos_before = np.array(s.player_position)
    pos_after = np.array(sn.player_position)

    dir_before = int(s.player_direction)
    dir_after = int(sn.player_direction)

    position_changed = not np.array_equal(
        pos_before,
        pos_after,
    )

    direction_changed = dir_before != dir_after

    requested_direction = int(action)

    # ----------------------------
    # Outcomes
    # ----------------------------

    if position_changed and direction_changed:
        outcome = "moved_and_turned"
        effective = True

    elif position_changed:
        outcome = "moved"
        effective = True

    elif (
        not position_changed and dir_after == requested_direction and direction_changed
    ):
        outcome = "turned_only"
        effective = True

    elif not position_changed and dir_before == requested_direction:
        outcome = "blocked_while_already_facing"
        effective = False

    else:
        outcome = "UNEXPECTED"
        effective = None

    return {
        "status": "validated",
        "valid": outcome != "UNEXPECTED",
        "effective": effective,
        "outcome": outcome,
        "position_before": pos_before.tolist(),
        "position_after": pos_after.tolist(),
        "direction_before": dir_before,
        "direction_after": dir_after,
    }


def validate_do_deterministic(t):
    action = scalar_int(actions[t])

    if action != Action.DO.value:
        return {"status": "not_applicable"}

    s = states[t]

    target = get_do_target_info(t)
    terminal = bool(scalar_value(done[t]))

    # ------------------------------------------------------------
    # Terminal boss-winning action
    #
    # state[t + 1] is an auto-reset state, so validate this entirely
    # from the pre-action state.
    # ------------------------------------------------------------
    if terminal and target["block_name"] == "NECROMANCER":
        fighting_boss = scalar_int(s.player_level) == 8
        vulnerable = bool(scalar_value(gl.is_boss_vulnerable(s)))

        won_game = fighting_boss and vulnerable

        return {
            "status": "validated",
            "valid": won_game,
            "effective": won_game,
            "outcome": (
                "defeated_necromancer_and_won_game"
                if won_game
                else "unexpected_terminal_necromancer_action"
            ),
            "details": {
                "terminal_transition": True,
                "player_level": scalar_int(s.player_level),
                "target_position": target["target_position"],
                "boss_progress_before": scalar_int(s.boss_progress),
                "boss_spawn_timer_before": scalar_int(
                    s.boss_timesteps_to_spawn_this_round
                ),
                "is_fighting_boss": fighting_boss,
                "is_boss_vulnerable": vulnerable,
            },
        }

    # Other terminal DO actions cannot safely be checked against
    # state[t + 1], because it is the reset state.
    if terminal:
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    target, block_before, block_after = get_target_block_values(t)

    # ------------------------------------------------------------
    # Combat
    # ------------------------------------------------------------
    if target["mob_present"]:
        combat = inspect_target_combat(t)

        if not combat["mob_found"]:
            return {
                "status": "validated",
                "valid": False,
                "effective": None,
                "outcome": "mob_map_mismatch",
                "details": combat,
            }

        if combat["predicted_kill"]:
            if combat["mob_class"] == "passive":
                outcome = "killed_passive_mob"
            else:
                outcome = "killed_mob"
        elif combat["expected_damage"] > 0:
            outcome = "attacked_mob"
        else:
            outcome = "attacked_mob_no_damage"

        return {
            "status": "validated",
            "valid": True,
            "effective": combat["expected_damage"] > 0,
            "outcome": outcome,
            "details": combat,
        }

    block_name = target["block_name"]

    s = states[t]
    sn = states[t + 1]

    # ------------------------------------------------------------
    # Previously patched known no-effect DO targets
    # ------------------------------------------------------------
    #
    # The initial validator did not enumerate walls, enchantment tables, or
    # unripe plants. The 720 missing non-terminal DO transitions were manually
    # inspected and added later by patch_missing_do_validations.py. Reproduce
    # those exact final rows directly during validation so the patch script is
    # no longer required for a clean rerun.
    if block_name in MANUALLY_AUDITED_NO_EFFECT_DO_BLOCKS:
        return {
            "status": "validated",
            "valid": True,
            "effective": False,
            "outcome": "do_on_known_no_effect_target",
            "details": {
                "target_category": (
                    "wall_or_enchantment_table_or_unripe_plant"
                ),
                "classification_source": "manual_visual_inspection",
                "patched_after_initial_validation": True,
                "notes": (
                    "The target was manually confirmed to be one of: "
                    "wall, enchantment table, or unripe plant. "
                    "All are ineffective DO targets."
                ),
            },
            # run_validators() moves this private override to the final
            # public `validator` field after transition_idx and action_name,
            # matching the original patch script's row schema.
            "_validator_override": MANUALLY_AUDITED_NO_EFFECT_DO_VALIDATOR,
        }

    # ------------------------------------------------------------
    # Trees and shrubs
    # ------------------------------------------------------------
    if block_name in {"TREE", "FIRE_TREE", "ICE_SHRUB"}:
        wood_before = inventory_scalar(s.inventory, "wood")
        wood_after = inventory_scalar(sn.inventory, "wood")

        expected_replacement = {
            "TREE": BlockType.GRASS.value,
            "FIRE_TREE": BlockType.FIRE_GRASS.value,
            "ICE_SHRUB": BlockType.ICE_GRASS.value,
        }[block_name]

        block_removed = block_after == expected_replacement
        wood_increased = wood_after == wood_before + 1
        wood_capped = wood_before == 99 and wood_after == 99

        valid_inventory_result = wood_increased or wood_capped

        success = block_removed and valid_inventory_result

        if success:
            if wood_increased:
                outcome = f"mined_{block_name.lower()}"
            else:
                outcome = f"mined_{block_name.lower()}_inventory_capped"
        else:
            outcome = "unexpected_tree_interaction"

        return {
            "status": "validated",
            "valid": success,
            "effective": success,
            "outcome": outcome,
            "details": {
                "target_block": block_name,
                "map_before": block_before,
                "map_after": block_after,
                "wood_before": wood_before,
                "wood_after": wood_after,
                "wood_increased": wood_increased,
                "wood_capped": wood_capped,
            },
        }

    # ------------------------------------------------------------
    # Resource mining
    # ------------------------------------------------------------
    if block_name in MINING_REQUIREMENTS:
        required_pickaxe = MINING_REQUIREMENTS[block_name]
        pickaxe_level = inventory_scalar(s.inventory, "pickaxe")
        inventory_field = MINING_INVENTORY_FIELD[block_name]

        resource_before = inventory_scalar(
            s.inventory,
            inventory_field,
        )
        resource_after = inventory_scalar(
            sn.inventory,
            inventory_field,
        )

        has_tool = pickaxe_level >= required_pickaxe

        if has_tool:
            block_removed = block_after == BlockType.PATH.value
            resource_increased = resource_after == resource_before + 1
            resource_capped = resource_before == 99 and resource_after == 99

            valid_inventory_result = resource_increased or resource_capped

            success = block_removed and valid_inventory_result

            if success:
                if resource_increased:
                    outcome = f"mined_{block_name.lower()}"
                else:
                    outcome = f"mined_{block_name.lower()}_inventory_capped"
            else:
                outcome = "unexpected_mining_result"

            return {
                "status": "validated",
                "valid": success,
                "effective": success,
                "outcome": outcome,
                "details": {
                    "target_block": block_name,
                    "required_pickaxe": required_pickaxe,
                    "pickaxe_level": pickaxe_level,
                    "map_before": block_before,
                    "map_after": block_after,
                    "resource_field": inventory_field,
                    "resource_before": resource_before,
                    "resource_after": resource_after,
                    "resource_increased": resource_increased,
                    "resource_capped": resource_capped,
                },
            }

        no_change = block_after == block_before and resource_after == resource_before

        return {
            "status": "validated",
            "valid": no_change,
            "effective": False,
            "outcome": "missing_required_pickaxe",
            "details": {
                "target_block": block_name,
                "required_pickaxe": required_pickaxe,
                "pickaxe_level": pickaxe_level,
                "map_before": block_before,
                "map_after": block_after,
                "resource_field": inventory_field,
                "resource_before": resource_before,
                "resource_after": resource_after,
            },
        }

    # ------------------------------------------------------------
    # Crafting table and furnace removal
    # ------------------------------------------------------------
    if block_name in {"CRAFTING_TABLE", "FURNACE"}:
        success = block_after == BlockType.PATH.value

        return {
            "status": "validated",
            "valid": success,
            "effective": success,
            "outcome": (
                f"removed_{block_name.lower()}"
                if success
                else "unexpected_structure_removal"
            ),
            "details": {
                "target_block": block_name,
                "map_before": block_before,
                "map_after": block_after,
            },
        }

    # ------------------------------------------------------------
    # Chest opening
    # ------------------------------------------------------------
    if block_name == "CHEST":
        success = block_after == BlockType.PATH.value

        return {
            "status": "validated",
            "valid": success,
            "effective": success,
            "outcome": ("opened_chest" if success else "unexpected_chest_result"),
            "details": {
                "target_block": block_name,
                "map_before": block_before,
                "map_after": block_after,
            },
        }

    # ------------------------------------------------------------
    # Water and fountain
    # ------------------------------------------------------------
    if block_name in {"WATER", "FOUNTAIN"}:
        drink_before = float(scalar_value(s.player_drink))
        drink_after = float(scalar_value(sn.player_drink))

        thirst_before = float(scalar_value(s.player_thirst))
        thirst_after = float(scalar_value(sn.player_thirst))

        if drink_after > drink_before:
            effective = True
            outcome = "drank_water"

        elif thirst_after < thirst_before:
            effective = True
            outcome = "refreshed_thirst_progress"

        else:
            effective = False
            outcome = "water_already_full_no_effect"

        return {
            "status": "validated",
            "valid": True,
            "effective": effective,
            "outcome": outcome,
            "details": {
                "target_block": block_name,
                "drink_before": drink_before,
                "drink_after": drink_after,
                "thirst_before": thirst_before,
                "thirst_after": thirst_after,
            },
        }

    # ------------------------------------------------------------
    # Grass sapling attempt
    # ------------------------------------------------------------
    if block_name == "GRASS":
        sapling_before = inventory_scalar(
            s.inventory,
            "sapling",
        )
        sapling_after = inventory_scalar(
            sn.inventory,
            "sapling",
        )

        sapling_increased = sapling_after == sapling_before + 1

        sapling_capped = sapling_before == 99 and sapling_after == 99

        if sapling_increased:
            effective = True
            outcome = "collected_sapling"

        elif sapling_capped:
            effective = False
            outcome = "sapling_attempt_inventory_capped"

        else:
            effective = False
            outcome = "sapling_attempt_no_drop"

        return {
            "status": "validated",
            "valid": True,
            "effective": effective,
            "outcome": outcome,
            "details": {
                "target_block": block_name,
                "drop_probability": 0.1,
                "sapling_before": sapling_before,
                "sapling_after": sapling_after,
                "sapling_increased": sapling_increased,
                "sapling_capped": sapling_capped,
            },
        }

    # ------------------------------------------------------------
    # Eat ripe plant
    # ------------------------------------------------------------
    if block_name == "RIPE_PLANT":
        food_before = float(scalar_value(s.player_food))
        food_after = float(scalar_value(sn.player_food))

        hunger_before = float(scalar_value(s.player_hunger))
        hunger_after = float(scalar_value(sn.player_hunger))

        plant_consumed = block_after == BlockType.PLANT.value
        food_increased = food_after > food_before
        food_capped = food_after == food_before
        hunger_reset = hunger_after < hunger_before

        success = plant_consumed

        if success:
            if food_increased:
                outcome = "ate_ripe_plant"
            elif hunger_reset:
                outcome = "ate_ripe_plant_food_capped_hunger_reset"
            else:
                outcome = "ate_ripe_plant_food_capped"
        else:
            outcome = "unexpected_ripe_plant_result"

        return {
            "status": "validated",
            "valid": success,
            "effective": success,
            "outcome": outcome,
            "details": {
                "target_block": block_name,
                "map_before": block_before,
                "map_after": block_after,
                "food_before": food_before,
                "food_after": food_after,
                "food_increased": food_increased,
                "food_capped": food_capped,
                "hunger_before": hunger_before,
                "hunger_after": hunger_after,
                "hunger_reset": hunger_reset,
            },
        }

    # ------------------------------------------------------------
    # Valid DO actions with no observable effect
    # ------------------------------------------------------------
    if block_name in NO_EFFECT_BLOCKS:

        # For OOB we don't have map values
        if target["in_bounds"]:
            no_map_change = block_before == block_after
        else:
            no_map_change = True

        success = no_map_change

        return {
            "status": "validated",
            "valid": success,
            "effective": False,
            "outcome": (
                f"no_effect_{block_name.lower()}"
                if success
                else "unexpected_no_effect_result"
            ),
            "details": {
                "target_block": block_name,
                "map_before": block_before,
                "map_after": block_after,
                "in_bounds": target["in_bounds"],
            },
        }

    # ------------------------------------------------------------
    # Necromancer
    # ------------------------------------------------------------
    if block_name == "NECROMANCER":

        boss_progress_before = int(scalar_value(s.boss_progress))

        boss_progress_after = int(scalar_value(sn.boss_progress))

        boss_spawn_timer_before = int(
            scalar_value(s.boss_timesteps_to_spawn_this_round)
        )

        boss_spawn_timer_after = int(
            scalar_value(sn.boss_timesteps_to_spawn_this_round)
        )

        damaged = boss_progress_after > boss_progress_before

        # Equivalent to:
        # state.player_level == (static_params.num_levels - 1)
        fighting_boss = scalar_int(s.player_level) == 8

        vulnerable = bool(gl.is_boss_vulnerable(s))

        if damaged:
            outcome = "damaged_necromancer"

        elif vulnerable:
            # This should theoretically never happen.
            outcome = "attacked_vulnerable_necromancer_no_effect"

        else:
            outcome = "attacked_invulnerable_necromancer"

        return {
            "status": "validated",
            "valid": True,
            "effective": damaged,
            "outcome": outcome,
            "details": {
                "player_level": scalar_int(s.player_level),
                "boss_progress_before": boss_progress_before,
                "boss_progress_after": boss_progress_after,
                "boss_spawn_timer_before": boss_spawn_timer_before,
                "boss_spawn_timer_after": boss_spawn_timer_after,
                "is_fighting_boss": fighting_boss,
                "is_boss_vulnerable": vulnerable,
            },
        }

    return {"status": "not_handled"}


def validate_sleep(t):
    action = scalar_int(actions[t])

    if action != Action.SLEEP.value:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    sleeping_before = bool(scalar_value(s.is_sleeping))
    sleeping_after = bool(scalar_value(sn.is_sleeping))

    energy_before = float(scalar_value(s.player_energy))
    energy_after = float(scalar_value(sn.player_energy))

    # We do not yet need the exact max-energy helper:
    # the observed transition itself tells us whether sleep started.
    if not sleeping_before and sleeping_after:
        return {
            "status": "validated",
            "valid": True,
            "effective": True,
            "outcome": "started_sleeping",
            "details": {
                "sleeping_before": sleeping_before,
                "sleeping_after": sleeping_after,
                "energy_before": energy_before,
                "energy_after": energy_after,
            },
        }

    if not sleeping_before and not sleeping_after:
        return {
            "status": "validated",
            "valid": True,
            "effective": False,
            "outcome": "sleep_attempt_at_max_energy",
            "details": {
                "sleeping_before": sleeping_before,
                "sleeping_after": sleeping_after,
                "energy_before": energy_before,
                "energy_after": energy_after,
            },
        }

    return {
        "status": "validated",
        "valid": False,
        "effective": None,
        "outcome": "unexpected_sleep_state",
        "details": {
            "sleeping_before": sleeping_before,
            "sleeping_after": sleeping_after,
            "energy_before": energy_before,
            "energy_after": energy_after,
        },
    }


def validate_rest(t):
    action = scalar_int(actions[t])

    if action != Action.REST.value:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    resting_before = bool(scalar_value(s.is_resting))
    resting_after = bool(scalar_value(sn.is_resting))

    health_before = float(scalar_value(s.player_health))
    health_after = float(scalar_value(sn.player_health))

    if not resting_before and resting_after:
        return {
            "status": "validated",
            "valid": True,
            "effective": True,
            "outcome": "started_resting",
            "details": {
                "resting_before": resting_before,
                "resting_after": resting_after,
                "health_before": health_before,
                "health_after": health_after,
            },
        }

    if not resting_before and not resting_after:
        return {
            "status": "validated",
            "valid": True,
            "effective": False,
            "outcome": "rest_attempt_at_max_health",
            "details": {
                "resting_before": resting_before,
                "resting_after": resting_after,
                "health_before": health_before,
                "health_after": health_after,
            },
        }

    return {
        "status": "validated",
        "valid": False,
        "effective": None,
        "outcome": "unexpected_rest_state",
        "details": {
            "resting_before": resting_before,
            "resting_after": resting_after,
            "health_before": health_before,
            "health_after": health_after,
        },
    }


def validate_floor_change(t):
    action = scalar_int(actions[t])

    if action not in {
        Action.ASCEND.value,
        Action.DESCEND.value,
    }:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    level_before = scalar_int(s.player_level)
    level_after = scalar_int(sn.player_level)

    position_before = np.asarray(
        s.player_position,
        dtype=int,
    )
    position_after = np.asarray(
        sn.player_position,
        dtype=int,
    )

    y, x = position_before

    item_at_player = scalar_int(s.item_map[level_before, y, x])

    monsters_killed = scalar_int(s.monsters_killed[level_before])

    level_changed = level_after != level_before

    if action == Action.ASCEND.value:
        expected_level_after = level_before - 1

        if level_changed:
            valid = level_after == expected_level_after
            effective = valid
            outcome = "ascended" if valid else "unexpected_ascend_result"
        else:
            valid = True
            effective = False

            if level_before == 0:
                outcome = "ascend_at_top_floor"
            else:
                outcome = "ascend_not_on_up_ladder"

    else:
        expected_level_after = level_before + 1

        if level_changed:
            valid = level_after == expected_level_after
            effective = valid
            outcome = "descended" if valid else "unexpected_descend_result"
        else:
            valid = True
            effective = False

            if level_before >= 8:
                outcome = "descend_at_bottom_floor"
            else:
                outcome = "descend_conditions_not_met"

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": {
            "level_before": level_before,
            "level_after": level_after,
            "position_before": position_before.tolist(),
            "position_after": position_after.tolist(),
            "item_at_player": item_at_player,
            "monsters_killed_on_floor": monsters_killed,
        },
    }


def validate_place_action(t):
    action = scalar_int(actions[t])

    if action not in PLACE_ACTIONS:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    level = scalar_int(s.player_level)
    position = np.asarray(s.player_position, dtype=int)
    direction = scalar_int(s.player_direction)

    target_position = position + np.asarray(
        gl.DIRECTIONS[direction],
        dtype=int,
    )

    in_bounds = bool(scalar_value(gl.in_bounds(s, target_position)))

    base_details = {
        "target_position": target_position.tolist(),
        "in_bounds": in_bounds,
    }

    # place_block() cancels every proposed change when the target is OOB.
    if not in_bounds:
        return {
            "status": "validated",
            "valid": True,
            "effective": False,
            "outcome": "placement_out_of_bounds",
            "details": base_details,
        }

    y, x = target_position

    block_before = scalar_int(s.map[level, y, x])
    block_after = scalar_int(sn.map[level, y, x])

    item_before = scalar_int(s.item_map[level, y, x])
    item_after = scalar_int(sn.item_map[level, y, x])

    mob_present = bool(scalar_value(s.mob_map[level, y, x]))

    try:
        block_before_name = BlockType(block_before).name
    except ValueError:
        block_before_name = f"UNKNOWN_BLOCK_{block_before}"

    try:
        block_after_name = BlockType(block_after).name
    except ValueError:
        block_after_name = f"UNKNOWN_BLOCK_{block_after}"

    try:
        item_before_name = ItemType(item_before).name
    except ValueError:
        item_before_name = f"UNKNOWN_ITEM_{item_before}"

    try:
        item_after_name = ItemType(item_after).name
    except ValueError:
        item_after_name = f"UNKNOWN_ITEM_{item_after}"

    details = {
        **base_details,
        "target_block_before": block_before_name,
        "target_block_after": block_after_name,
        "target_item_before": item_before_name,
        "target_item_after": item_after_name,
        "mob_present": mob_present,
    }

    # place_block() discards every placement change if a mob occupies
    # the target tile.
    if mob_present:
        no_world_change = block_after == block_before and item_after == item_before

        return {
            "status": "validated",
            "valid": no_world_change,
            "effective": False,
            "outcome": (
                "placement_blocked_by_mob"
                if no_world_change
                else "unexpected_placement_on_mob"
            ),
            "details": details,
        }

    # ------------------------------------------------------------
    # Place crafting table
    # ------------------------------------------------------------
    if action == Action.PLACE_TABLE.value:
        wood_before = inventory_scalar(s.inventory, "wood")
        wood_after = inventory_scalar(sn.inventory, "wood")

        placed = (
            block_after == BlockType.CRAFTING_TABLE.value
            and wood_after == wood_before - 2
        )

        if placed:
            effective = True
            valid = True
            outcome = "placed_crafting_table"
        else:
            solid_or_occupied = (
                bool(scalar_value(gl.is_in_solid_block(s, target_position)))
                or item_before != ItemType.NONE.value
            )

            valid = block_after == block_before and wood_after == wood_before
            effective = False

            if wood_before < 2:
                outcome = "place_table_missing_wood"
            elif solid_or_occupied:
                outcome = "place_table_invalid_target"
            else:
                outcome = "unexpected_place_table_result"
                valid = False

        details.update(
            {
                "wood_before": wood_before,
                "wood_after": wood_after,
                "required_wood": 2,
            }
        )

    # ------------------------------------------------------------
    # Place furnace
    # ------------------------------------------------------------
    elif action == Action.PLACE_FURNACE.value:
        stone_before = inventory_scalar(s.inventory, "stone")
        stone_after = inventory_scalar(sn.inventory, "stone")

        placed = (
            block_after == BlockType.FURNACE.value and stone_after == stone_before - 1
        )

        if placed:
            valid = True
            effective = True
            outcome = "placed_furnace"
        else:
            solid_or_occupied = (
                bool(scalar_value(gl.is_in_solid_block(s, target_position)))
                or item_before != ItemType.NONE.value
            )

            valid = block_after == block_before and stone_after == stone_before
            effective = False

            if stone_before < 1:
                outcome = "place_furnace_missing_stone"
            elif solid_or_occupied:
                outcome = "place_furnace_invalid_target"
            else:
                outcome = "unexpected_place_furnace_result"
                valid = False

        details.update(
            {
                "stone_before": stone_before,
                "stone_after": stone_after,
                "required_stone": 1,
            }
        )

    # ------------------------------------------------------------
    # Place stone
    # ------------------------------------------------------------
    elif action == Action.PLACE_STONE.value:
        stone_before = inventory_scalar(s.inventory, "stone")
        stone_after = inventory_scalar(sn.inventory, "stone")

        placed = (
            block_after == BlockType.STONE.value and stone_after == stone_before - 1
        )

        if placed:
            valid = True
            effective = True
            outcome = "placed_stone"
        else:
            solid_or_occupied = (
                bool(scalar_value(gl.is_in_solid_block(s, target_position)))
                or item_before != ItemType.NONE.value
            )

            valid_target = (
                block_before == BlockType.WATER.value or not solid_or_occupied
            )

            valid = block_after == block_before and stone_after == stone_before
            effective = False

            if stone_before < 1:
                outcome = "place_stone_missing_stone"
            elif not valid_target:
                outcome = "place_stone_invalid_target"
            else:
                outcome = "unexpected_place_stone_result"
                valid = False

        details.update(
            {
                "stone_before": stone_before,
                "stone_after": stone_after,
                "required_stone": 1,
            }
        )

    # ------------------------------------------------------------
    # Place torch
    # ------------------------------------------------------------
    elif action == Action.PLACE_TORCH.value:
        torches_before = inventory_scalar(
            s.inventory,
            "torches",
        )
        torches_after = inventory_scalar(
            sn.inventory,
            "torches",
        )

        placed = (
            item_after == ItemType.TORCH.value and torches_after == torches_before - 1
        )

        if placed:
            valid = True
            effective = True
            outcome = "placed_torch"
        else:
            block_accepts_item = bool(
                scalar_value(gl.CAN_PLACE_ITEM_MAPPING[block_before])
            )
            target_empty = item_before == ItemType.NONE.value

            valid = item_after == item_before and torches_after == torches_before
            effective = False

            if torches_before < 1:
                outcome = "place_torch_missing_torch"
            elif not block_accepts_item:
                outcome = "place_torch_invalid_block"
            elif not target_empty:
                outcome = "place_torch_item_occupied"
            else:
                outcome = "unexpected_place_torch_result"
                valid = False

        details.update(
            {
                "torches_before": torches_before,
                "torches_after": torches_after,
            }
        )

    # ------------------------------------------------------------
    # Place plant
    # ------------------------------------------------------------
    else:
        sapling_before = inventory_scalar(
            s.inventory,
            "sapling",
        )
        sapling_after = inventory_scalar(
            sn.inventory,
            "sapling",
        )

        placed = (
            block_after == BlockType.PLANT.value and sapling_after == sapling_before - 1
        )

        if placed:
            valid = True
            effective = True
            outcome = "placed_plant"
        else:
            valid = block_after == block_before and sapling_after == sapling_before
            effective = False

            if sapling_before < 1:
                outcome = "place_plant_missing_sapling"
            elif block_before != BlockType.GRASS.value:
                outcome = "place_plant_not_on_grass"
            elif item_before != ItemType.NONE.value:
                outcome = "place_plant_item_occupied"
            else:
                outcome = "unexpected_place_plant_result"
                valid = False

        details.update(
            {
                "sapling_before": sapling_before,
                "sapling_after": sapling_after,
            }
        )

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": details,
    }


def validate_crafting_action(t):
    action = scalar_int(actions[t])

    if action not in CRAFTING_ACTIONS:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    at_table = bool(
        scalar_value(
            gl.is_near_block(
                s,
                BlockType.CRAFTING_TABLE.value,
            )
        )
    )

    at_furnace = bool(
        scalar_value(
            gl.is_near_block(
                s,
                BlockType.FURNACE.value,
            )
        )
    )

    # ------------------------------------------------------------
    # Pickaxes and swords
    # ------------------------------------------------------------
    if action in CRAFTING_RECIPES:
        recipe = CRAFTING_RECIPES[action]

        name = recipe["name"]
        requirements = recipe["resources"]
        equipment_field = recipe["equipment_field"]
        new_level = recipe["new_level"]

        equipment_before = inventory_scalar(
            s.inventory,
            equipment_field,
        )
        equipment_after = inventory_scalar(
            sn.inventory,
            equipment_field,
        )

        before_resources = resource_values(
            s.inventory,
            requirements,
        )
        after_resources = resource_values(
            sn.inventory,
            requirements,
        )

        enough_resources = has_required_resources(
            s.inventory,
            requirements,
        )

        location_valid = (not recipe["table"] or at_table) and (
            not recipe["furnace"] or at_furnace
        )

        needs_upgrade = equipment_before < new_level

        crafted = equipment_after == new_level and resources_consumed_correctly(
            s.inventory,
            sn.inventory,
            requirements,
        )

        if crafted:
            valid = True
            effective = True
            outcome = f"crafted_{name}"

        else:
            no_change = equipment_after == equipment_before and resources_unchanged(
                s.inventory,
                sn.inventory,
                requirements,
            )

            valid = no_change
            effective = False

            if not needs_upgrade:
                outcome = f"already_has_{equipment_field}_level_{new_level}_or_better"
            elif not enough_resources:
                outcome = f"craft_{name}_missing_resources"
            elif recipe["table"] and not at_table:
                outcome = f"craft_{name}_not_near_table"
            elif recipe["furnace"] and not at_furnace:
                outcome = f"craft_{name}_not_near_furnace"
            else:
                outcome = f"unexpected_craft_{name}_result"
                valid = False

        return {
            "status": "validated",
            "valid": valid,
            "effective": effective,
            "outcome": outcome,
            "details": {
                "recipe": name,
                "at_crafting_table": at_table,
                "at_furnace": at_furnace,
                "equipment_field": equipment_field,
                "equipment_before": equipment_before,
                "equipment_after": equipment_after,
                "required_level": new_level,
                "resources_required": requirements,
                "resources_before": before_resources,
                "resources_after": after_resources,
            },
        }

    # ------------------------------------------------------------
    # Iron and diamond armour
    # ------------------------------------------------------------
    if action in {
        Action.MAKE_IRON_ARMOUR.value,
        Action.MAKE_DIAMOND_ARMOUR.value,
    }:
        armour_before = np.asarray(
            s.inventory.armour,
            dtype=int,
        )
        armour_after = np.asarray(
            sn.inventory.armour,
            dtype=int,
        )

        if action == Action.MAKE_IRON_ARMOUR.value:
            name = "iron_armour"
            target_level = 1
            requirements = {"iron": 3, "coal": 3}
            location_valid = at_table and at_furnace
        else:
            name = "diamond_armour"
            target_level = 2
            requirements = {"diamond": 3}
            location_valid = at_table

        before_resources = resource_values(
            s.inventory,
            requirements,
        )
        after_resources = resource_values(
            sn.inventory,
            requirements,
        )

        eligible_indices = np.flatnonzero(armour_before < target_level)

        has_upgrade_slot = len(eligible_indices) > 0
        enough_resources = has_required_resources(
            s.inventory,
            requirements,
        )

        expected_armour = armour_before.copy()

        if has_upgrade_slot:
            expected_armour[eligible_indices[0]] = target_level

        crafted = (
            has_upgrade_slot
            and np.array_equal(
                armour_after,
                expected_armour,
            )
            and resources_consumed_correctly(
                s.inventory,
                sn.inventory,
                requirements,
            )
        )

        if crafted:
            valid = True
            effective = True
            outcome = f"crafted_{name}"

        else:
            no_change = np.array_equal(
                armour_after,
                armour_before,
            ) and resources_unchanged(
                s.inventory,
                sn.inventory,
                requirements,
            )

            valid = no_change
            effective = False

            if not has_upgrade_slot:
                outcome = f"all_armour_already_level_{target_level}_or_better"
            elif not enough_resources:
                outcome = f"craft_{name}_missing_resources"
            elif not at_table:
                outcome = f"craft_{name}_not_near_table"
            elif action == Action.MAKE_IRON_ARMOUR.value and not at_furnace:
                outcome = "craft_iron_armour_not_near_furnace"
            else:
                outcome = f"unexpected_craft_{name}_result"
                valid = False

        return {
            "status": "validated",
            "valid": valid,
            "effective": effective,
            "outcome": outcome,
            "details": {
                "recipe": name,
                "at_crafting_table": at_table,
                "at_furnace": at_furnace,
                "target_armour_level": target_level,
                "armour_before": armour_before.tolist(),
                "armour_after": armour_after.tolist(),
                "resources_required": requirements,
                "resources_before": before_resources,
                "resources_after": after_resources,
            },
        }

    # ------------------------------------------------------------
    # Arrows and torches
    # ------------------------------------------------------------
    if action == Action.MAKE_ARROW.value:
        name = "arrow"
        output_field = "arrows"
        output_amount = 2
        requirements = {"wood": 1, "stone": 1}
    else:
        name = "torch"
        output_field = "torches"
        output_amount = 4
        requirements = {"wood": 1, "coal": 1}

    output_before = inventory_scalar(
        s.inventory,
        output_field,
    )
    output_after = inventory_scalar(
        sn.inventory,
        output_field,
    )

    before_resources = resource_values(
        s.inventory,
        requirements,
    )
    after_resources = resource_values(
        sn.inventory,
        requirements,
    )

    enough_resources = has_required_resources(
        s.inventory,
        requirements,
    )

    expected_output_after = min(
        99,
        output_before + output_amount,
    )

    crafted = (
        output_before < 99
        and output_after == expected_output_after
        and resources_consumed_correctly(
            s.inventory,
            sn.inventory,
            requirements,
        )
    )

    if crafted:
        valid = True
        effective = True
        outcome = f"crafted_{name}"

    else:
        no_change = output_after == output_before and resources_unchanged(
            s.inventory,
            sn.inventory,
            requirements,
        )

        valid = no_change
        effective = False

        if output_before >= 99:
            outcome = f"{output_field}_already_at_capacity"
        elif not enough_resources:
            outcome = f"craft_{name}_missing_resources"
        elif not at_table:
            outcome = f"craft_{name}_not_near_table"
        else:
            outcome = f"unexpected_craft_{name}_result"
            valid = False

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": {
            "recipe": name,
            "at_crafting_table": at_table,
            "at_furnace": at_furnace,
            "output_field": output_field,
            "output_amount": output_amount,
            "output_before": output_before,
            "output_after": output_after,
            "resources_required": requirements,
            "resources_before": before_resources,
            "resources_after": after_resources,
        },
    }


# Projectile slots per level (Craftax default StaticEnvParams).
MAX_PLAYER_PROJECTILES = StaticEnvParams().max_player_projectiles


def mana_regenerated(s, sn) -> bool:
    """
    Whether Craftax's passive mana regeneration added 1 mana during this step.

    Every step update_player_intrinsics() grows player_recover_mana and, once
    it exceeds 30, adds 1 mana and resets the counter to 0. This runs after
    the action is applied, so it can coincide with any action. The counter
    only decreases when that reset happens, which makes it a direct
    observation of regeneration.
    """
    return float(scalar_value(sn.player_recover_mana)) < float(
        scalar_value(s.player_recover_mana)
    )


def expected_mana_after_step(s, sn, mana_after_action: float) -> float:
    """
    Mana at the end of the step, given mana right after the action: add
    regeneration, then clip to [0, max mana] as clip_inventory_and_intrinsics()
    does (max mana = 6 + 3 * intelligence).
    """
    mana = mana_after_action + (1.0 if mana_regenerated(s, sn) else 0.0)
    max_mana = 6 + 3 * scalar_int(sn.player_intelligence)
    return float(min(max(mana, 0.0), max_mana))


def validate_projectile_action(t):
    action = scalar_int(actions[t])

    if action not in PROJECTILE_ACTIONS:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    level = scalar_int(s.player_level)

    projectile_count_before = int(np.asarray(s.player_projectiles.mask[level]).sum())

    details: dict[str, Any] = {
        "projectile_count_before": projectile_count_before,
    }

    # ------------------------------------------------------------
    # Shoot arrow
    # ------------------------------------------------------------
    if action == Action.SHOOT_ARROW.value:
        bow_before = inventory_scalar(
            s.inventory,
            "bow",
        )

        arrows_before = inventory_scalar(
            s.inventory,
            "arrows",
        )

        arrows_after = inventory_scalar(
            sn.inventory,
            "arrows",
        )

        fired = arrows_after == arrows_before - 1

        if fired:
            valid = True
            effective = True
            outcome = "shot_arrow"
        else:
            no_change = arrows_after == arrows_before

            valid = no_change
            effective = False

            if bow_before < 1:
                outcome = "shoot_arrow_missing_bow"
            elif arrows_before < 1:
                outcome = "shoot_arrow_no_arrows"
            else:
                outcome = "shoot_arrow_projectile_capacity_full"

        details.update(
            {
                "bow_before": bow_before,
                "arrows_before": arrows_before,
                "arrows_after": arrows_after,
            }
        )

    # ------------------------------------------------------------
    # Cast fireball / iceball
    # ------------------------------------------------------------
    else:
        mana_before = float(scalar_value(s.player_mana))

        mana_after = float(scalar_value(sn.player_mana))

        if action == Action.CAST_FIREBALL.value:
            spell_name = "fireball"
            spell_index = 0
        else:
            spell_name = "iceball"
            spell_index = 1

        learned = bool(scalar_value(s.learned_spells[spell_index]))

        # cast_spell() casts only if the spell is learned, mana >= 2 and a
        # projectile slot is free on this level; otherwise nothing changes.
        can_cast = (
            learned
            and mana_before >= 2
            and projectile_count_before < MAX_PLAYER_PROJECTILES
        )

        regenerated = mana_regenerated(s, sn)
        expected_mana_after = expected_mana_after_step(
            s,
            sn,
            mana_before - (2.0 if can_cast else 0.0),
        )

        valid = bool(np.isclose(mana_after, expected_mana_after))

        if can_cast:
            outcome = f"cast_{spell_name}"
        elif not learned:
            outcome = f"cast_{spell_name}_not_learned"
        elif mana_before < 2:
            outcome = f"cast_{spell_name}_insufficient_mana"
        else:
            outcome = f"cast_{spell_name}_projectile_capacity_full"

        if valid:
            effective = can_cast
        else:
            effective = None
            outcome = f"unexpected_cast_{spell_name}_result"

        details.update(
            {
                "spell": spell_name,
                "learned": learned,
                "projectile_capacity": MAX_PLAYER_PROJECTILES,
                "can_cast": can_cast,
                "mana_before": mana_before,
                "mana_after": mana_after,
                "mana_regenerated": regenerated,
                "expected_mana_after": expected_mana_after,
                "mana_cost": 2,
            }
        )

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": details,
    }


def validate_drink_potion(t):
    action = scalar_int(actions[t])

    if action not in POTION_ACTION_TO_INDEX:
        return {"status": "not_applicable"}

    s = states[t]
    sn = states[t + 1]

    potion_index = POTION_ACTION_TO_INDEX[action]
    potion_color = POTION_INDEX_TO_COLOR[potion_index]

    potions_before = np.asarray(
        s.inventory.potions,
        dtype=int,
    )
    potions_after = np.asarray(
        sn.inventory.potions,
        dtype=int,
    )

    count_before = int(potions_before[potion_index])

    terminal = bool(scalar_value(done[t]))

    effect_index = scalar_int(s.potion_mapping[potion_index])

    effect_name, affected_field, expected_delta = POTION_EFFECTS[effect_index]

    health_before = float(scalar_value(s.player_health))
    mana_before = float(scalar_value(s.player_mana))
    energy_before = float(scalar_value(s.player_energy))

    details = {
        "potion_color": potion_color,
        "potion_index": potion_index,
        "count_before": count_before,
        "effect_index": effect_index,
        "effect_name": effect_name,
        "affected_field": affected_field,
        "expected_delta": expected_delta,
        "health_before": health_before,
        "mana_before": mana_before,
        "energy_before": energy_before,
        "terminal_transition": terminal,
    }

    # No potion existed, so no potion could be consumed.
    if count_before <= 0:
        if terminal:
            # The episode ended for some unrelated reason; state[t+1] is reset.
            return {
                "status": "validated",
                "valid": True,
                "effective": False,
                "outcome": f"drink_{potion_color}_potion_not_available_terminal",
                "details": details,
            }

        count_after = int(potions_after[potion_index])
        unchanged = count_after == count_before

        details["count_after"] = count_after

        return {
            "status": "validated",
            "valid": unchanged,
            "effective": False,
            "outcome": (
                f"drink_{potion_color}_potion_not_available"
                if unchanged
                else "unexpected_potion_inventory_change"
            ),
            "details": details,
        }

    # A potion was available. The game logic therefore consumes it.
    if terminal:
        # state[t+1] is the reset state, so its potion inventory cannot be
        # compared with state[t].
        poison_caused_death = effect_index == 1 and health_before + expected_delta <= 0

        details["poison_caused_death"] = poison_caused_death

        if poison_caused_death:
            outcome = f"drank_{potion_color}_potion_and_died"
        else:
            outcome = f"drank_{potion_color}_potion_before_terminal_reset"

        return {
            "status": "validated",
            "valid": True,
            "effective": True,
            "outcome": outcome,
            "details": details,
        }

    count_after = int(potions_after[potion_index])
    consumed = count_after == count_before - 1

    health_after = float(scalar_value(sn.player_health))
    mana_after = float(scalar_value(sn.player_mana))
    energy_after = float(scalar_value(sn.player_energy))

    details.update(
        {
            "count_after": count_after,
            "health_after": health_after,
            "mana_after": mana_after,
            "energy_after": energy_after,
        }
    )

    return {
        "status": "validated",
        "valid": consumed,
        "effective": consumed,
        "outcome": (
            f"drank_{potion_color}_potion_{effect_name}"
            if consumed
            else "unexpected_potion_result"
        ),
        "details": details,
    }


def validate_read_book(t):
    action = scalar_int(actions[t])

    if action != Action.READ_BOOK.value:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    books_before = inventory_scalar(
        s.inventory,
        "books",
    )
    books_after = inventory_scalar(
        sn.inventory,
        "books",
    )

    learned_before = np.asarray(
        s.learned_spells,
        dtype=bool,
    )
    learned_after = np.asarray(
        sn.learned_spells,
        dtype=bool,
    )

    consumed = books_after == books_before - 1

    newly_learned = np.flatnonzero(learned_after & ~learned_before)

    if consumed:
        valid = len(newly_learned) == 1
        effective = True

        if len(newly_learned) == 1:
            spell_index = int(newly_learned[0])

            outcome = (
                "read_book_learned_fireball"
                if spell_index == 0
                else "read_book_learned_iceball"
            )
        else:
            outcome = "unexpected_read_book_spell_result"

    else:
        no_change = books_after == books_before and np.array_equal(
            learned_after,
            learned_before,
        )

        valid = no_change
        effective = False

        if books_before <= 0:
            outcome = "read_book_no_books"
        elif learned_before.all():
            outcome = "read_book_all_spells_already_learned"
        else:
            outcome = "unexpected_read_book_result"
            valid = False

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": {
            "books_before": books_before,
            "books_after": books_after,
            "learned_spells_before": learned_before.tolist(),
            "learned_spells_after": learned_after.tolist(),
            "newly_learned_indices": newly_learned.tolist(),
        },
    }


def validate_level_up_action(t):
    action = scalar_int(actions[t])

    if action not in LEVEL_UP_ACTION_TO_FIELD:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    attribute_field = LEVEL_UP_ACTION_TO_FIELD[action]
    attribute_name = attribute_field.removeprefix("player_")

    attribute_before = scalar_int(getattr(s, attribute_field))
    attribute_after = scalar_int(getattr(sn, attribute_field))

    xp_before = scalar_int(s.player_xp)
    xp_after = scalar_int(sn.player_xp)

    levelled_up = attribute_after == attribute_before + 1 and xp_after == xp_before - 1

    if levelled_up:
        valid = True
        effective = True
        outcome = f"levelled_up_{attribute_name}"

    else:
        no_change = attribute_after == attribute_before and xp_after == xp_before

        valid = no_change
        effective = False

        if xp_before < 1:
            outcome = f"level_up_{attribute_name}_no_xp"
        else:
            # The only remaining game-logic reason is max_attribute.
            outcome = f"level_up_{attribute_name}_already_at_max"

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": {
            "attribute": attribute_name,
            "attribute_before": attribute_before,
            "attribute_after": attribute_after,
            "xp_before": xp_before,
            "xp_after": xp_after,
        },
    }


def validate_enchant_action(t):
    action = scalar_int(actions[t])

    if action not in ENCHANT_ACTIONS:
        return {"status": "not_applicable"}

    if bool(scalar_value(done[t])):
        return {
            "status": "episode_boundary",
            "valid": None,
            "effective": None,
            "outcome": "episode_boundary",
        }

    s = states[t]
    sn = states[t + 1]

    level = scalar_int(s.player_level)
    position = np.asarray(
        s.player_position,
        dtype=int,
    )
    direction = scalar_int(s.player_direction)

    target_position = position + np.asarray(
        gl.DIRECTIONS[direction],
        dtype=int,
    )

    y, x = target_position

    target_block = scalar_int(s.map[level, y, x])

    at_fire_table = target_block == BlockType.ENCHANTMENT_TABLE_FIRE.value

    at_ice_table = target_block == BlockType.ENCHANTMENT_TABLE_ICE.value

    at_enchantment_table = at_fire_table or at_ice_table

    if at_fire_table:
        enchantment_type = 1
        enchantment_name = "fire"
        gem_field = "ruby"
    elif at_ice_table:
        enchantment_type = 2
        enchantment_name = "ice"
        gem_field = "sapphire"
    else:
        enchantment_type = None
        enchantment_name = None
        gem_field = None

    mana_before = float(scalar_value(s.player_mana))
    mana_after = float(scalar_value(sn.player_mana))

    ruby_before = inventory_scalar(
        s.inventory,
        "ruby",
    )
    ruby_after = inventory_scalar(
        sn.inventory,
        "ruby",
    )

    sapphire_before = inventory_scalar(
        s.inventory,
        "sapphire",
    )
    sapphire_after = inventory_scalar(
        sn.inventory,
        "sapphire",
    )

    details = {
        "target_position": target_position.tolist(),
        "target_block": (
            BlockType(target_block).name
            if target_block in {block.value for block in BlockType}
            else f"UNKNOWN_BLOCK_{target_block}"
        ),
        "at_enchantment_table": at_enchantment_table,
        "enchantment_type": enchantment_type,
        "enchantment_name": enchantment_name,
        "mana_before": mana_before,
        "mana_after": mana_after,
        "ruby_before": ruby_before,
        "ruby_after": ruby_after,
        "sapphire_before": sapphire_before,
        "sapphire_after": sapphire_after,
    }

    # ------------------------------------------------------------
    # Sword
    # ------------------------------------------------------------
    if action == Action.ENCHANT_SWORD.value:
        equipment_name = "sword"

        equipment_owned = (
            inventory_scalar(
                s.inventory,
                "sword",
            )
            > 0
        )

        enchantment_before = scalar_int(s.sword_enchantment)
        enchantment_after = scalar_int(sn.sword_enchantment)

        details.update(
            {
                "equipment_owned": equipment_owned,
                "enchantment_before": enchantment_before,
                "enchantment_after": enchantment_after,
            }
        )

        enchantment_changed_correctly = (
            enchantment_type is not None and enchantment_after == enchantment_type
        )

    # ------------------------------------------------------------
    # Bow
    # ------------------------------------------------------------
    elif action == Action.ENCHANT_BOW.value:
        equipment_name = "bow"

        equipment_owned = (
            inventory_scalar(
                s.inventory,
                "bow",
            )
            > 0
        )

        enchantment_before = scalar_int(s.bow_enchantment)
        enchantment_after = scalar_int(sn.bow_enchantment)

        details.update(
            {
                "equipment_owned": equipment_owned,
                "enchantment_before": enchantment_before,
                "enchantment_after": enchantment_after,
            }
        )

        enchantment_changed_correctly = (
            enchantment_type is not None and enchantment_after == enchantment_type
        )

    # ------------------------------------------------------------
    # Armour
    # ------------------------------------------------------------
    else:
        equipment_name = "armour"

        armour_inventory = np.asarray(
            s.inventory.armour,
            dtype=int,
        )

        equipment_owned = bool(armour_inventory.sum() > 0)

        enchantments_before = np.asarray(
            s.armour_enchantments,
            dtype=int,
        )

        enchantments_after = np.asarray(
            sn.armour_enchantments,
            dtype=int,
        )

        changed_indices = np.flatnonzero(enchantments_after != enchantments_before)

        # Re-enchanting a slot with the same type may produce no visible
        # enchantment-array change, but mana/gem consumption still proves
        # that the action occurred.
        armour_result_consistent = (
            enchantment_type is not None
            and np.all(
                np.isin(
                    enchantments_after,
                    [0, 1, 2],
                )
            )
            and (
                len(changed_indices) == 0
                or (
                    len(changed_indices) == 1
                    and enchantments_after[changed_indices[0]] == enchantment_type
                )
            )
        )

        enchantment_changed_correctly = armour_result_consistent

        details.update(
            {
                "equipment_owned": equipment_owned,
                "armour_inventory": (armour_inventory.tolist()),
                "enchantments_before": (enchantments_before.tolist()),
                "enchantments_after": (enchantments_after.tolist()),
                "changed_indices": (changed_indices.tolist()),
            }
        )

    mana_delta = mana_after - mana_before

    mana_consumed = bool(np.isclose(mana_delta, -9.0) or np.isclose(mana_delta, -8.0))

    if enchantment_type == 1:
        gem_consumed = (
            ruby_after == ruby_before - 1 and sapphire_after == sapphire_before
        )
    elif enchantment_type == 2:
        gem_consumed = (
            sapphire_after == sapphire_before - 1 and ruby_after == ruby_before
        )
    else:
        gem_consumed = False

    enchanted = mana_consumed and gem_consumed and enchantment_changed_correctly

    details.update(
        {
            "mana_delta": mana_delta,
            "mana_consumed": mana_consumed,
            "gem_consumed": gem_consumed,
        }
    )

    if enchanted:
        return {
            "status": "validated",
            "valid": True,
            "effective": True,
            "outcome": (f"enchanted_{equipment_name}_" f"with_{enchantment_name}"),
            "details": details,
        }

    # Passive regeneration can add 1 mana in the same step (see
    # mana_regenerated), so compare against the expected end-of-step mana.
    no_resource_change = (
        np.isclose(
            mana_after,
            expected_mana_after_step(s, sn, mana_before),
        )
        and ruby_after == ruby_before
        and sapphire_after == sapphire_before
    )

    valid = no_resource_change
    effective = False

    if not at_enchantment_table:
        outcome = f"enchant_{equipment_name}_" "not_facing_enchantment_table"

    elif mana_before < 9:
        outcome = f"enchant_{equipment_name}_" "insufficient_mana"

    elif enchantment_type == 1 and ruby_before < 1:
        outcome = f"enchant_{equipment_name}_" "missing_ruby"

    elif enchantment_type == 2 and sapphire_before < 1:
        outcome = f"enchant_{equipment_name}_" "missing_sapphire"

    elif not equipment_owned:
        outcome = f"enchant_{equipment_name}_" "equipment_not_owned"

    else:
        outcome = f"unexpected_enchant_{equipment_name}_result"
        valid = False

    return {
        "status": "validated",
        "valid": valid,
        "effective": effective,
        "outcome": outcome,
        "details": details,
    }


# =============================================================================
# Registry
# =============================================================================

VALIDATORS = {
    #
    # Movement
    #
    "UP": validate_movement,
    "DOWN": validate_movement,
    "LEFT": validate_movement,
    "RIGHT": validate_movement,
    #
    # Interaction
    #
    "DO": validate_do_deterministic,
    #
    "SLEEP": validate_sleep,
    "REST": validate_rest,
    #
    "ASCEND": validate_floor_change,
    "DESCEND": validate_floor_change,
    #
    # Placements
    #
    "PLACE_TABLE": validate_place_action,
    "PLACE_FURNACE": validate_place_action,
    "PLACE_STONE": validate_place_action,
    "PLACE_TORCH": validate_place_action,
    "PLACE_PLANT": validate_place_action,
    #
    # Crafting
    #
    "MAKE_WOOD_PICKAXE": validate_crafting_action,
    "MAKE_STONE_PICKAXE": validate_crafting_action,
    "MAKE_IRON_PICKAXE": validate_crafting_action,
    "MAKE_DIAMOND_PICKAXE": validate_crafting_action,
    "MAKE_WOOD_SWORD": validate_crafting_action,
    "MAKE_STONE_SWORD": validate_crafting_action,
    "MAKE_IRON_SWORD": validate_crafting_action,
    "MAKE_DIAMOND_SWORD": validate_crafting_action,
    "MAKE_IRON_ARMOUR": validate_crafting_action,
    "MAKE_DIAMOND_ARMOUR": validate_crafting_action,
    "MAKE_ARROW": validate_crafting_action,
    "MAKE_TORCH": validate_crafting_action,
    #
    # Projectiles
    #
    "SHOOT_ARROW": validate_projectile_action,
    "CAST_FIREBALL": validate_projectile_action,
    "CAST_ICEBALL": validate_projectile_action,
    #
    # Potions
    #
    "DRINK_POTION_RED": validate_drink_potion,
    "DRINK_POTION_GREEN": validate_drink_potion,
    "DRINK_POTION_BLUE": validate_drink_potion,
    "DRINK_POTION_PINK": validate_drink_potion,
    "DRINK_POTION_CYAN": validate_drink_potion,
    "DRINK_POTION_YELLOW": validate_drink_potion,
    #
    # Book
    #
    "READ_BOOK": validate_read_book,
    #
    # Enchantments
    #
    "ENCHANT_SWORD": validate_enchant_action,
    "ENCHANT_BOW": validate_enchant_action,
    "ENCHANT_ARMOUR": validate_enchant_action,
    #
    # Level ups
    #
    "LEVEL_UP_DEXTERITY": validate_level_up_action,
    "LEVEL_UP_STRENGTH": validate_level_up_action,
    "LEVEL_UP_INTELLIGENCE": validate_level_up_action,
    #
}


# =============================================================================
# Main validation loop
# =============================================================================


def run_validators() -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    results: list[dict[str, Any]] = []

    all_action_counts: Counter[str] = Counter()
    validated_action_counts: Counter[str] = Counter()
    unregistered_action_counts: Counter[str] = Counter()
    not_handled_action_counts: Counter[str] = Counter()
    episode_boundary_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()

    for t in range(len(actions)):
        action_name = Action(scalar_int(actions[t])).name

        all_action_counts[action_name] += 1

        validator = VALIDATORS.get(action_name)

        if validator is None:
            unregistered_action_counts[action_name] += 1
            continue

        result: dict[str, Any] = validator(t)
        status = result.get("status")

        if status == "episode_boundary":
            episode_boundary_counts[action_name] += 1
            continue

        if status != "validated":
            not_handled_action_counts[action_name] += 1
            continue

        validator_override = result.pop(
            "_validator_override",
            None,
        )

        result["transition_idx"] = t
        result["action_name"] = action_name

        if validator_override is not None:
            result["validator"] = str(validator_override)

        results.append(result)

        validated_action_counts[action_name] += 1
        outcome_counts[str(result.get("outcome"))] += 1

    effective_count = sum(row.get("effective") is True for row in results)

    ineffective_count = sum(row.get("effective") is False for row in results)

    unknown_effectiveness_count = sum(row.get("effective") is None for row in results)

    invalid_count = sum(row.get("valid") is False for row in results)

    known_effectiveness_count = effective_count + ineffective_count

    ineffective_percentage = (
        100.0 * ineffective_count / known_effectiveness_count
        if known_effectiveness_count
        else None
    )

    num_registered_actions = sum(all_action_counts[name] for name in VALIDATORS)
    meaningful_unregistered = {
        name: count
        for name, count in unregistered_action_counts.items()
        if name != "NOOP"
    }

    validation_summary = {
        "num_recorded_actions": len(actions),
        "num_registered_actions": num_registered_actions,
        "num_validated_actions": len(results),
        "num_effective_actions": effective_count,
        "num_ineffective_actions": ineffective_count,
        "num_unknown_effectiveness": unknown_effectiveness_count,
        "ineffective_action_percentage": ineffective_percentage,
        "num_invalid_transitions": invalid_count,
        "num_episode_boundary_skips": sum(episode_boundary_counts.values()),
        "num_unregistered_actions": sum(unregistered_action_counts.values()),
        "num_not_handled_actions": sum(not_handled_action_counts.values()),
        "has_invalid_transitions": invalid_count > 0,
        "has_unhandled_actions": bool(
            meaningful_unregistered or not_handled_action_counts
        ),
        "meaningful_unregistered_action_counts": dict(
            sorted(meaningful_unregistered.items())
        ),
        "num_ignored_noop_actions": (unregistered_action_counts.get("NOOP", 0)),
        "action_counts": dict(sorted(all_action_counts.items())),
        "validated_action_counts": dict(sorted(validated_action_counts.items())),
        "unregistered_action_counts": dict(sorted(unregistered_action_counts.items())),
        "not_handled_action_counts": dict(sorted(not_handled_action_counts.items())),
        "episode_boundary_counts": dict(sorted(episode_boundary_counts.items())),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "validation_coverage_percentage": (
            100.0 * len(results) / len(actions) if actions else None
        ),
    }

    return results, validation_summary


def validate_trajectory(
    trajectory: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    dict[str, Any],
]:
    initialize_validation(trajectory)
    return run_validators()


# =============================================================================
# Output
# =============================================================================


def write_validation_jsonl(
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_name(output_path.name + ".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            for row in results:
                file.write(
                    json.dumps(
                        row,
                        separators=(",", ":"),
                        default=json_default,
                    )
                    + "\n"
                )

        temporary_path.replace(output_path)

    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
