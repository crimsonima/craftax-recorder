# How the validator judges a press

`validation.py` looks at every transition `state[t] --action[t]--> state[t+1]` in a recording and decides whether the action had any effect. The importer runs it for every episode and writes one line per judged action to `validation.jsonl`. To run it again on one processed folder, for example after changing a rule:

```bash
python import_sessions.py --revalidate processed_data/P000/<session>
```

## What a verdict contains

```json
{"status": "validated", "valid": true, "effective": false,
 "outcome": "missing_required_pickaxe",
 "details": {"target_block": "STONE", "required_pickaxe": 1, "pickaxe_level": 0,
             "map_before": 4, "map_after": 4, "resource_field": "stone",
             "resource_before": 0, "resource_after": 0},
 "transition_idx": 22, "action_name": "DO"}
```

| Field | Meaning |
| --- | --- |
| `status` | `validated`, or `episode_boundary` for the last action of an episode, whose stored successor is the next episode's first state |
| `effective` | `true` if the action changed what it can change, `false` if it left no trace, `null` if it cannot be judged |
| `valid` | `false` if the stored transition disagrees with the game's logic; the importer lists these in `issues.jsonl` |
| `outcome` | A name for what happened, for effective and ineffective actions alike |
| `details` | The state values the rule looked at |

No-ops (`NOOP`, including the recorder's automatic steps while the player sleeps or rests) are not judged: doing nothing is their purpose.

## Principles

- **One rule per action.** Each of the 42 actions other than no-op has a registered rule (`VALIDATORS` in `validation.py`), so no action is left to a default.
- **No general "something changed" test.** A rule inspects only the state fields its action can change, plus what it needs to interpret them. If none of the action's outcomes occurred, the action had no effect. A change somewhere else, such as a creature moving, cannot make an action look effective.
- **Deterministic.** No learned component, no sampling and no thresholds: every verdict is a rule over the recorded engine state and Craftax's own logic functions.
- **Explicit about same-step side effects.** Where the engine can change an inspected field within the same step for another reason, the rule says so. Combat is judged from the state before the press with the game's damage functions, because a killed creature's slot can be reused within the same step. Spells and enchantments accept the cost with or without the mana that regenerates on the same step.

## Rule families

| Rule | Actions | Effective when | Typical no-effect outcomes |
| --- | --- | --- | --- |
| `validate_movement` | `UP`, `DOWN`, `LEFT`, `RIGHT` | the player moves, turns, or both (`moved`, `turned_only`, `moved_and_turned`) | `blocked_while_already_facing` |
| `validate_do_deterministic` | `DO` | the target block is replaced and the inventory gains its resource (`mined_<block>`), a creature takes damage (`attacked_mob`, `killed_mob`), water is drunk, a chest opens, a ripe plant is eaten, a sapling drops (`collected_sapling`), the necromancer is damaged | `missing_required_pickaxe`, `water_already_full_no_effect`, `sapling_attempt_no_drop`, `no_effect_<block>` for path, sand, lava and similar, `do_on_known_no_effect_target` for walls, unripe plants and enchantment tables |
| `validate_sleep`, `validate_rest` | `SLEEP`, `REST` | the player starts sleeping or resting | `sleep_attempt_at_max_energy`, `rest_attempt_at_max_health` |
| `validate_floor_change` | `ASCEND`, `DESCEND` | the player changes floor | `descend_conditions_not_met`, `ascend_not_on_up_ladder`, `ascend_at_top_floor` |
| `validate_place_action` | `PLACE_TABLE`, `PLACE_FURNACE`, `PLACE_STONE`, `PLACE_TORCH`, `PLACE_PLANT` | the block appears where the player faces and the item leaves the inventory | `place_<item>_missing_<resource>`, `place_<item>_invalid_target`, `place_torch_invalid_block`, `place_plant_not_on_grass`, `placement_blocked_by_mob` |
| `validate_crafting_action` | the twelve `MAKE_*` actions | the item appears and its ingredients are used up (`crafted_<item>`) | `craft_<item>_missing_resources`, `craft_<item>_not_near_table`, `craft_<item>_not_near_furnace`, `already_has_<tool>_level_<n>_or_better`, `<item>_already_at_capacity` |
| `validate_projectile_action` | `SHOOT_ARROW`, `CAST_FIREBALL`, `CAST_ICEBALL` | a projectile is launched and its arrow or mana is spent | `shoot_arrow_no_arrows`, `shoot_arrow_missing_bow`, `cast_<spell>_insufficient_mana`, `cast_<spell>_not_learned`, `..._projectile_capacity_full` |
| `validate_drink_potion` | the six `DRINK_POTION_*` actions | the potion is used and its effect applies | `drink_<colour>_potion_not_available` |
| `validate_read_book` | `READ_BOOK` | a book is used and a new spell is learned | `read_book_no_books`, `read_book_all_spells_already_learned` |
| `validate_level_up_action` | `LEVEL_UP_DEXTERITY`, `LEVEL_UP_STRENGTH`, `LEVEL_UP_INTELLIGENCE` | the attribute rises and an experience point is spent | `level_up_<attribute>_no_xp`, `level_up_<attribute>_already_at_max` |
| `validate_enchant_action` | `ENCHANT_SWORD`, `ENCHANT_BOW`, `ENCHANT_ARMOUR` | the item is enchanted and the gem and mana are spent | `enchant_<item>_not_facing_enchantment_table`, `enchant_<item>_insufficient_mana`, `enchant_<item>_missing_ruby`, `enchant_<item>_missing_sapphire` |

Outcomes that start with `unexpected_` mean the state changed in a way the rule does not account for. Every transition with `valid: false`, and every action without a rule, is listed in the session's `issues.jsonl` and in `reports/issues.csv`.

## The last step of an episode

Craftax resets automatically when an episode ends, so the state stored after an episode's last action is the first state of the next episode. Most rules return `episode_boundary` for that action instead of comparing against it. A few are still decided from the state before the action, where the game's logic fixes the outcome: the blow that defeats the necromancer, and drinking a potion.

## Blocks checked by hand

The first version of the validator did not list walls, mossy walls, unripe plants and the two enchantment tables as targets for `DO`. All 720 such transitions in the study were inspected by hand and found to have no effect, and the rule now returns `do_on_known_no_effect_target` for them, so a fresh run reproduces the study's verdicts.
