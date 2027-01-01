# HL-RoboDojo: heuristic learning on RoboDojo

Robot manipulation policies written as plain Python. There is no neural network and there are no trained weights: the programs look at the camera pictures with OpenCV and numpy, work out where things are, plan the arm motion, and send joint commands.

They are tested on [RoboDojo](https://robodojo-benchmark.com/), a simulated benchmark with two ARX X5 arms. The approach is heuristic learning (HL), from [beating-neural-nets](https://github.com/Trinkle23897/beating-neural-nets): a coding agent writes a program, watches it fail in the simulator, and fixes the code instead of training a model.

![Eight official episodes, head camera](assets/demo.gif)

*Eight successful episodes of the general program. Playback speed varies.*

Status (2027-01-01): work in progress. The general program is still being improved; this is a snapshot of version 550, the best official run so far.

## Results

43 tasks, official layout seed 0, 25 layouts per task, 1075 episodes.

| Program | Success | Rate |
|---|---|---|
| Task by task: one program per task | 1028 / 1075 | 95.6% |
| General: one program for all tasks (v550) | 841 / 1075 | 78.2% |

![Success rate of the general program over time](assets/progress.png)

<details>
<summary>Scores per task (successes out of 25)</summary>

| Task | Task by task | General v550 |
|---|---|---|
| align_blocks | 25 | 25 |
| arrange_largest_number | 25 | 24 |
| build_tower | 24 | 25 |
| classify_objects | 22 | 15 |
| classify_objects_by_language | 24 | 10 |
| cover_blocks | 25 | 25 |
| deposit_coin | 23 | 23 |
| fasten_screws | 24 | 24 |
| fill_egg_holder | 19 | 14 |
| fill_pen_holder | 17 | 4 |
| fold_clothes | 25 | 22 |
| general_pickup | 22 | 16 |
| hang_mugs | 23 | 9 |
| imitate_sorting_sequence | 23 | 17 |
| insert_key | 25 | 25 |
| insert_tubes | 25 | 19 |
| make_kong | 24 | 22 |
| make_toast | 24 | 21 |
| match_and_pick_from_conveyor | 24 | 14 |
| organize_table | 22 | 9 |
| pack_objects_into_box | 20 | 8 |
| pick_from_conveyor_by_image | 24 | 11 |
| play_stacking_toy | 25 | 22 |
| play_tic_tac_toe | 25 | 25 |
| play_Xylophone | 25 | 23 |
| plug_in_charger | 25 | 23 |
| pour_balls_into_vase | 25 | 23 |
| pour_by_language | 25 | 24 |
| pour_liquid_into_cup | 25 | 24 |
| press_by_number | 25 | 25 |
| push_T | 25 | 23 |
| put_bottles_into_dustbin | 24 | 16 |
| solve_equation | 25 | 22 |
| sort_nesting_dolls_by_size | 24 | 18 |
| stack_blocks | 25 | 24 |
| stack_blocks_by_language | 24 | 25 |
| stack_blocks_random | 25 | 22 |
| stack_bowls | 24 | 25 |
| store_laptop_and_headphones | 24 | 19 |
| store_tools_in_toolbox | 25 | 8 |
| swap_blocks | 24 | 25 |
| swap_T | 25 | 25 |
| sweep_blocks | 25 | 18 |

</details>

The same numbers are in [results/seed0.csv](results/seed0.csv).

### Limits

- The task-by-task programs use knowledge of their own task, such as object shapes and success conditions. The general program gets only the camera pictures, joint positions and the instruction.
- Development used seeds 1 and 2; the scores are from seed 0. A few parts were run again: see [results/NOTES.md](results/NOTES.md).

## The two programs

### General: `general/GenKit`

One code base of about 25,000 lines for every task. The instruction is parsed into general actions, the things it mentions are matched to what the cameras show, and a skill carries out each action.

| Step | Files |
|---|---|
| Read the instruction | `words.py`, `lexicon.py` (typical sizes of everyday things) |
| Find and measure things | `eyes.py`, `whole.py`, `edges.py`, `shape.py`, `cutout.py`, `entire.py`, `reader.py` (printed numbers) |
| Tell things apart | `kinds.py`, `alike.py`, `named.py` |
| Decide what to do | `mind.py` |
| Grip, carry, plan paths | `hands.py`, `grasp.py`, `reach.py`, `path.py`, `kin.py` (arm kinematics) |
| Pick, place, push, pour | `skills.py`, `decant.py` |
| Insert, hang, put on rods | `fit.py`, `pegs.py`, `slotted.py`, `hang.py`, `inhand.py`, `poles.py`, `turnon.py` |
| Pack and tidy | `stow.py`, `tidy.py`, `unpack.py`, `upend.py`, `inside.py`, `crate.py`, `nests.py` (tools into a toolbox) |
| Other skills | `cloth.py` (fold), `build.py` (towers), `broom.py`, `gather.py` and `parting.py` (sweep), `strike.py` (xylophone), `belt.py` and `ride.py` (conveyor), `game.py` (board games), `claim.py` and `tiles.py` (tile games), `sums.py` (arithmetic), `watch.py` (imitate) |
| Connect to the simulator | `model.py`, `deploy.py` |

For example, `read("Stack the red cup on the blue box.")` in `words.py` gives one `stack` action with a red cup as the thing and a blue box as the target.

Every task is solved at least once, but not reliably. The weakest, out of 25: `fill_pen_holder` (4), `pack_objects_into_box` (8), `store_tools_in_toolbox` (8), `hang_mugs` (9), `organize_table` (9), `classify_objects_by_language` (10), `pick_from_conveyor_by_image` (11).

### Task by task: `task_by_task`

- `programs/<task>/` is the frozen program behind each score in the table. Start reading at `tasks/<task>.py`, or at `policy.py` for `stack_bowls`, `align_blocks` and `stack_blocks`. The other files are its helpers, so many of them repeat between folders.
- `data/` holds files that several programs share: pictures of the empty table, object outlines and surface points, and grip tables worked out beforehand. `needed.json` lists which program needs which file.

## Running

You need a working RoboDojo checkout with its simulator and XPolicyLab ([install guide](https://robodojo-benchmark.com/doc/usage/install-and-download/)). The programs run on the CPU; only the simulator needs a GPU.

```bash
pip install -r requirements.txt          # in the XPolicyLab environment

python scripts/install.py /path/to/RoboDojo/XPolicyLab/policy general        # the general program
python scripts/install.py /path/to/RoboDojo/XPolicyLab/policy insert_key     # one task program, or "all"

export ROBODOJO=/path/to/RoboDojo SIM_ENV=<conda env of the simulator>
bash scripts/eval.sh general insert_key 1 5      # general program, seed 1, 5 episodes
bash scripts/eval.sh task insert_key 1 5         # the program written for this task
```

`scripts/eval.sh` is a cleaned-up version of the scripts used for the scores. It has not been run end to end yet.

To check the code without a simulator:

```bash
python tests/check_imports.py            # installs and imports all 44 programs
```

## Layout

```
general/GenKit/           the general program, v550
task_by_task/programs/    43 frozen programs, one folder per task
task_by_task/data/        files the task programs share
scripts/                  install and evaluate
tests/                    import check, no simulator needed
results/seed0.csv         scores per task
results/progress.csv      scores per version
results/NOTES.md          reruns, replaced layouts, unseen-task tests
```
