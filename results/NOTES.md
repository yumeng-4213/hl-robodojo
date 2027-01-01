# Notes on the scores

## Unseen tasks

All 43 tasks were used during development, so the scores do not show that the programs handle unseen tasks. Two tests of the general program on tasks it had not been developed on:

- An early version (v167), written for ten tasks, was tried on the 33 others: 0 of 165 episodes.
- Ten tasks were then kept sealed: 0 of 250 with v445, and again 0 of 250 with v448. After that they were opened for development.

## What the programs know

- The task-by-task programs use knowledge of their own task: object shapes and sizes, pictures of the empty table, and success conditions.
- The general program gets only the pictures, the joint positions and the short instruction. Its skills were still written while practising on these tasks, and the success checks of two tasks (nesting dolls and swap_T) were read to diagnose failures.

## Reruns and replaced layouts

Tuning used seeds 1 and 2. Each frozen version was run on seed 0 once, with these exceptions:

- Task by task: 16 tasks were run again with a newer frozen program. The table shows the newer score, even where it is lower.
- Task by task, imitate_sorting_sequence: the simulator dropped three episodes. Layouts 9, 10 and 18 replaced them and count twice.
- General v550: two parts did not start at the first attempt and were started again on the same frozen code, before any episode had run.
- The README shows v550 because it is the best official run so far. The next version, v560, was run later and solved 837 episodes against 841; the difference is within chance. v540 was frozen but never evaluated.
- General v550, imitate_sorting_sequence and make_kong: the simulator replaced a few unusable layouts, so some layouts count twice.
- Earlier general versions also had parts that were repeated, after they failed to start, ran out of GPU memory, or ended without a finished episode. In v510, one push_T part was stopped by mistake and only its missing layouts were run afterwards.
