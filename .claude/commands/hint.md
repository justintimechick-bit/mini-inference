---
description: Get the next hint for an exercise (e.g. /hint R1)
argument-hint: <exercise id, e.g. R1, I2, T2>
---

The user wants a hint for exercise **$ARGUMENTS** from EXERCISES.md.

1. Read the exercise in `EXERCISES.md`, the files it lists, and the user's current code in those files (look for what they've changed around the `TODO($ARGUMENTS)` markers).
2. Run `pytest tests/test_exercises.py -k $ARGUMENTS -q` to see where they are.
3. Give exactly ONE hint, at the lowest level that will unblock them:
   - Level 1: the concept (what problem this solves, in Chapter 0 terms).
   - Level 2: where to look (which function or line, what's wrong with it).
   - Level 3: the approach in words or pseudocode (no working Python).
   Pick the level from how far along they are; if they've asked for hints on this exercise earlier in the conversation, go one level deeper.
4. Do not write the solution code. End by saying they can run `/hint $ARGUMENTS` again for a deeper hint, or ask you to show the solution.
