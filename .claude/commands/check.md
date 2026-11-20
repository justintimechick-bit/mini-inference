---
description: Check an exercise (e.g. /check R1) and explain any failures
argument-hint: <exercise id, e.g. R1, I2, T2>
---

Check the user's progress on exercise **$ARGUMENTS**.

1. Run `pytest tests/test_exercises.py -k $ARGUMENTS -v` and `pytest tests/test_baseline.py -q`.
2. If everything passes: congratulate them briefly, then point them to the "Measure" step for $ARGUMENTS in `EXERCISES.md` and offer to run it and interpret the numbers with them.
3. If something fails: explain each failure in terms of the concept being practiced (not just the stack trace), and say where in their code the problem most likely is. Don't fix it for them unless they ask.
4. If a baseline test broke, flag that first: their change affected something outside the exercise.
