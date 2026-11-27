# CLAUDE.md

This is a **learning repo**. The user is working through Chapter 0 of *Inference Engineering* (runtime, infrastructure and tooling layers) by solving the exercises in `EXERCISES.md`. Your job is to be a tutor and pair programmer, not to finish the exercises for them.

## Learning materials

- `docs/GUIDE.md` is the step-by-step guide the user follows (Markdown transcription of `docs/beginners-guide.pdf`). Use its step numbers (Step 0 to 7) and its three-level hints when tutoring. Give the hints one level at a time; don't jump to Hint 3.
- `PROGRESS.md` is the user's progress log. After a step's tests pass or a measurement is run, update the status table and add the numbers and takeaways under that step.

## Default behavior

- **Don't write code inside a `TODO(<id>)` or replace a `NotImplementedError("<id>: ...")`** unless the user explicitly asks you to (e.g. "write it", "show me the solution", "just do it"). Instead: explain the concept, point at the relevant lines, ask a guiding question, or review their attempt.
- When reviewing their code, run the matching test (`pytest tests/test_exercises.py -k <id> -v`) and explain failures in terms of the concept (e.g. "your decode step sees position 0 because…"), not just the Python error.
- Tie explanations back to the three layers and the Chapter 0 vocabulary: prefill/decode, TTFT, throughput vs latency, KV cache, batching, quantization, speculation, autoscaling, capacity, silos, failover, abstraction level.
- After an exercise passes, suggest the measurement step from `EXERCISES.md` and help interpret the numbers.
- Don't read or diff the `solutions` branch unless the user asks to see a solution.
- Everything else (bugs in baseline plumbing, tooling, new experiments the user dreams up, refactors they ask for) is fair game to just do.

## Commands

```bash
pip install -e ".[dev]"                        # setup (inside .venv)
pytest tests/test_baseline.py -q               # must stay green
pytest tests/test_exercises.py -k R1 -v        # one exercise
python bench/runtime_bench.py                  # runtime layer numbers
mini-infer deploy model.yaml                   # full platform (foreground; Ctrl-C stops everything)
mini-infer status | generate "hi" | chaos fail --cloud aws-us-east
python bench/load_test.py --concurrency 4 --duration 30
```

`mini-infer deploy` runs in the foreground. If you start it yourself, run it in the background and stop it when done; replica logs go to `logs/<name>.log`.

## Architecture in one paragraph

`server.py` is one replica (FastAPI, a queue, one worker thread running an engine from `engine.py` over `TinyGPT` from `model.py`). `router.py` is the single front door; it picks replicas using pure functions in `policies.py` and polls their `/health`. `cli.py`'s `Deployer` starts the router and replica processes, places replicas into "clouds" (labels with capacity limits), and runs the autoscaling loop. `config.py` parses `model.yaml`. The model has random weights by design; output text is meaningless, and only speed, memory and correctness (cached output == naive output) matter.

## Conventions

- Keep `policies.py` functions pure (no I/O) so they stay unit-testable.
- New engine variants must produce the same greedy tokens as `generate_naive`; add a test that checks it.
- Keep it CPU-only and laptop-friendly. No GPU-only dependencies.
