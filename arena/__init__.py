"""Art arena: one AI proposes computer-made art, another judges it, Elo decides.

A tournament over written proposals for static images on one fixed 1024 x 1024
canvas, modelled on Google's AI co-scientist.  Each role is a Claude Code skill
in ``.claude/skills/`` run as a headless session (:mod:`arena.sessions`), with
cost read from Claude Code's OpenTelemetry export (:mod:`arena.otel`):

1. **brainstorm** (``arena-propose``): N distinct proposals;
2. **review** (``arena-review``): each is checked for novelty, aesthetic
   potential, feasibility and specificity, and revised once if flagged;
3. **rounds** (``arena-judge``, quick): blind pairwise verdicts, Elo from 1200,
   Swiss pairing;
4. **meta-review** (``arena-meta-review``): what the judge rewards and punishes;
5. **evolve** (``arena-evolve``): the leaders breed children (refine, combine,
   simplify, diverge) that are reviewed and join the rounds;
6. **finals** (``arena-judge``, debate): the leaders' round robin, judged in
   both orders; a split verdict is a draw.

The top 3 go to the owner, who picks what to build; a picked proposal becomes a
``render(width, height, seed)`` module run in the sandbox (:mod:`arena.canvas`).
Configs live in ``arena/configs/`` (one per site tab); published results in
``arena/results/<config>/run.json``.

    uv run python -m arena run --config vanilla
    uv run python -m arena resume output/arena/vanilla/<run>
    uv run python -m arena leaderboard output/arena/vanilla/<run>
    uv run python -m arena publish output/arena/vanilla/<run>
"""
