# Contributing

Thanks for taking a look. This project is a small Agent Skill that is also a runnable forecasting
project, so contributions are expected to keep both roles working.

## Ground rules

1. **Keep `SKILL.md` lean.** It is loaded in full whenever the skill activates. Stay under 500 lines
   and push detail into `references/`.
2. **Keep modules separable.** `data_provider/`, `exp/`, `models/` and `utils/` must not import each
   other cyclically; `run.py` is the only place that wires them together.
3. **Keep the model contract.** Every entry in `models/` implements `Model(configs)` with
   `forward(x: [B, seq_len, C]) -> [B, pred_len, C]`.
4. **Fail loudly.** Validate inputs and exit non-zero with a message that says what to fix.
5. **No dataset- or project-specific names** in the repository.

## Workflow

```bash
git clone https://github.com/shmily451/forecast-workflow.git
cd forecast-workflow
python -m pip install numpy pandas torch pytest ruff

python -m pytest tests -q
ruff check .
bash -n scripts/*.sh examples/*.sh
shellcheck scripts/*.sh examples/*.sh
bash examples/run_demo.sh
```

All five commands must pass before you open a pull request.

## Adding a model

1. Create `models/<name>.py` implementing the contract above.
2. Register it in `MODEL_REGISTRY` inside `models/__init__.py`.
3. Add it to the module map in `README.md`, `README.zh-CN.md` and `SKILL.md` if it is a headline
   model.
4. Add a test that builds it and checks the output shape.

Keep new models dependency-light — `numpy`, `pandas` and `torch` only.

## Changing `SKILL.md`

The frontmatter must stay valid against the
[Agent Skills specification](https://agentskills.io/specification):

- `name` — lowercase letters, digits and hyphens; must equal the directory name (`forecast-workflow`).
- `description` — 1–1024 characters, states both **what** the skill does and **when** to use it.

CI validates both, plus the 500-line body limit.

## Reporting bugs

Include the command you ran, the full error, and your Python/PyTorch version. If a run produced
unexpected numbers, attach `output/results/<setting>/summary.json`.
