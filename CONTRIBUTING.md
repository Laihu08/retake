# Contributing

Use Python 3.11+ and Git on Linux or macOS. In a virtual environment:

```sh
python -m pip install -e '.[dev]'
python -m pytest
python examples/synthetic_demo.py
```

Build an installable wheel with `python -m pip wheel --no-deps -w dist .`.
The core tests and demo do not need an agent account, a GPU, Ollama, or live hooks.
Test in temporary Git repositories with synthetic transcripts only. Never add real
transcripts, databases, API credentials, or session-derived patches to this repo.
Keep changed behavior covered with tests and reflected in the CLI help and README.
