# Contributing

1. Fork the repository and create a branch.
2. Install with `pip install -e ".[app,dev]"`.
3. Add a test for any change in behaviour.
4. Run `ruff format .`, `make lint` and `make test`.
5. Open a pull request that says what changed and why. GitHub then runs the tests on three systems and an automatic
   code review (CodeQL).

To change the notebook, edit `scripts/build_notebook.py`, run it, then run `ruff format notebooks`.

**Never commit patient scans, masks or model weights**, even anonymised ones.
