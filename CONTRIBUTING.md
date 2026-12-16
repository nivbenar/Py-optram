# Contributing to pyoptram

## Report an issue

Please [open an issue on GitHub](https://github.com/nivbenar/Py-optram/issues)
with a clear description, steps to reproduce, expected behavior, actual
behavior, and relevant environment details.

## Development setup

Use Python 3.11, 3.12, or 3.13 and create a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate       # Windows
source .venv/bin/activate     # macOS/Linux
pip install -e ".[test]"
```

## Run tests

```bash
python -m pytest
```

## Submit a pull request

Create a focused branch, make the smallest relevant change, run the tests,
and open a pull request against `main`. Describe the change and include test
results. Please do not commit credentials or generated files.
