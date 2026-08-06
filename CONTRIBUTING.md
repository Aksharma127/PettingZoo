# Contributing to MARL Framework

First off, thank you for considering contributing to this framework! It's people like you that make the open source community such an amazing place to learn, inspire, and create.

## 1. Where do I go from here?

If you've noticed a bug or have a feature request, make one! It's generally best if you get confirmation of your bug or approval for your feature request before starting to code.

## 2. Fork & create a branch

If this is something you think you can fix, then fork the repository and create a branch with a descriptive name.

## 3. Implementation Guidelines

- **Code Style:** We use `black` and `isort` for formatting. Please ensure your code passes the linter.
- **Typing:** All new code must be fully type-hinted. We use `mypy` in strict mode.
- **Testing:** If you add a new feature, add a test for it in the `tests/` directory. If you fix a bug, add a regression test. Run `pytest tests/` before submitting.
- **Keep it Simple:** Avoid unnecessary abstractions. The goal of this framework is educational clarity combined with robust execution.

## 4. Pull Request Process

1. Ensure your code passes all GitHub Actions CI checks.
2. Update the README.md with details of changes to the interface, this includes new environment variables, exposed ports, useful file locations and container parameters.
3. You may merge the Pull Request in once you have the sign-off of at least one core developer.
