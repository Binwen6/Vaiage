# Contributing to Vaiage

Bug reports, documentation fixes, tests and focused improvements are welcome.

1. Search existing issues before opening a new one. Include reproduction steps, expected and actual behavior, Python version and sanitized logs.
2. Fork the repository and create a descriptive branch.
3. Follow the README setup and run `python -m pytest -q tests`.
4. Add tests for behavioral changes. Mock external API requests instead of using real keys or paid services in CI.
5. Open a pull request describing the problem, changes and validation.

Do not commit secrets, session data, personal travel information or generated caches. Report suspected credential exposure without reproducing the credential in a public issue.

Contributions are subject to the MIT License.
