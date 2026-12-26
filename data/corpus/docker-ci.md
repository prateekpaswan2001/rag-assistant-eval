# Docker and CI for Python Services

## Dockerfile

A Dockerfile packages the application, its dependencies, and a start command into one image. A slim Python base image keeps the image small. Copying requirements first and installing before copying code lets Docker cache the dependency layer between builds.

## CI pipeline

GitHub Actions CI runs tests and the evaluation harness on every push. CI gating means a change that drops retrieval quality below a threshold fails the build. Evaluation in CI catches silent quality regressions that unit tests miss.

## Reproducibility

Pinning dependency versions makes builds reproducible across machines. A lock file or exact versions in requirements prevents a surprise upgrade from breaking the service. Deterministic local models also help, because evaluation numbers stay comparable between runs.
