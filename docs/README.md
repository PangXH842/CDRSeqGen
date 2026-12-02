# Documentation

[Back to the project README](../README.md)

Project-wide guides live here. Run shell commands from the repository root unless
a guide explicitly says otherwise; moving a document does not change command paths.
READMEs for configs, tests, methods and benchmarks remain beside their implementations.

| Guide | Purpose |
|---|---|
| [Reproduce paper results](REPRODUCE.md) | End-to-end steps from environment setup through training, `n = 1,000` held-out test benchmarking, and CPU audits |
| [Environment](ENVIRONMENT.md) | Dependencies, verification, and offline HuggingFace cache setup |
| [Workflow](WORKFLOW.md) | Preprocessing, training, generation, evaluation, and command reference |
| [Architecture](ARCHITECTURE.md) | Repository map, data/model conventions, and extension points |
| [Model specifications](MODELS.md) | Custom-model architecture, native IgLM backbone, defaults, and benchmark settings |
| [Model integration](MODEL_INTEGRATION.md) | Add model families, preserve native protocols, and choose backbone/method/benchmark extension points |
| [Arguments](ARGUMENTS.md) | Training fields, defaults, validation, and JSON/CLI override rules |

Personal lab diaries, checklists, and working notes are kept outside Git under `local/docs/`.

For implementation-specific guidance, see the [method workflow map](../cdrseqgen/methods/common/README.md),
[experiment guide](../configs/templates/README.md), [benchmark guide](../benchmark/README.md)
and [test guide](../unit_tests/README.md).
