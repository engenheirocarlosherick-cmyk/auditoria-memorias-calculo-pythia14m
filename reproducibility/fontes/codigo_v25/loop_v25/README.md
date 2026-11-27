# V25 training-loop modules

Backend, controller, engine, command-line interface and reporting of the V25 campaign, preserved for hash comparison. They are not imported or executed by the reproduction script.

| Item | Content |
| --- | --- |
| `backend.py` | Model wrapper: loads the runtime, builds training rows (loss on answer tokens only) and generates answers. |
| `controller.py` | Teaching plan: which groups are repeated and when training stops. |
| `engine.py` | Main loop: train, evaluate, select checkpoints. |
| `cli.py` | Command-line interface. |
| `common.py` | Shared helpers, prompt format and default configuration. |
| `reporting.py` | HTML/JSON reports. |
| `__init__.py` | Package marker. |


The original Portuguese note is `00_LEIA_PRIMEIRO.md`. Term translations: [`docs/GLOSSARY.md`](../../../../docs/GLOSSARY.md).
