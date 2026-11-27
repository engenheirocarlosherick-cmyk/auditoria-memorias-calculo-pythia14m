# Runtime

Minimal runtime used in every training and evaluation campaign.

| File | Content |
| --- | --- |
| `config.json` | Pythia-14M architecture configuration (EleutherAI, Apache 2.0). |
| `tokenizer.json` | Pythia tokenizer (EleutherAI, Apache 2.0). |
| `neox_torch.py` | Compact GPT-NeoX implementation in PyTorch (parallel residual, partial rotary embeddings). |
| `inference.py` | Batched greedy generation. The default uncached path is the one used for all recorded answers. |

Tensor names follow the Hugging Face `GPTNeoXForCausalLM` layout, so the weights can also be loaded with `transformers` (`GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-14m")` followed by `load_state_dict`). Exact reproduction of the recorded answers was verified only with this runtime.
