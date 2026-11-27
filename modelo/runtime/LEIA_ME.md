# Runtime do Pythia-14M

- `config.json` e `tokenizer.json`: configuração e tokenizador do Pythia-14M (EleutherAI, Apache 2.0).
- `neox_torch.py`: implementação compacta da arquitetura GPT-NeoX em PyTorch usada nas campanhas.
- `inference.py`: geração gulosa em lote, sem cache por padrão, igual à usada nas avaliações registradas.

Os nomes dos tensores seguem o formato `GPTNeoXForCausalLM` do Hugging Face Transformers.
