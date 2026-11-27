# Example prompts

Plain-text prompts for `audit.py --file`. They are copied verbatim from the dataset and show the format the model expects.

| File | Case | Expected answer |
| --- | --- | --- |
| `tirante_ATE-A014.txt` | Footbridge tie rod, 2 steps (training set). Step 1 writes a force in MPa instead of N. | `inconsistente`, step 1, `unidade`, 3.5 MPa. The model answers correctly. |
| `ponte_V24-T011.txt` | Bridge girder, 20 steps (monitoring set). Step 11 has an arithmetic error. | `inconsistente`, step 11, `aritmetica`, 210.9 kN. The model gets this one **wrong** (answers `consistente`, 197.75 kN), which illustrates the transfer limitation. |

```bash
python model/audit.py --file model/examples/tirante_ATE-A014.txt
python model/audit.py --file model/examples/ponte_V24-T011.txt
```

To try a new case, copy one of these files and change the input data and steps, keeping the same structure.
