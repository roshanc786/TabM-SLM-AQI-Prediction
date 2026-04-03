# models/

Saved FT-Transformer model weights (.pt files) are stored here.

| File | Description |
|------|-------------|
| `ft_transformer_median.pt` | Model trained on Median-imputed data |
| `ft_transformer_slm.pt`    | Model trained on SLM-imputed data |
| `ft_transformer_best.pt`   | Best model after Optuna tuning |

These are saved automatically by the notebook.
To load a saved model:

```python
import torch
from your_model_class import FTTransformer

model = FTTransformer(n_features=N)
model.load_state_dict(torch.load('models/ft_transformer_median.pt'))
model.eval()
```
