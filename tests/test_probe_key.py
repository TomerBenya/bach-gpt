import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import probe_key as K


def test_probe_reads_what_is_there_and_not_what_is_missing():
    torch.manual_seed(0)
    y = torch.randint(0, 24, (6000,))
    tonic = torch.nn.functional.one_hot(y % 12, 12).float()
    x = torch.cat([tonic, (y >= 12).float()[:, None], torch.randn(6000, 8)], 1)
    blind = torch.cat([tonic, torch.randn(6000, 9)], 1)                      # the mode is not in these features
    for hidden in (0, 64):
        full = K.key_accuracy(K.fit_probe(x[:5000], y[:5000], 24, hidden)(x[5000:]), y[5000:])
        part = K.key_accuracy(K.fit_probe(blind[:5000], y[:5000], 24, hidden)(blind[5000:]), y[5000:])
        assert full["exact"] > 0.98 and full["mode"] > 0.98
        assert part["tonic"] > 0.98 and 0.4 < part["mode"] < 0.6 and 0.4 < part["exact"] < 0.6
