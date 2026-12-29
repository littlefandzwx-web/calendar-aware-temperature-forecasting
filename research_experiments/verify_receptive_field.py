"""Structural checks with synthetic inputs only. No optimizer or training."""
import sys
from pathlib import Path
import torch
from tcn_extended import TCNExtended

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_models import TCN


def verify():
    for channels in (2, 6):
        original = TCN(channels, 64, 3).eval()
        extended = TCNExtended(channels).eval()
        counts = [sum(p.numel() for p in net.parameters()) for net in (original, extended)]
        assert counts[0] == counts[1]
        # Positive weights keep ReLUs active and expose every reachable path.
        for net, span in ((original, 8), (extended, 27)):
            with torch.no_grad():
                for p in net.parameters():
                    p.fill_(0.05)
            for width in (7, 24, 27, 48):
                x = torch.ones(2, width, channels, requires_grad=True)
                y = net(x)
                assert tuple(y.shape) == (2, 3, 2) and torch.isfinite(y).all()
                grad, = torch.autograd.grad(y.sum(), x)
                active = grad[0].abs().sum(1).nonzero().view(-1).tolist()
                assert active == list(range(max(0, width-span), width)), (span, width, active)
        with torch.no_grad():
            x = torch.ones(2, 24, channels)
            prefix = extended.encode(x)[:, :, :12]
            x[:, 12:] = 10
            assert torch.allclose(prefix, extended.encode(x)[:, :, :12])
        print(channels, "channels:", counts[0], "parameters per model")
    print("Passed: original 8, extended 27, all 24 input steps reachable, causal padding.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()

