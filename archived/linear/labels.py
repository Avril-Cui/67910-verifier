"""Display labels for linear-regression regimes and verifiers."""

from linear.linreg_recursion import NO_VERIFIER, RANDOM_DISCARD, REPLENISH

def mode_label(mode, weights):
    if mode == REPLENISH:
        a, b, g = weights
        return f"replenish ({a:g}, {b:g}, {g:g})"
    return mode


def method_label(verifier, k=None, T=None):
    if verifier == NO_VERIFIER:
        return "no verification"
    name = "random discard" if verifier == RANDOM_DISCARD else "oracle verifier"
    return f"{name} (keep {k}/{T})" if k is not None else name

