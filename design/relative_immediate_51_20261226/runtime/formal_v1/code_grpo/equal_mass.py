"""Move the frozen Relative Delay pair budget onto the evidence action."""
import math

KAPPA = 0.30
TAU_V = 0.07
REFERENCE_RHO = 0.25


def immediate_delta(base, weight, front, later):
    """Per eligible later token, before conversion to the actor's dtype."""
    if not (math.isfinite(base) and 0 <= weight <= 1 and front > 0 and later > 0):
        raise ValueError("invalid pair")
    amount = KAPPA * abs(base) * weight
    delay_mass = (REFERENCE_RHO * front + (1 - REFERENCE_RHO) * later) * amount
    delta = delay_mass / later
    if not math.isfinite(delta) or (base < 0 and base + delta >= 0):
        raise ArithmeticError("equal mass would violate the outcome sign")
    return delta
