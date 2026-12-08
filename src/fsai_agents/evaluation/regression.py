def has_dropped(current, baseline, tolerance=0.0):
    return current < baseline - tolerance
