"""Shared PCM ducking scale for node audio and the Director timeline."""


def duck_parameters(rate):
    return max(1, round(rate * 0.02)), 0.05
