"""Shared timing and memory helpers for the benchmark scripts."""

import statistics

import torch


def median(values):
    """Return the median of a nonempty sequence."""
    values = list(values)
    if not values:
        raise ValueError("expected at least one measurement")
    return statistics.median(values)


def speedup(reference, candidate):
    """Return how many times faster `candidate` is than `reference`."""
    if candidate <= 0 or reference <= 0:
        raise ValueError("timings must be positive")
    return reference / candidate


def tokens_per_second(tokens, seconds):
    """Convert a token count and elapsed seconds to tokens per second."""
    if seconds <= 0 or tokens < 0:
        raise ValueError("expected nonnegative tokens and positive time")
    return tokens / seconds


def time_to_threshold(times, values, threshold):
    """Return the first threshold crossing, linearly interpolated.

    `times` must be nondecreasing and `values` must be a decreasing quality
    metric such as loss. Returns None if the threshold is never reached.
    """
    times, values = list(times), list(values)
    if not times or len(times) != len(values):
        raise ValueError("times and values must be nonempty and the same length")
    if any(b < a for a, b in zip(times, times[1:])):
        raise ValueError("times must be nondecreasing")
    for i, (moment, value) in enumerate(zip(times, values)):
        if value <= threshold:
            if i == 0 or moment == times[i - 1]:
                return moment
            previous_time, previous_value = times[i - 1], values[i - 1]
            if previous_value == value:
                return moment
            fraction = (previous_value - threshold) / (previous_value - value)
            return previous_time + fraction * (moment - previous_time)
    return None


def sync_device(device):
    """Synchronize a CUDA device before timing or reading memory statistics."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device):
    """Reset the CUDA allocator peak statistics for one timed region."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_bytes(device):
    """Return CUDA peak allocated bytes, or None on CPU."""
    if device.type != "cuda":
        return None
    return int(torch.cuda.max_memory_allocated(device))
