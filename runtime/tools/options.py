"""Position-balanced multiple choice trials."""

import random
from typing import Dict, List, Tuple


def balanced_option_permutations(
    options: Dict[str, str],
    gt_letter: str,
    num_trials: int = 8,
    seed: int = 42,
) -> List[Tuple[Dict[str, str], str]]:
    """Build position-balanced option permutations so GT lands on A/B/C/D equally often."""
    rng = random.Random(seed)
    letters = ["A", "B", "C", "D"]
    gt_text = options[gt_letter]
    base_texts = [options[l] for l in letters]
    rng.shuffle(base_texts)

    trials: List[Tuple[Dict[str, str], str]] = []
    for t in range(num_trials):
        if t > 0 and t % 4 == 0:
            rng.shuffle(base_texts)
        shift = t % 4
        rotated = base_texts[shift:] + base_texts[:shift]
        perm_map = {letters[i]: rotated[i] for i in range(4)}
        expected = [k for k, v in perm_map.items() if v == gt_text][0]
        trials.append((perm_map, expected))
    return trials
