# DAEG PSYCHE

A model of psyche as a dynamic field, integrated with DAEG RESONANT. Level 3 — Cognition.

Copyright (c) 2026 Pavlov Kirill Leonidovich <itorusat@gmail.com>
All rights reserved. See LICENSE.

## Install

```bash
pip install -e .
```

## Usage

Real example from `tests/test_psyche.py`:

```python
from daeg.psyche import PsycheHypernetwork, PsycheConfig
import numpy as np

psyche = PsycheHypernetwork(PsycheConfig(dim=10))

for step in range(200):
    stimulus = np.random.randn(10) * 0.5
    result = psyche.step(stimulus=stimulus, g_daeg=0.5)
    print(result['consciousness'], result['emotion'], result['hamiltonian'])
```

`step()` always returns `state`, `thought`, `consciousness`, `emotion`
(`valence`/`arousal`/`drive`), and `hamiltonian`. `daeg_confidence()` and
`daeg_state_signal()` (one of PRIDE/OVER/FOOL/UNCERT/BALANCE/LEARN) read
back the accumulated field state after repeated `step()` calls.

## Tests

```bash
pip install pytest numpy
python -m pytest tests/ -v
```

11/11 passing — covers output-key completeness, consciousness/emotion
value ranges, DAEG state-signal validity, `g_daeg` integration, no-NaN
over 100 steps with mixed stimulus/no-stimulus input, and
save/load round-trip.

## Status

Experimental / research-stage. Field dynamics and the DAEG-integration
signal are covered by the test suite above; not benchmarked against a
real training run in this repo (see `daeg` for the merged package where
`PsycheHypernetwork` is wired into an actual optimizer callback).

## Contact

itorusat@gmail.com
