The trained models of repeat 110 of the second experiment (docs/RESULTS.md): `recovery-loop watch` uses them, so that there is something to see right after the installation. Four small networks in one file: the first model, the first recovery model, and both models after the four rounds.

```python
from recovery_loop.campaign import models
brains = models("recovery_loop/trained", 110)["after the rounds + recovery model"]
```

It is the best of the four repeats: 38 of 40 normal jobs with a knock, 27 of 30 stuck starts, 20 of 20 undisturbed jobs.
