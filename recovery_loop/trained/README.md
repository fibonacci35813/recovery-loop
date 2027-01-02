The trained models of repeat 10 of the experiment: `recovery-loop watch` uses them, so that there is something to see right after the installation. Six small networks (first model, both models after the rounds, the recovery model that knows only the twin, and the two rivals) with the results of their tests, in one file:

```python
from recovery_loop.campaign import models
brains = models("recovery_loop/trained", 10)["after the rounds + recovery model"]
```
