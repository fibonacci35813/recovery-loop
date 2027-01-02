# What is simplified here, and what that means

| here | what that means |
|---|---|
| **Only simulation.** A second simulation with other physics plays the real robot | Nothing here proves that it works on a real robot |
| A script that sees the true state plays the person who shows the job and helps, with a trembling hand | Real people are slower, and make other mistakes |
| The two robot models are small networks. They get 40 numbers (positions, angles, forces) and no camera pictures. They are trained in minutes on a processor | Seeing is taken for granted. The exported data has pictures, so that larger models can be trained on it |
| The monitor is a set of rules on the same kind of readings. One that asks a vision-language model is included, but the scores are made with the rules | The rules fit this one job. They would have to be written anew for another one |
| The scene was built by hand. Only five physical values are fitted, from three test movements | Building a copy of a real scene from a video is not shown |
| One job: a light bulb | The ways out can not be shown to work in other jobs |
| After every round the models are trained from zero, because that takes about a minute | Nothing old can hide in the models. Large models can not be trained like that |
| The screw thread is a rule, not real contact. A bulb that leans more than 3 degrees when the thread catches gets jammed, and comes free when it is turned back. See the top of [world.py](../recovery_loop/world.py) | A real thread can also be damaged, or catch badly for other reasons |
