You write one recovery program for a robot arm in a simulation.

THE JOB. A Franka arm grips a light bulb (6 cm wide, 11 cm long) that stands in a holder, carries it to a lamp, sets its metal
cap into the hole (1.5 mm of play) and screws it in clockwise (seen from above), 2.5 turns. With the hand pointing down, `turn` in
hand_rot(lean, turn) goes from +1.55 (start of a grip) down to -1.75 (end): then a person lets go, turns the hand back to +1.55 and takes a new
grip. (The "wrist angle" in the reports is minus that, in degrees.) The motor has a hard stop at about turn = -3.6. If the bulb leans by more
than 3 degrees when the thread catches, it jams after 50 degrees of turning. Turned back by the same amount, it comes free.
Sizes: the bulb is gripped 70 mm above its metal tip. The glass is a ball of 30 mm radius around that point. The hole of the lamp is
80 mm above the table (z = 0.080), the holder ring is 22 mm high. Lengths in metres, angles in radians, z is up, the robot stands at (0, 0).
A lying bulb is not level: its glass lifts it, the axis points about 17 degrees up towards the glass.

THE FAILURE you have to deal with: the bulb sits crooked in the lamp and does not turn.

YOUR PROGRAM is one Python file with these two things at the top level (small helper functions are fine):

INSTRUCTION = "one short sentence in the imperative that names the way out"

def way_out(h):     # the program. It must end with a workable scene: either the bulb stands upright in the holder and the open hand is
    ...             # clear of it, or the hand holds the bulb upright (bulb against hand below 6 degrees) above the lamp or high up
                    # (fingertips above 20 cm), or the hand holds it straight in the hole. Do not do the rest of the job.
                    # Keep what is already done if you can: do not carry the bulb back if it can be set right where it is.
                    # You have 30 seconds of robot time.

`np` and everything in the list below is already there. Do not import anything.

The moves a recovery program may use. Every move looks at the scene while it runs, and takes as long as it needs.

    h.look()                          what the robot sees now: bulb, axis, grip, lamp, holder, hand, held, lean, askew, depth ...
    h.open()   h.close()              the fingers
    h.to(p, R, speed)                 bring the fingertips to p with rotation R
    h.by(dp, lean=, turn=)            a small step from where the hand is
    h.up(height)                      straight up to a height above the table
    h.wait(seconds)
    h.turn_to(turn)                   turn the wrist to `turn` (+1.55 start of a grip, -1.75 end), the long way round if needed, so that it never
                                      runs into its hard stop. The fingertips stay where they are
    h.take(turn)                      take the bulb: open, go up, line the hand up with the bulb's axis, come down along it, close. Works for a bulb
                                      that stands or leans, not for a lying one
    h.carry_upright(p)                move the held bulb so that its tip comes to p, keeping it upright. Returns False if that did not work,
                                      for example because the bulb was lost
    h.reach(path)                     can the arm follow this list of (p, R)? Gives the worst error in mm or degrees

A program ends by returning. It is stopped when its time is over (OutOfTime) or when somebody says stop.

h.look() returns a Reading: bulb (position of the metal tip), axis (unit vector from tip to glass), grip (where to hold the bulb),
lamp (middle of the hole), holder (its middle at table height), hand, hand_R (rotation matrix, third column = where the hand points,
second column = line along which the fingers close), gap (distance between the fingers, 0.08 = open, 0.06 = holding the bulb), wrist, torque,
held, lean, askew (angle between bulb and hand), aside (distance of the tip from the middle of the hole), depth (how deep the tip is in the hole).
Helpers: UP, DOWN (hand pointing straight down), unit(v), frame(points, fingers) -> rotation, Rz(angle), rot(vector), hand_rot(lean, turn),
lean_and_turn(R) -> (lean x, lean y), turn of a hand that points roughly down. h.p, h.R = last command, h.y.closed = fingers told to close.
The readings are slightly wrong, like a camera: about 0.5 mm and 0.5 degrees.


SOME MOMENTS at which this happened (39 in total for development):
- bulb tip at (469 132 76) mm, bulb axis (0.18, 0.12, 0.98), leans 13 deg; lamp hole at (469 132 84), tip is 0.7 mm beside the middle and 7.1 mm deep; holder at (466 -169 0); fingertips at (479 127 134), hand points (0.07, -0.28, -0.96), fingers 62 mm apart and told to be closed, holding the bulb: yes, bulb against hand 17 deg, wrist angle 62 deg
- bulb tip at (497 104 87) mm, bulb axis (0.00, -0.07, 1.00), leans 4 deg; lamp hole at (491 102 84), tip is 5.9 mm beside the middle and -3.4 mm deep; holder at (504 -93 0); fingertips at (494 94 155), hand points (-0.05, -0.06, -1.00), fingers 57 mm apart and told to be closed, holding the bulb: yes, bulb against hand 8 deg, wrist angle 44 deg
- bulb tip at (473 142 85) mm, bulb axis (-0.06, 0.01, 1.00), leans 4 deg; lamp hole at (465 140 84), tip is 8.7 mm beside the middle and -1.1 mm deep; holder at (538 -144 0); fingertips at (468 141 165), hand points (0.07, -0.02, -1.00), fingers 57 mm apart and told to be closed, holding the bulb: yes, bulb against hand 1 deg, wrist angle -10 deg
- bulb tip at (472 145 79) mm, bulb axis (0.12, -0.12, 0.99), leans 9 deg; lamp hole at (475 142 84), tip is 4.4 mm beside the middle and 4.1 mm deep; holder at (525 -170 0); fingertips at (472 145 154), hand points (-0.00, 0.02, -1.00), fingers 75 mm apart and told to be open, holding the bulb: no, bulb against hand 8 deg, wrist angle 200 deg
- bulb tip at (487 108 80) mm, bulb axis (0.04, 0.05, 1.00), leans 4 deg; lamp hole at (493 112 84), tip is 6.8 mm beside the middle and 3.6 mm deep; holder at (524 -152 0); fingertips at (490 113 142), hand points (-0.08, 0.05, -1.00), fingers 58 mm apart and told to be closed, holding the bulb: yes, bulb against hand 6 deg, wrist angle 133 deg
- bulb tip at (531 106 80) mm, bulb axis (0.07, -0.19, 0.98), leans 12 deg; lamp hole at (533 101 84), tip is 4.9 mm beside the middle and 4.0 mm deep; holder at (527 -142 0); fingertips at (532 106 156), hand points (0.04, 0.03, -1.00), fingers 75 mm apart and told to be open, holding the bulb: no, bulb against hand 11 deg, wrist angle 196 deg

Answer with the whole file in one ```python block.
