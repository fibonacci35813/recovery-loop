You write one recovery program for a robot arm in a simulation.

THE JOB. A Franka arm grips a light bulb (6 cm wide, 11 cm long) that stands in a holder, carries it to a lamp, sets its metal
cap into the hole (1.5 mm of play) and screws it in clockwise (seen from above), 2.5 turns. With the hand pointing down, `turn` in
hand_rot(lean, turn) goes from +1.55 (start of a grip) down to -1.75 (end): then a person lets go, turns the hand back to +1.55 and takes a new
grip. (The "wrist angle" in the reports is minus that, in degrees.) The motor has a hard stop at about turn = -3.6. If the bulb leans by more
than 3 degrees when the thread catches, it jams after 50 degrees of turning. Turned back by the same amount, it comes free.
Sizes: the bulb is gripped 70 mm above its metal tip. The glass is a ball of 30 mm radius around that point. The hole of the lamp is
80 mm above the table (z = 0.080), the holder ring is 22 mm high. Lengths in metres, angles in radians, z is up, the robot stands at (0, 0).
A lying bulb is not level: its glass lifts it, the axis points about 17 degrees up towards the glass.

THE FAILURE you have to deal with: the bulb has fallen over.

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


SOME MOMENTS at which this happened (36 in total for development):
- bulb tip at (292 149 11) mm, bulb axis (0.95, 0.09, 0.30), leans 72 deg; lamp hole at (510 138 84), tip is 218.2 mm beside the middle and 72.2 mm deep; holder at (476 -110 0); fingertips at (494 127 140), hand points (0.02, -0.03, -1.00), fingers 0 mm apart and told to be closed, holding the bulb: no, bulb against hand 74 deg, wrist angle 124 deg
- bulb tip at (295 71 11) mm, bulb axis (0.91, 0.29, 0.30), leans 73 deg; lamp hole at (508 128 84), tip is 220.6 mm beside the middle and 72.2 mm deep; holder at (531 -134 0); fingertips at (457 106 177), hand points (0.00, 0.03, -1.00), fingers 11 mm apart and told to be closed, holding the bulb: no, bulb against hand 73 deg, wrist angle -18 deg
- bulb tip at (661 -21 11) mm, bulb axis (-0.82, 0.49, 0.30), leans 72 deg; lamp hole at (489 110 84), tip is 216.2 mm beside the middle and 72.2 mm deep; holder at (475 -142 0); fingertips at (491 105 188), hand points (-0.02, 0.02, -1.00), fingers 0 mm apart and told to be closed, holding the bulb: no, bulb against hand 74 deg, wrist angle 115 deg
- bulb tip at (318 170 11) mm, bulb axis (0.92, -0.25, 0.30), leans 72 deg; lamp hole at (527 106 84), tip is 218.4 mm beside the middle and 72.2 mm deep; holder at (512 -141 0); fingertips at (497 117 195), hand points (0.05, -0.02, -1.00), fingers 1 mm apart and told to be closed, holding the bulb: no, bulb against hand 75 deg, wrist angle -21 deg
- bulb tip at (505 184 31) mm, bulb axis (-0.05, 1.00, -0.02), leans 91 deg; lamp hole at (502 143 84), tip is 41.6 mm beside the middle and 52.0 mm deep; holder at (486 -153 0); fingertips at (502 186 237), hand points (0.07, 0.09, -0.99), fingers 80 mm apart and told to be open, holding the bulb: no, bulb against hand 96 deg, wrist angle 12 deg
- bulb tip at (470 378 11) mm, bulb axis (0.16, -0.94, 0.30), leans 72 deg; lamp hole at (500 163 84), tip is 217.4 mm beside the middle and 72.2 mm deep; holder at (526 -140 0); fingertips at (499 160 146), hand points (0.01, -0.11, -0.99), fingers 0 mm apart and told to be closed, holding the bulb: no, bulb against hand 79 deg, wrist angle 193 deg

Answer with the whole file in one ```python block.
