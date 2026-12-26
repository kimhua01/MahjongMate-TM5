# MahjongMate-TM5

A TM5-900 robot arm that plays one seat of Taiwanese 16-tile Mahjong against three people.

Final project of Robotics (CSIE5047), National Taiwan University, Fall 2026, Team 14.

- Demo video: https://youtu.be/W84iG8p6ED0
- Final report (IEEE format): [docs/reports/Team14_MahjongMate_Final_Report.pdf](docs/reports/Team14_MahjongMate_Final_Report.pdf)

![The table: TM5-900 arm, webcam, the robot's hand row and the discard area](docs/images/setup.png)

## What the robot does

The robot keeps its 16 tiles standing in a row, with their faces turned away from the
other players, as a person would. In every turn it reads its own hand, watches the
other players' discards, decides, and moves its own tiles:

- **discard**: picks a tile out of its row, carries it to the discard area and tilts it so that
  it lands face up.
- **claim**: chows (from the left seat only) or pongs a discard when the hand after the claim
  is better than passing, and pushes the two matching tiles of its row face up.
- **win**: recognizes a winning hand and pushes the whole row face up.
- **flowers**: pushes a flower in its row face up.
- **pass**: nods twice when it does not claim.
- **ask for help**: claps the gripper and shows one short question on the laptop when it
  cannot verify what it sees.

People still draw tiles for the robot (they stand the drawn tile in the free slot of its
row) and arrange its exposed melds.

## How it works

![System architecture: vision, decision, motion](docs/images/system.png)

**Vision.** Three modules:

1. A fixed webcam faces the robot's hand row and reads every standing tile by normalized
   cross-correlation template matching (34 tile faces plus flowers, three scales, also
   rotated by 180°). A projective fit along the row maps each slot to its image position.
   The number of standing tiles tells whose turn it is.
2. The eye-in-hand camera of the arm takes a top view of the row. A one-image calibration
   (radial distortion plus a similarity transform, fitted on a printed guide with 40 marks,
   RMS 0.2 mm) turns the tile tops into slot positions in millimeters, with quality checks
   on width, straightness, pitch and scale.
3. From a photo pose above the discard area, the eye-in-hand camera finds each new discard by
   shape, labels it by template matching, assigns it to a seat by its angle, and accepts
   it only when two consecutive images agree.

**Decision.** The policy uses the shanten number σ(H), the number of tile changes that the
hand H needs to become ready, and the effective tiles ε(H), the unseen copies of every tile
that would lower σ:

```math
\sigma(H) = 2n - \max_{D} \left[\, 2g + \min(t,\, n-g) + a \,\right]
```

```math
\varepsilon(H) = \sum_{x:\; \sigma(H+x) < \sigma(H)} r(x), \qquad r(x) = 4 - c_H(x) - c_S(x)
```

D runs over the ways of splitting the concealed tiles into g melds, t partial melds and
a ∈ {0, 1} pairs, and n is the number of melds still needed. r(x) counts the copies of x that
are neither in the hand nor among the tiles already seen. On its own turn the robot discards

```math
d^{\ast} = \arg\min_{d \in H} \left( \sigma(H-d),\; -\varepsilon(H-d),\; v(d) \right)
```

in lexicographic order, where the keep value v(d) makes honors go first, then terminals.
The tile order breaks any remaining tie. It claims a discard with a chow or a pong only if
the hand H′ after the claim and its best discard is strictly better than passing:

```math
\left( \sigma(H'),\, -\varepsilon(H') \right) \prec \left( \sigma(H),\, -\varepsilon(H) \right)
```

A win is declared at once. Before a pong or a chow the robot waits for a claim window, so
that a player with a higher-priority claim (a win outranks a pong, a pong outranks a chow)
can take the tile first. During the chow window the eye-in-hand camera watches the claimed
tile, and the chow is cancelled if another player takes it. The report lists the events of the
test game (Table I) and the ranking behind one of the robot's discards (Table IV).

**Motion.** Four motion primitives carry out the decisions. They are a pick-and-tilt discard,
a push (the push height is chosen so that a tile tips over instead of sliding), a nod, and a
clap, all built from TM `PTP` and `Line` commands sent through the TM ROS 2 driver. After
each motion the program waits until the reported tool pose is within 0.5 mm and 0.5° of the
target.

## Results

From the logs of 14 recorded games (see the report for details):

- We designed a test game to validate vision, decision and motion. It fixes only the
  robot's starting hand and replacement tiles and the other players' discards and their
  order, so that the robot meets a pass, a chow, a pong and a win, and correct play wins.
  The results therefore measure each part rather than the win rate.
- The robot declared a win in 11 games and completed the reveal and the score in 10 of them.
  In the other one (G3) the program stopped right after the win.
- In all ten test games that reached the win, the robot made exactly the expected decisions,
  and an offline recomputation from the logged game state reproduced all 94 logged decisions.
- The webcam read all 96 starting tiles of the free starts correctly and accepted all 463
  reads. All 65 tiles that the discard detector accepted had the correct label, 53 of them at
  the first try and 12 after a help request. One of the 65 was a moved tile, not a new discard.
- All 23 tiles discarded by the robot in the games it won landed face up in its own area.
- A game ending in a win took 313 s (median), of which about 85 s was arm motion.
- In 1000 simulated one-player games, our policy was ready within 16 draws in 53.5% of the
  games, against 33.1% for shanten alone and 0% for random discards.

## Repository layout

| Folder | Contents |
|---|---|
| `app/` | main program and game loop (vision, decision, motion), questions to the players |
| `mahjong/` | tiles, rules, shanten, discard and claim policy, scoring, policy simulation |
| `vision/` | webcam hand reader, top-view row locator and calibration, discard detector |
| `robot/` | TM5 driver node, motion primitives, arrival check, dry-run arm |
| `common/` | configuration, per-session layout, screen log |
| `config/` | all tunable values (`mahjongmate.json`) and the camera calibrations |
| `tools/` | lab tools: session setup, calibration, pick test, live view, demo game |
| `tests/` | unit and integration tests (simulated table, recorded images) |
| `data/` | lab logs and results by date, test game files |
| `docs/` | reports, printed placement guides, figures |

## Running it

Python 3 with `numpy`, `opencv-python` and `pytest` (see `requirements.txt`).

Without a robot:

```bash
python -m pytest                                   # the test suite
python tools/demo_script.py                        # play the demo game on a simulated table (messages in Chinese)
python -m mahjong.simulate --games 1000 --seed 1 --out /tmp/sim   # policy simulation
```

At the robot the program moves the arm. The lab PC needs ROS 2 with the TM driver
(`tm_msgs`), the image node of the eye-in-hand camera and `usb_cam` running, plus the
course's `send_script` package (not included here). `lab_env.sh` sets up a terminal. Then

```bash
python3 tools/session_setup.py columns --image data/lab_MMDD/webcam/row_17.png --pos1 left --click
                                    # today's hand row and its webcam points
python3 -m app.main --free          # play from any deal; type YES to start
```

`python3 -m app.main --help` lists the other options (a dry run from saved images, a
prepared start state, typed discards as a backup).

## Team

| Member | Work |
|---|---|
| Kim Hua Pham | program development; on-site testing and debugging; after each lab session, revised the code from the results and planned the next session; final presentation, report and video edit |
| Yun-Ya Shih | on-site robot integration and experimental validation, hand-row and eye-in-hand camera calibration, motion parameter tuning, pick-and-place and tile-reveal testing, hardware and software troubleshooting, experimental data collection, video recording, and progress presentation |
| Jing-Siang Kang | on-site robot integration and experimental validation, hand-row and eye-in-hand camera calibration, motion parameter tuning, pick-and-place and tile-reveal testing, hardware and software troubleshooting, experimental data collection, video recording, and proposal presentation |

We thank Prof. Li-Chen Fu and the teaching assistants of the course.

## License

[MIT](LICENSE)
