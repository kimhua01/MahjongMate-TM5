#!/usr/bin/env python3
"""Run a written demo game end to end on the laptop (12/11). Nothing moves.

  python3 tools/demo_script.py                        check script_1221, print the turns + times
  python3 tools/demo_script.py --sheet                also write the teammates' Chinese sheet
  python3 tools/demo_script.py --script DIR/script.json
  python3 tools/demo_script.py --script data/demo/lab07/s3_pong.json   a scenario that starts in
                                       the middle of a game ("start" block, app/start_state.py;
                                       "end": "waiting" when it does not end with a win)

Real parts: game engine, policy, main loop, typed discards, arm scripts (FakeArm), tai.
Simulated: the table (tools/table_sim.py: the cameras always read correctly). So this proves
the order of the actions, not the recognition or the arm.

Checks (each one stops with a reason): the expected robot actions of every turn; the robot's
discards = `robot_discards`; the chow tile cannot be ponged (3 of its 4 copies are the
robot's or on the table, so nobody else can hold two); after the hand is ready no later
discard wins or gives a claim; the demo hand rules (no 3m with 2m, 3m not at 15-16, 8p / 6p
not at position 1); every tile at most 4 times.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from app import features, start_state  # noqa: E402
from mahjong.game import Phase  # noqa: E402
from mahjong.policy import effective_tiles  # noqa: E402
from mahjong.tiles import is_flower, max_copies, tile_index, tile_name, tile_name_zh  # noqa: E402
from tools.table_sim import TableSim  # noqa: E402

DEFAULT = os.path.join(HERE, "data", "demo", "script_1221", "script.json")
SEAT = {"L": "left", "A": "across", "R": "right"}
SEAT_ZH = {"L": "上家", "A": "對家", "R": "下家"}
# measured in the lab B log data/lab_1210/game_173234.jsonl
WEBCAM_S = 1.9                # one confirmed webcam snapshot
TOP_IMAGE_S = 4.8             # Vision_DoJob(job1) + image at the top pose


class DemoError(AssertionError):
    pass


def check(ok, why):
    if not ok:
        raise DemoError(why)


def replacements(script) -> list:
    """The robot's flower replacements, in row order of the flowers they replace."""
    return [x for t in script["turns"] if t["do"] == "flower" for x in t["replace"]]


def check_hand(script) -> None:
    if "start" in script:
        check_start(script)
        return
    hand = script["hand"]
    final = list(hand)
    flowers = replacements(script)
    n_out = sum(is_flower(tile_index(t)) for t in hand)
    check(len(flowers) == n_out, "%d flowers in the hand, %d replacements" % (n_out, len(flowers)))
    check(not any(is_flower(tile_index(t)) for t in flowers),
          "a replacement is a flower: not supported in a written script")
    for k, p in zip(flowers, [i for i, t in enumerate(hand) if is_flower(tile_index(t))]):
        final[p] = k
    for name, row in (("start", hand), ("after the flowers", final)):
        check(len(row) == 16, "the hand has %d tiles, need 16" % len(row))
        check(not ("3m" in row and "2m" in row), "%s: 3m and 2m together" % name)
        check("3m" not in row[14:16], "%s: 3m at position 15-16" % name)
        check(row[0] not in ("6p", "8p"), "%s: %s at position 1" % (name, row[0]))
    used = Counter(hand + flowers + [t["tile"] for t in script["turns"] if "tile" in t])
    for t, n in used.items():
        check(n <= max_copies(tile_index(t)), "%s is used %d times" % (t, n))


def check_start(script) -> None:
    """A middle-of-game start: every tile at most 4 times over the row, melds, seen tiles and
    the tiles of the turns."""
    try:
        st = start_state.from_dict(script["start"])
    except (start_state.StartError, ValueError, KeyError) as exc:
        raise DemoError("start block: %s" % exc)
    used = Counter(tile_name(t) for t in st["row"] if t is not None)
    for t, n in enumerate(st["visible"]):
        used[tile_name(t)] += n
    used.update(t["tile"] for t in script["turns"] if "tile" in t)
    for t, n in used.items():
        check(n <= max_copies(tile_index(t)), "%s is used %d times" % (t, n))


class Run:
    def __init__(self, script, speed_step=None, changes=None):
        self.script = script
        start = start_state.from_dict(script["start"]) if "start" in script else None
        hand = None if start else [tile_index(t) for t in script["hand"]]
        self.sim = TableSim(hand, speed_step=speed_step, changes=changes, flowers=True,
                            start=start)
        self.person_s = script["person_s"]
        self.camera_s = self.people_s = 0.0
        self.sim.loop.relocate = self.top_look
        self.top_pose = self.sim.cfg.get_vector("vision.top.pose", 6)
        self.log, self.robot_discards = [], []
        self.ready = False

    # ---- the simulated camera work -------------------------------------------------------
    def top_look(self, standing, ignore=()):
        check(set(standing) == set(self.sim.row) - set(ignore), "TM look expects %s, on the table %s"
              % (sorted(standing), sorted(self.sim.row)))
        self.sim.arm.ptp(self.top_pose)
        self.camera_s += TOP_IMAGE_S
        return "simulated"

    def step(self):
        n = len(self.sim.loop.actions_done)
        self.camera_s += WEBCAM_S
        status = self.sim.step()
        new = self.sim.loop.actions_done[n:]
        for a in new:
            check(a["done"], "%s not done: %s" % (a["kind"], a.get("why")))
            self.log.append(a["kind"])
            if a["kind"] == "discard":
                self.robot_discards.append(tile_name(self._discarded(a["positions"][0])))
        check("CHECK" not in status, "CHECK: %s" % status)
        return new, status

    def _discarded(self, pos):
        return self.sim.row[pos]

    def people(self, what):
        self.people_s += self.person_s[what]

    def clear(self, action):
        """The teammates take the pushed / picked tiles away."""
        self.sim.take_away(action["positions"])

    # ---- one turn ------------------------------------------------------------------------
    def turn(self, t):
        sim, t0 = self.sim, (self.sim.arm.sim_time_s, self.camera_s, self.people_s)
        acts, positions = [], []
        if t["do"] == "flower":
            acts, _ = self.step()                  # all flowers in one push
            check(sim.game.phase == Phase.FLOWER, "no flower is out")
            positions = sorted(sim.game.flower["slots"])
            sim.take_away(positions)
            self.people("clear")
            new, _ = self.step()                   # waits for the replacements
            check(not new, "unexpected action while waiting for the replacements")
            for k, (pos, tile) in enumerate(zip(positions, t["replace"]), 1):
                check(sim.game.phase == Phase.FLOWER, "the flower phase ended too early")
                sim.put(pos, tile)
                self.people("replace")
                new, _ = self.step()
                check(not new, "unexpected action after replacement %d" % k)
            check(sim.game.phase == Phase.WAITING, "the flower phase did not end")
        elif t["do"] == "discard":
            tile, seat = tile_index(t["tile"]), SEAT[t["seat"]]
            if self.ready and "reveal" not in t["expect"]:
                self.check_no_interest(tile, seat)
            if "chow" in t["expect"] and not t.get("allow_pong"):
                self.check_no_pong(tile)
            sim.type("%s %s" % (t["tile"], t["seat"]))
            self.people("discard")
            new, _ = self.step()
            acts += new
            if t.get("cancel"):
                check(sim.game.phase == Phase.CLAIM_WINDOW,
                      "%s: the robot does not want it, nothing to cancel" % t["tile"])
                sim.type("x")
                new, _ = self.step()
                acts += new
            elif sim.game.phase == Phase.CLAIM_WINDOW:
                wait = sim.game.pending["deadline"] - sim.clock        # 3 s pong, 8 s chow
                sim.clock += wait
                self.camera_s += wait
                new, _ = self.step()
                acts += new
                claim = new[0]
                positions += claim["positions"]
                self.clear(claim)
                self.people("clear")
                new, _ = self.step()
                acts += new
            for a in acts:
                if a["kind"] == "discard":
                    positions += a["positions"]
                    self.clear(a)
                    new, _ = self.step()           # the gap is confirmed
                    check(not new, "unexpected action after the discard")
        elif t["do"] == "draw":
            positions.append(sim.draw(t["tile"]))
            self.people("draw")
            acts, _ = self.step()
            for a in list(acts):
                if a["kind"] == "discard":
                    positions += a["positions"]
                    self.clear(a)
                    new, _ = self.step()
                    check(not new, "unexpected action after the discard")
        kinds = [a["kind"] for a in acts]
        check(kinds == t["expect"], "turn %s: the robot did %s, expected %s"
              % (json.dumps(t, ensure_ascii=False), kinds, t["expect"]))
        if not self.ready and sim.game.phase == Phase.WAITING and sim.game.melds:
            s, eff = effective_tiles(sim.game.concealed(), sim.game.n_exposed,
                                     sim.game.visible)
            self.ready = s == 0
            self.waits = [tile_name(x) for x in eff]
        arm, cam, ppl = (b - a for a, b in zip(t0, (sim.arm.sim_time_s, self.camera_s,
                                                    self.people_s)))
        return dict(turn=t, kinds=kinds, positions=positions, robot_s=arm + cam, people_s=ppl)

    def check_no_pong(self, tile):
        g = self.sim.game
        known = g.concealed()[tile] + g.visible[tile] + 1
        check(g.concealed()[tile] < 2, "the robot itself could pong %s" % tile_name(tile))
        check(known >= 3, "chow tile %s: only %d copies known, another player could pong it"
              % (tile_name(tile), known))

    def check_no_interest(self, tile, seat):
        from mahjong.policy import Action, decide_claim
        g = self.sim.game
        vis = list(g.visible)
        vis[tile] += 1
        d = decide_claim(g.concealed(), g.n_exposed, vis, tile, seat)
        check(d.kind == Action.PASS, "ready, but %s from %s would be %s"
              % (tile_name(tile), seat, d.kind))

    def play(self):
        check_hand(self.script)
        turns = []
        for t in self.script["turns"]:
            r = self.turn(t)
            r["discards"] = list(self.robot_discards)
            turns.append(r)
        check(self.robot_discards == self.script["robot_discards"],
              "the robot discarded %s, the script says %s" % (self.robot_discards,
                                                              self.script["robot_discards"]))
        end = self.script.get("end", "game_over")
        want = {"game_over": Phase.GAME_OVER, "waiting": Phase.WAITING}[end]
        check(self.sim.game.phase == want, "the game ends in %s, the script says %s"
              % (self.sim.game.phase, end))
        self.turns = turns
        return turns


class AutoRun(Run):
    """The same script without any typed line (12/16): the simulated teammates play by
    the arm only; the TM camera (real detector, app/auto_center.py) sees the discards.
    `early`: a discard is laid down right after the robot's last action, before the next TM
    image. `pong_after_s`: the other seat takes the cancelled tile this long after the robot
    has seen it (None = 3 s after it was laid down, before the robot has seen it twice)."""
    MAX_STEPS = 40

    def __init__(self, script, speed_step=3, early=False, pong_after_s=3.0):
        self.script, self.early, self.pong_after_s = script, early, pong_after_s
        start = start_state.from_dict(start_state.start_block(script))
        needs = features.from_script(script)
        self.sim = TableSim(None, speed_step=speed_step, flowers=needs.get("flowers", False),
                            start=start, auto=True, changes={
                                "vision.auto_center.meld_zones": needs.get("meld_zones", False)})
        self.person_s = script["person_s"]
        self.camera_s = self.people_s = 0.0
        self.sim.loop.relocate = self.top_look
        self.top_pose = self.sim.cfg.get_vector("vision.top.pose", 6)
        self.log, self.robot_discards, self.ready, self.lines = [], [], False, []

    def top_look(self, standing, ignore=()):
        self.sim.clock += TOP_IMAGE_S
        return super().top_look(standing, ignore)

    def people(self, what):
        self.sim.clock += 0.0 if self.early else self.person_s[what]

    def until(self, done, what) -> list:
        acts = []
        for _ in range(self.MAX_STEPS):
            new, _ = self.step()
            acts += new
            for a in new:                      # the arm stands again: the teammates clear
                if a["kind"] in ("discard", "chow", "pong", "flower"):
                    self.clear(a)
            if done(acts):
                return acts
        raise DemoError("%s: not done after %d looks (%s)" % (what, self.MAX_STEPS,
                                                             self.sim.status()))

    def play(self):
        check_hand(self.script)
        for t in self.script["turns"]:
            self.lines.append(self.auto_turn(t))
        check(self.robot_discards == self.script["robot_discards"], "the robot discarded %s, the "
              "script says %s" % (self.robot_discards, self.script["robot_discards"]))
        want = {"game_over": Phase.GAME_OVER, "waiting": Phase.WAITING}[
            self.script.get("end", "game_over")]
        check(self.sim.game.phase == want, "the game ends in %s" % self.sim.game.phase)
        check(self.sim.typed_lines == 0, "%d typed lines" % self.sim.typed_lines)
        return self.lines

    def auto_turn(self, t) -> dict:
        sim, g, t0 = self.sim, self.sim.game, self.sim.now()
        n_ev, n_end = len(sim.events), len(t["expect"])
        if t["do"] == "flower":
            acts = self.until(lambda a: len(a) == 1, "flowers")
            for pos, tile in zip(sorted(g.flower["slots"]), t["replace"]):
                self.people("replace")
                sim.put(pos, tile)
            acts += self.until(lambda a: g.phase == Phase.WAITING, "replacements")
        elif t["do"] == "draw":
            self.people("draw")
            sim.draw(t["tile"])
            acts = self.until(lambda a: len(a) >= n_end and g.phase in (
                Phase.WAITING, Phase.GAME_OVER), "draw")
        else:
            acts = self.discard_turn(t, n_end, n_ev)
        kinds = [a["kind"] for a in acts]
        check(kinds == t["expect"], "turn %s: the robot did %s" % (t, kinds))
        ev = [(e["at"] - t0, e["event"]) for e in sim.events[n_ev:]]
        return dict(turn=t, kinds=kinds, seconds=sim.now() - t0, events=ev)

    def discard_turn(self, t, n_end, n_ev) -> list:
        sim, g = self.sim, self.sim.game
        self.people("discard")
        sim.table.put(t["tile"], t["seat"])
        seen = lambda: any(e["event"] == "discard_seen" for e in sim.events[n_ev:])  # noqa: E731
        if t.get("cancel"):
            def pong():                        # 對家 takes the tile and lays 3 at its wall
                sim.table.take(t["tile"], t["seat"])
                sim.table.melds.append([t["tile"]] * 3)
            if self.pong_after_s is None:
                sim.later(3.0, pong)
            else:
                acts = self.until(lambda a: seen() and g.pending is not None, "window")
                sim.later(self.pong_after_s, pong)
            looks = []
            return self.until(lambda a: looks.append(1) or (
                len(looks) >= 6 and g.phase == Phase.WAITING and not sim.plan), "cancel")
        acts = self.until(lambda a: len(a) >= n_end and g.phase in (
            Phase.WAITING, Phase.GAME_OVER), "discard %s" % t["tile"])
        if acts and acts[0]["kind"] in ("chow", "pong"):
            sim.table.take(t["tile"], t["seat"])     # the claimed tile goes to tile 17
        return acts


OLD = {"robot.wait_mode": "fixed", "pick.release_z": 129.1}       # how lab B ran on 12/10
VARIANTS = (("12/10 speeds (30 %, 80 mm/s, fixed waits)", 1, OLD),
            ("new S1 (30 %, 80 mm/s, arrival wait)", 1, None),
            ("new S2 (40 %, 150 mm/s, picks blended)", 2, None),
            ("new S3 (50 %, 200 mm/s, picks blended)", 3, None))


def times(script):
    out = []
    for name, step, changes in VARIANTS:
        turns = Run(script, step, changes).play()
        out.append((name, sum(t["robot_s"] for t in turns), sum(t["people_s"] for t in turns)))
    return out


def meld_line_max(cfg) -> int:
    """Flat tiles in one line beyond tile 17 before a second line starts."""
    return cfg.get("layout.meld_line_max", dict)[cfg.get("layout.meld_area", str)]


def mmss(s):
    return "%d:%02d" % (int(round(s)) // 60, int(round(s)) % 60)


# ---- the teammates' sheet ---------------------------------------------------------------------
def start_lines(s, zh) -> list:
    st = start_state.from_dict(s["start"])
    row = st["row"]
    L = ["【開始前】這個情境從牌局中間開始。機器人的牌排（第 1 格離底座最遠）：", ""]
    cells = ["%d:%s" % (p, "空" if row[p - 1] is None else zh(tile_name(row[p - 1])))
             for p in range(1, 18)]
    for a in range(0, 17, 6):
        L.append("  " + "  ".join(cells[a:a + 6]))
    if st["melds"]:
        L.append("")
        L.append("第 17 格旁邊（吃碰區）平放：" + "；".join(
            "%s %s" % ({"chow": "吃", "pong": "碰"}[k], " ".join(zh(tile_name(t)) for t in ts))
            for k, ts in st["melds"]))
    seen = s["start"].get("seen", [])
    if seen:
        L.append("桌子中間已經打出的牌（放在中間，不要放在放牌點）：" + "、".join(zh(t) for t in seen))
    L.append("機器人下一張摸的牌放第 %d 格。" % st["draw_position"])
    L.append("開始指令（終端機 3）：python3 -m app.main --start %s" % s["_path"])
    return L


def sheet(run, timing) -> str:
    zh = lambda t: "%s(%s)" % (tile_name_zh(tile_index(t)), t)      # noqa: E731
    s = run.script
    L = ["MahjongMate 流程表 %s（" % s["name"] + "由 tools/demo_script.py 產生，請不要手改）", "",
         "座位：對家＝東（莊家）、上家＝南、機器人＝西、下家＝北。",
         "其他三家如果有花牌，請貼著自己牌牆的內側平放（和吃碰的牌一樣），不要放到中間。",
         "手臂回到拍照姿勢、停住以後，才把牌放進機器人的牌排，或拿走推倒的牌。",
         "機器人吃、碰的牌：一組 3 張平放成一排，放在第 17 格外側約 1 cm（靠底座那一側），和牌排"
         "同一直線。",
         "下一組放在緊鄰的下一排（靠桌子中間那一側）。花牌自己一排（一排最多 %d 張）。"
         % meld_line_max(run.sim.cfg),
         "這些牌請不要放在牌排的正面（webcam 那一側）或背面（推倒的牌會倒在那裡）。",
         "手牌中間的空格請留著，不要把牌推在一起。機器人摸的牌可以放進任何空格，"
         "但是吃、碰推倒過的格子除外。",
         "機器人打出的牌，請往旁邊移開放牌點，留在機器人自己那一區（不要放進別家的區域）。",
         "打完 YES 以後不用看螢幕，也不用打字：別家的牌由 TM 相機自己看。",
         "每次都等手臂停在拍照姿勢再出牌。牌平放在自己那一家的區域中間，正面朝上，離其他牌 2 cm 以上，"
         "手馬上離開。大約 10 秒後機器人會有動作（點頭 = 不要）。",
         "機器人要吃的時候會多等 8 秒，讓別家有時間碰。別家要碰：牌打出後 10 秒內把它拿走。"
         "手臂已經開始推牌，就來不及碰了。",
         "夾爪開合兩次 = 程式看不清楚。出牌的時候：把剛出的牌擺正，跟其他牌分開一點，手離開。"
         "補牌、摸牌的時候：把機器人那格的牌站好、貼齊，手離開。程式會自己再看，不用按 Enter。",
         ""]
    if "start" in s:
        L += start_lines(s, zh)
    else:
        L += ["【開始前】機器人的 16 張牌，從第 1 格（離底座最遠）到第 16 格：", ""]
        for a in range(0, 16, 8):
            L.append("  " + "  ".join("%d:%s" % (k + 1, zh(s["hand"][k]))
                                      for k in range(a, min(a + 8, 16))))
        L += ["", "第 17 格留空。"]
    L += ["", "先準備好這些牌（照順序放在手邊）：",
          "  補花：" + ("、".join(zh(t) for t in replacements(s)) or "沒有"),
          "  別家出牌：" + "、".join("%s %s" % (SEAT_ZH[t["seat"]], zh(t["tile"]))
                                  for t in s["turns"] if t["do"] == "discard"),
          "  機器人摸牌：" + "、".join(zh(t["tile"]) for t in s["turns"] if t["do"] == "draw"),
          "", "【流程】一行一個回合", ""]
    n_disc = 0
    for k, r in enumerate(run.turns, 1):
        t = r["turn"]
        if t["do"] == "flower":
            ps = r["positions"]
            txt = ("開始補花，順序：對家（莊家）→ 上家 → 機器人 → 下家。機器人會自己一次推倒"
                   "所有花牌：%s → 請把花牌平放到第 17 格外側（自己一排）。輪到機器人補花時，再放：%s"
                   "（先放哪一張都可以）" % (
                       "、".join("第 %d 格 %s" % (p, zh(s["hand"][p - 1])) for p in ps),
                       "、".join("%s 直立放進第 %d 格" % (zh(x), p)
                                for p, x in zip(ps, t["replace"]))))
        elif t["do"] == "discard":
            txt = "%s 打 %s → " % (SEAT_ZH[t["seat"]], zh(t["tile"]))
            if t["expect"] == ["nod"]:
                txt += "機器人點頭（不要）"
            elif t.get("cancel"):
                txt += ("10 秒內對家碰走這張，3 張平放在對家牌牆的內側、貼著牆 → 機器人不動"
                        "（等大約 10 秒再出下一張）")
            elif t["expect"] == ["reveal"]:
                txt += "機器人胡牌，推倒 %d 張手牌，螢幕顯示台數" % len(
                    run.sim.loop.actions_done[-1]["positions"])
            else:
                name = {"chow": "吃", "pong": "碰"}[t["expect"][0]]
                a, b, d = r["positions"]
                txt += ("機器人%s，推倒第 %d、%d 格（先不要拿），接著打出 %s（第 %d 格）→ 手臂"
                        "停住以後，請把這 2 張和 %s 在第 17 格外側平放成一排"
                        % (name, a, b, zh(s["robot_discards"][n_disc]), d, zh(t["tile"])))
                n_disc += 1
        elif t["expect"] == ["discard"]:
            txt = ("機器人摸牌：請把 %s 直立放進第 %d 格 → 機器人打出 %s（第 %d 格）"
                   % (zh(t["tile"]), r["positions"][0], zh(s["robot_discards"][n_disc]),
                      r["positions"][1]))
            n_disc += 1
        else:
            txt = ("機器人摸牌：請把 %s 直立放進第 %d 格 → 機器人自摸，推倒 %d 張手牌，"
                   "螢幕顯示台數" % (zh(t["tile"]), r["positions"][0],
                                     len(run.sim.loop.actions_done[-1]["positions"])))
        L.append("%2d. %s" % (k, txt))
    L += ["", "【時間估計】專案速度 100 %，人的時間是估計值，不含攝影、講解和別家補花", ""]
    for name, rob, ppl in timing:
        L.append("  %-42s 機器人 %s，人 %s，合計 %s" % (name, mmss(rob), mmss(ppl),
                                                    mmss(rob + ppl)))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=DEFAULT)
    ap.add_argument("--sheet", action="store_true", help="write sheet_zh.txt next to the script")
    ap.add_argument("--auto", action="store_true", help="also play it without any typed line: "
                    "simulated TM images, real detector (laptop only, needs the 12/15 images)")
    args = ap.parse_args(argv)
    with open(args.script, encoding="utf-8") as fp:
        script = json.load(fp)
    script["_path"] = os.path.relpath(os.path.abspath(args.script), HERE)
    try:
        run = Run(script, 3)
        run.play()
        timing = times(script)
    except DemoError as exc:
        print("DEMO SCRIPT FAILS: %s" % exc, file=sys.stderr)
        return 1
    text = sheet(run, timing)
    print(text)
    print("waits when ready: %s; tai: %s" % (", ".join(getattr(run, "waits", [])) or "-",
                                             " / ".join(x for x in run.sim.said if "合計" in x)))
    if args.auto:
        try:
            for t in AutoRun(script, 2).play():
                print("auto %-4s %-22s %3.0f s  %s" % (
                    t["turn"].get("tile", "-"), " + ".join(t["kinds"]) or "nothing", t["seconds"],
                    ", ".join("%s %.0f" % (e, at) for at, e in t["events"]
                              if e in ("discard_seen", "claimed_tile_taken", "meld_seen",
                                       "meld_not_read"))))
        except DemoError as exc:
            print("AUTO RUN FAILS: %s" % exc, file=sys.stderr)
            return 1
        print("typed lines after YES: 0")
    if args.sheet:
        name = ("sheet_zh.txt" if os.path.basename(args.script) == "script.json"
                else os.path.splitext(os.path.basename(args.script))[0] + "_sheet_zh.txt")
        path = os.path.join(os.path.dirname(os.path.abspath(args.script)), name)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(text)
        print("saved %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
