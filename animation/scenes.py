"""Editable 8-scene documentary choreography on a 1080 × 1350 canvas.

Every time below is in seconds on the 30 fps timeline. Scenes receive local time
(seconds since the scene started) and draw onto a fresh paper-coloured canvas.
Transitions blend the previous scene's final state into the next one, so there
are no hard cuts except the deliberate freeze at FREEZE.
"""
from functools import lru_cache
from math import floor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

SIZE = (1080, 1350)
PAPER = (245, 242, 233)
INK = (24, 23, 20)
GREY = (98, 93, 83)
SOFT = (150, 144, 132)
LINE = (208, 201, 187)
AMBER = (168, 92, 16)
X, RIGHT = 90, 990

STIMULUS_FPS = 15            # two video frames per stimulus frame at 30 fps: no pulldown judder
FREEZE = 6.5                 # uninterrupted motion before the freeze
STATIC = 10.0                # single-frame Static CNN explanation & temporal motivation (3.5s freeze hold)
NETWORK = 19.0               # temporal processing: ConvLSTM & 3D CNN (9.0s Static scene)
COMPARISON = 28.0            # four-way decoder comparison (9.0s Network scene)
ABLATION = 37.0              # temporal shuffling across all 3 temporal decoders (9.0s Comparison scene)
SPEED = 46.5                 # unseen 4 px/frame horizontal speed (9.5s Ablation scene)
OCR = 55.5                   # final recognition results + IoU vs char accuracy + attribution (9.0s Speed scene)
CREDITS = 62.5
DURATION = 68
OPENING_FRAMES = round(FREEZE * STIMULUS_FPS)
FONT_DIR = Path(__file__).with_name("fonts")
NAMES = {"static": "Static CNN", "convlstm": "CNN + ConvLSTM", "cnn3d": "3D CNN",
         "classical": "Classical shift-and-subtract", "ground_truth": "Ground-truth masks"}
ROWS = ("static", "convlstm", "cnn3d", "classical")


def ease(t, start=0, end=1):
    p = min(1, max(0, (t - start) / (end - start)))
    return p*p*(3 - 2*p)


def mix(a, b, p):
    return a + (b - a)*p


def fade(color, p):
    return tuple(round(mix(a, b, p)) for a, b in zip(PAPER, color))


@lru_cache
def font(size, style):
    files = {"regular": "Inter-Variable.ttf", "medium": "Inter-Variable.ttf",
             "bold": "Inter-Variable.ttf", "italic": "Inter-Italic-Variable.ttf",
             "mono": "IBMPlexMono-Regular.ttf", "monob": "IBMPlexMono-Medium.ttf"}
    face = ImageFont.truetype(str(FONT_DIR / files[style]), size)
    weight = {"regular": 400, "medium": 520, "bold": 640, "italic": 400}.get(style)
    if weight is not None:
        values = []
        for axis in face.get_variation_axes():
            name = axis["name"].decode() if isinstance(axis["name"], bytes) else str(axis["name"])
            if "eight" in name:
                values.append(weight)
            elif "ptical" in name:
                values.append(min(axis["maximum"], max(axis["minimum"], size / 2)))
            else:
                values.append(axis["default"])
        face.set_variation_by_axes(values)
    return face


class Canvas:
    def __init__(self, film):
        self.film = film
        self.image = Image.new("RGB", SIZE, PAPER)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, pos, value, size, color=INK, style="regular", anchor="lt", alpha=1):
        if alpha > 0.002 and value:
            self.pen.text(pos, value, font=font(size, style), fill=fade(color, alpha), anchor=anchor)

    def line(self, points, color=LINE, width=2):
        self.pen.line(points, fill=color, width=width)

    def arrow(self, x1, x2, y, color, progress=1):
        if progress <= 0:
            return
        end = round(mix(x1, x2, progress))
        self.line((x1, y, end, y), fade(color, min(1, progress*2)), 3)
        if progress >= 1:
            self.line((end-9, y-6, end, y, end-9, y+6), color, 3)

    def tile(self, key, x, y, w, *, color=INK, alpha=1, reveal=1, transparent=False):
        if alpha <= 0 or reveal <= 0:
            return
        w = round(w)
        h = round(w*.4)
        if transparent:
            binary = Image.fromarray(self.film.tiles[key].astype("uint8")*255).resize((w, h), Image.Resampling.NEAREST)
            if reveal < 1:
                binary = binary.crop((0, 0, max(1, round(w*reveal)), h))
            ink = Image.new("RGB", binary.size, fade(color, alpha))
            self.image.paste(ink, (round(x), round(y)), binary)
            return
        tile = self.film.tile(key, color).resize((w, h), Image.Resampling.NEAREST)
        if alpha < 1:
            tile = Image.blend(Image.new("RGB", tile.size, PAPER), tile, alpha)
        if reveal < 1:
            tile = tile.crop((0, 0, max(1, round(w*reveal)), h))
        self.image.paste(tile, (round(x), round(y)))

    def heading(self, title, subtitle=None, alpha=1, sub_alpha=None):
        self.text((X, 150), title, 62, INK, "bold", alpha=alpha)
        if subtitle:
            self.text((X, 242), subtitle, 28, GREY, alpha=alpha if sub_alpha is None else sub_alpha)


class Film:
    def __init__(self, opening, speed4_opening, target, order, masks, scores, count, parameters, ocr_data):
        self.tiles = {("opening", i): v for i, v in enumerate(opening)}
        self.tiles.update({("speed4_stim", i): v for i, v in enumerate(speed4_opening)})
        self.tiles.update({("frame", i): v for i, v in enumerate(opening[-8:])})
        self.tiles["target"] = target
        for variant, outputs in masks.items():
            self.tiles.update({(variant, model): mask for model, mask in outputs.items()})
        self.order = tuple(int(i) for i in order)
        self.scores, self.count, self.parameters, self.ocr_data = scores, count, parameters, ocr_data
        self._ends = {}

    @lru_cache(maxsize=512)
    def tile(self, key, color):
        binary = Image.fromarray(self.tiles[key].astype("uint8")*255)
        return ImageOps.colorize(binary, PAPER, color)

    def end_state(self, name):
        """Final frame of a scene, used as the start of the next crossfade."""
        if name not in self._ends:
            c = Canvas(self)
            if name == "static":
                self.static_scene(c, NETWORK-STATIC)
            elif name == "network":
                self.network(c, COMPARISON-NETWORK, show_mask=False)
            elif name == "comparison":
                self.comparison(c, ABLATION-COMPARISON)
            elif name == "ablation":
                self.ablation(c, SPEED-ABLATION)
            elif name == "speed":
                self.speed_scene(c, OCR-SPEED)
            self._ends[name] = c.image
        return self._ends[name]

    def crossfade(self, c, previous, p):
        if p < 1:
            c.image = Image.blend(self.end_state(previous), c.image, p)
            c.pen = ImageDraw.Draw(c.image)

    def draw(self, t):
        c = Canvas(self)
        if t < STATIC:
            self.opening(c, t)
        elif t < NETWORK:
            self.static_scene(c, t-STATIC)
        elif t < COMPARISON:
            local = t-NETWORK
            self.network(c, local)
            self.crossfade(c, "static", ease(local, 0, .75))
        elif t < ABLATION:
            local = t-COMPARISON
            self.comparison(c, local)
            if local < 1.0:
                self.crossfade(c, "network", ease(local, 0, 1.0))
                self.comparison_mask(c, local, transparent=True)
        elif t < SPEED:
            local = t-ABLATION
            self.ablation(c, local)
            self.crossfade(c, "comparison", ease(local, 0, .75))
        elif t < OCR:
            local = t-SPEED
            self.speed_scene(c, local)
            self.crossfade(c, "ablation", ease(local, 0, .75))
        else:
            local = t-OCR
            self.ocr_scene(c, local)
            self.crossfade(c, "speed", ease(local, 0, .75))
        return c.image

    # ---------------------------------------------------------------- 1 & 2: opening + freeze (0.0 - 10.0s)
    def opening(self, c, t):
        index = min(OPENING_FRAMES-1, floor(t*STIMULUS_FPS + 1e-7))
        leave = 1-ease(t, STATIC-.5, STATIC-.02)
        ask = ease(t, .15, .7)*(1-ease(t, FREEZE, FREEZE+.32))
        again = ease(t, FREEZE+.25, FREEZE+.7)*leave
        c.text((540, 300), "Can you read this?", 56, INK, "bold", "mt", ask)
        c.text((540, 300), "Now, can you?", 56, INK, "bold", "mt", again)
        c.text((540, 900), "Watch the box, not individual dots.", 27, GREY, anchor="mt",
               alpha=ease(t, 1.8, 2.5)*(1-ease(t, FREEZE-.05, FREEZE+.2)))
        c.text((540, 900), "One frame. The letters vanish.", 27, GREY, anchor="mt",
               alpha=ease(t, FREEZE+.8, FREEZE+1.3)*leave)
        c.text((RIGHT-30, 452), "PAUSED", 20, AMBER, "monob", "rb",
               alpha=ease(t, FREEZE, FREEZE+.15)*leave)
        if t < STATIC-.01:
            tile_alpha = ease(t, 0.0, 0.45)
            c.tile(("opening", index), 60, 465, 960, alpha=tile_alpha)
            c.pen.rectangle((59, 464, 1020, 849), outline=fade(LINE, tile_alpha*leave), width=2)

    # ---------------------------------------------------------------- 3: single-frame Static CNN control (10.0 - 19.0s, 9.0s)
    def static_scene(self, c, t):
        move = ease(t, 0, 1.05)
        c.heading("Why a single frame fails.",
                  f"Single-frame control · Static CNN ({self.parameters['static']:,} parameters)",
                  ease(t, .25, .9))
        # Frozen frame glides from center to left input slot
        fx = mix(60, X, move)
        fy = mix(465, 344, move)
        fw = mix(960, 260, move)
        c.tile(("opening", OPENING_FRAMES-1), fx, fy, fw)
        c.pen.rectangle((round(fx)-1, round(fy)-1, round(fx+fw), round(fy+fw*.4)),
                        outline=fade(LINE, 1), width=2)
        c.text((X, 462), "Frame 8 only", 22, GREY, alpha=ease(t, .6, 1.15))

        a1 = ease(t, 1.0, 1.55)
        c.arrow(X+274, X+338, 396, SOFT, ease(t, .85, 1.35))
        c.pen.rectangle((442, 344, 622, 448), outline=fade(LINE, a1), fill=PAPER, width=2)
        c.text((532, 384), "Static", 24, INK, "medium", "mm", a1)
        c.text((532, 414), "2D CNN", 24, INK, "medium", "mm", a1)
        c.arrow(636, 686, 396, AMBER, ease(t, 1.35, 1.85))

        a2 = ease(t, 1.75, 2.35)
        c.tile(("ordered8", "static"), 700, 340, 290, reveal=a2)
        c.text((700, 462), f"Actual output · IoU {self.scores['standard', 'static', 'ordered8']:.3f}",
               22, GREY, alpha=a2)

        # Statistical & visual explanation
        a3 = ease(t, 2.45, 3.1)
        c.line((X, 526, RIGHT, 526), fade(LINE, a3))
        c.text((X, 560), "Every still has identical dot density inside", 28, INK, "medium", alpha=a3)
        c.text((X, 598), "and outside the letters.", 28, INK, "medium", alpha=a3)
        c.text((X, 654), "Without motion, a single frame carries zero glyph signal.", 25, GREY, alpha=a3)
        c.text((X, 692), "The Static CNN learns only where words tend to sit (prior: 0.279).",
               25, GREY, alpha=a3)

        # Metrics pill box
        a4 = ease(t, 3.3, 3.95)
        c.line((X, 766, RIGHT, 766), fade(LINE, a4))
        c.text((X, 800), "Mean mask IoU", 23, GREY, alpha=a4)
        c.text((X, 834), f"{self.scores['standard', 'static', 'ordered8']:.3f}", 44, INK, "monob", alpha=a4)
        c.text((430, 800), "Exact recognition (all engines)", 23, GREY, alpha=a4)
        c.text((430, 834), "0.0%", 44, AMBER, "monob", alpha=a4)

        # Transition motivation into temporal models
        a5 = ease(t, 4.4, 5.2)
        c.line((X, 940, RIGHT, 940), fade(LINE, a5))
        c.text((X, 982), "To see the letters, a network must", 36, INK, "bold", alpha=a5)
        c.text((X, 1030), "compare frames across time.", 36, AMBER, "bold", alpha=a5)

    # ---------------------------------------------------------------- 4: temporal network (19.0 - 28.0s, 9.0s)
    def network(self, c, t, show_mask=True):
        c.text((X, 140), "Could a tiny network", 56, style="bold", alpha=ease(t, .2, .8))
        c.text((X, 206), "learn to see through time?", 56, style="bold", alpha=ease(t, .35, .95))
        c.text((X, 300), "ConvLSTM vs 3D CNN · trained from scratch", 26, GREY, alpha=ease(t, .7, 1.25))
        c.text((RIGHT, 300), f"{self.parameters['convlstm']:,} params", 26, AMBER, "monob", "rt",
               ease(t, .85, 1.45))
        for i in range(8):
            x = X + 115*i
            a = ease(t, .55 + i*.06, 1.05 + i*.06)
            c.tile(("frame", i), x, 387 + 16*(1-a), 95, alpha=a)
            c.text((x+48, 440), f"{i+1:02}", 20, GREY, "mono", "mt", a)
            lane = ease(t, 1.3 + i*.11, 1.7 + i*.11)
            c.line((x+48, 476, x+48, mix(476, 632, lane)), fade(AMBER, lane), 2)
            state = ease(t, 1.9 + i*.21, 2.3 + i*.21)
            color = fade(AMBER, state)
            c.pen.rectangle((x+19, 632, x+77, 682), outline=color, width=2)
            c.text((x+48, 645), f"h{i+1}", 20, AMBER, "mono", "mt", state)
            if i < 7:
                c.arrow(x+77, x+134, 657, AMBER, ease(t, 2.1 + i*.21, 2.45 + i*.21))
        a = ease(t, 1.15, 1.65)
        c.pen.rectangle((X, 508, RIGHT, 572), outline=fade(LINE, a), fill=PAPER, width=2)
        c.text((540, 540), "Shared spatial encoder", 26, GREY, anchor="mm", alpha=a)
        c.text((X, 712), "ConvLSTM passes a hidden state across all 8 frames;", 25, GREY,
               alpha=ease(t, 2.3, 2.9))
        c.text((X, 748), f"a smaller 3D CNN ({self.parameters['cnn3d']:,} params) pools 3-frame windows directly.",
               25, GREY, alpha=ease(t, 2.7, 3.3))
        a = ease(t, 3.85, 4.35)
        color = fade(AMBER, a)
        c.line((943, 685, 943, 822, 540, 822, 540, 874), color, 2)
        c.line((533, 864, 540, 874, 547, 864), color, 2)
        c.text((556, 838), "Decoder", 22, AMBER, alpha=a)
        if show_mask:
            c.tile(("ordered8", "convlstm"), 300, 900, 480, reveal=ease(t, 4.35, 5.25))
        c.text((540, 1112), "Actual ConvLSTM output on held-out clip", 24, GREY, anchor="mt",
               alpha=ease(t, 4.95, 5.5))

    # ---------------------------------------------------------------- 5: comparison (28.0 - 37.0s, 9.0s)
    def comparison(self, c, t):
        c.heading("Four ways to recover it.", f"Mean mask IoU · {self.count} held-out clips", ease(t, .1, .65))
        for i, key in enumerate(ROWS):
            a = ease(t, .4 + i*.26, .95 + i*.26)
            y = 335 + i*150
            score = self.scores["standard", key, "ordered8"]
            c.line((X, y, RIGHT, y), fade(LINE, a))
            c.text((X, y+28), NAMES[key], 32, alpha=a)
            c.text((X, y+78), f"{score:.3f}", 36, INK if key == "static" else AMBER, "monob", alpha=a)
            if key != "convlstm":
                c.tile(("ordered8", key), 690, y+15, 300, alpha=a)
        if t >= 1.0:
            self.comparison_mask(c, t)
        a = ease(t, 1.6, 2.15)
        y = 935
        c.line((X, y, RIGHT, y), fade(LINE, a))
        c.text((X, y+28), "Ground truth", 32, alpha=a)
        c.text((X, y+76), "Same held-out clip", 24, GREY, alpha=a)
        c.tile("target", 690, y+15, 300, color=GREY, alpha=a)
        c.line((X, 1100, RIGHT, 1100), fade(LINE, a))
        c.text((X, 1130), f"The smaller 3D CNN ({self.parameters['cnn3d']:,} parameters) edged ahead.",
               26, GREY, alpha=ease(t, 2.55, 3.15))
        c.text((X, 1172), "Recurrence was not necessary for this task.", 26, GREY, alpha=ease(t, 2.95, 3.55))
        c.text((X, 1232), "Next: does either model generalise like the classical decoder?",
               26, INK, alpha=ease(t, 4.1, 4.8))

    def comparison_mask(self, c, t, transparent=False):
        move = ease(t, 0, 1.0)
        c.tile(("ordered8", "convlstm"), mix(300, 690, move), mix(900, 335+150+15, move),
               mix(480, 300, move), transparent=transparent)

    # ---------------------------------------------------------------- 6: ablation (37.0 - 46.5s, 9.5s)
    def ablation(self, c, t):
        c.heading("Temporal order matters.", "Same eight frames, shuffled · mean mask IoU", ease(t, .1, .65))
        end_order = {index: pos for pos, index in enumerate(self.order)}
        shuffle = ease(t, .9, 2.2)
        arc_heights = (-64, 52, -14, 96, -54, 14, -70, 82)
        for i in range(8):
            p = ease(t, .9 + .04*i, 2.0 + .04*i)
            x = X + 115*mix(i, end_order[i], p)
            y = 336 + arc_heights[i]*4*p*(1-p)
            c.tile(("frame", i), x, y, 95)
            c.text((x+47, y+46), f"{i+1:02}", 20, GREY, "mono", "mt")
        c.text((415, 488), "Ordered input", 23, GREY)
        c.text((725, 488), "Shuffled input", 23, GREY, alpha=shuffle)
        for i, key in enumerate(("cnn3d", "convlstm", "classical")):
            reveal = ease(t, 2.35 + i*.3, 2.95 + i*.3)
            y = 528 + i*176
            c.line((X, y, RIGHT, y))
            if key == "classical":
                c.text((X, y+18), "Classical", 29)
                c.text((X, y+52), "shift-and-subtract", 20, GREY)
                score_y = y + 92
            else:
                c.text((X, y+26), NAMES[key], 29)
                score_y = y + 84
            ord_s = self.scores["standard", key, "ordered8"]
            shuf_s = self.scores["standard", key, "shuffled"]
            c.text((X, score_y), f"{ord_s:.3f}", 28, INK, "monob")
            c.text((196, score_y-2), "→", 28, GREY, alpha=reveal)
            c.text((236, score_y), f"{shuf_s:.3f}", 28, AMBER, "monob", alpha=reveal)
            c.tile(("ordered8", key), 415, y+24, 255)
            c.tile(("shuffled", key), 725, y+24, 255, alpha=reveal)
        c.line((X, 1058, RIGHT, 1058))
        a = ease(t, 3.95, 4.6)
        static_s = self.scores["standard", "static", "ordered8"]
        cl_shuf = self.scores["standard", "classical", "shuffled"]
        c.text((X, 1090), f"Shuffled, both CNNs fall below the static baseline ({static_s:.3f}).",
               25, GREY, alpha=a)
        c.text((X, 1132), f"Classical shift-and-subtract retains partial motion cues ({cl_shuf:.3f}).",
               25, INK, alpha=ease(t, 4.75, 5.45))

    # ---------------------------------------------------------------- 7: unseen speed4 (46.5 - 55.5s, 9.0s)
    def speed_scene(self, c, t):
        c.heading("Unseen motion speed.", "4 px/frame horizontally · trained only on 1–2 px/frame",
                  ease(t, .1, .65))
        a = ease(t, .45, 1.0)
        index = floor(t*STIMULUS_FPS) % OPENING_FRAMES
        c.tile(("speed4_stim", index), X, 310, 240, alpha=a)
        c.pen.rectangle((X-1, 309, X+240, 310+96), outline=fade(LINE, a), width=2)
        c.text((360, 314), "4 px/frame stimulus", 26, INK, "medium", alpha=a)
        c.text((360, 350), f"Same held-out clip ({self.ocr_data['label']}), twice the fastest",
               22, GREY, alpha=a)
        c.text((360, 380), "horizontal speed seen during training.", 22, GREY, alpha=a)

        for i, key in enumerate(("cnn3d", "convlstm", "classical")):
            row_a = ease(t, .9 + i*.36, 1.5 + i*.36)
            y = 448 + i*166
            c.line((X, y, RIGHT, y), fade(LINE, row_a))
            c.text((X, y+24), NAMES[key], 30, INK, alpha=row_a)
            spd = self.scores["speed4", key, "ordered8"]
            std = self.scores["standard", key, "ordered8"]
            colour = AMBER if key == "classical" else GREY
            c.text((X, y+76), f"{spd:.3f}", 36, colour, "monob", alpha=row_a)
            c.text((228, y+86), f"from {std:.3f}", 20, GREY if key == "classical" else SOFT, "mono", alpha=row_a)
            c.tile(("speed4", key), 690, y+18, 300, alpha=row_a)

        ga = ease(t, 2.05, 2.6)
        gy = 946
        c.line((X, gy, RIGHT, gy), fade(LINE, ga))
        c.text((X, gy+26), "Ground truth", 30, INK, alpha=ga)
        c.text((X, gy+72), f"Mean mask IoU · {self.count} held-out clips", 22, GREY, alpha=ga)
        c.tile("target", 690, gy+14, 300, color=GREY, alpha=ga)

        c.line((X, 1104, RIGHT, 1104), fade(LINE, ga))
        c.text((X, 1136), "Both learned networks fail outside their training speeds.",
               26, GREY, alpha=ease(t, 3.25, 3.9))
        c.text((X, 1178), "Explicit displacement search still recovers the letters.",
               26, INK, alpha=ease(t, 4.1, 4.8))

    # ---------------------------------------------------------------- 8: final recognition + IoU vs char acc + ending (55.5 - 68.0s, 12.5s)
    def ocr_scene(self, c, t):
        o = self.ocr_data
        c.heading("Mask overlap ≠ readable text.",
                  "IoU scores pixel overlap; recognition needs intact strokes", ease(t, .2, .8))

        # Genuine inference flow on Clip 48
        y = 330
        a = ease(t, .45, 1.0)
        index = floor(t*STIMULUS_FPS) % OPENING_FRAMES
        c.tile(("opening", index), X, y, 190, alpha=a)
        c.text((X, y+90), "Moving dots", 21, GREY, alpha=a)
        c.arrow(X+204, X+256, y+38, SOFT, ease(t, .9, 1.35))
        a = ease(t, 1.25, 1.8)
        c.tile(("ordered8", "cnn3d"), 360, y, 190, reveal=a)
        c.text((360, y+90), "3D CNN mask", 21, GREY, alpha=a)
        p = ease(t, 1.8, 2.3)
        c.arrow(566, 654, y+38, AMBER, p)
        c.text((610, y+26), "OCR", 19, AMBER, "monob", "mb", p)
        pred = o["clip_pred"]
        shown = pred[:floor(ease(t, 2.35, 3.0)*len(pred) + 1e-6)]
        c.text((676, y+4), shown, 62, INK, "monob")
        verdict = "exact match" if pred == o["label"] else "mismatch"
        c.text((676, y+90), f"Truth {o['label']} · {verdict}", 21, GREY, alpha=ease(t, 2.95, 3.45))

        # Column headers contrasting General STR vs Font-Aware Template DP
        a = ease(t, 3.35, 3.85)
        c.line((X, 474, RIGHT, 474), fade(LINE, a))
        c.text((X, 492), f"IoU vs exact-string accuracy · {o['n']} clips", 21, GREY, alpha=a)
        c.text((735, 492), "PARSeq", 21, GREY, "medium", "rt", a)
        c.text((RIGHT, 492), "Template DP", 21, AMBER, "medium", "rt", a)

        for i, key in enumerate(ROWS + ("ground_truth",)):
            ry = 538 + i*86 + (16 if key == "ground_truth" else 0)
            ra = ease(t, 3.6 + i*.2, 4.1 + i*.2)
            if key == "ground_truth":
                c.line((X, ry-14, RIGHT, ry-14), fade(LINE, ra))
            name = "Classical" if key == "classical" else NAMES[key]
            c.text((X, ry), name, 28, INK, alpha=ra)
            iou = "Truth mask" if key == "ground_truth" else f"IoU {self.scores['standard', key, 'ordered8']:.3f}"
            p_ch = o["parseq_chars"][key]
            t_ch = o["template_chars"][key]
            c.text((X, ry+36), f"{iou} · chars {p_ch:.0%} / {t_ch:.0%}", 19, GREY, "mono", alpha=ra)

            p_ex = o["parseq_exact"][key]
            t_ex = o["template_exact"][key]
            c.text((735, ry+2), f"{p_ex:.1%}", 28, GREY if key == "ground_truth" else INK, "monob", "rt", ra)
            t_col = GREY if key == "ground_truth" else (INK if key == "static" else AMBER)
            c.text((RIGHT, ry+2), f"{t_ex:.1%}", 30, t_col, "monob", "rt", ra)

            # Subtle bar showing Template DP exact-string progress
            grow = ease(t, 3.85 + i*.2, 4.85 + i*.2)
            bx0, bx1, by = 770, 865, ry+42
            c.pen.rectangle((bx0, by, bx1, by+7), fill=fade(LINE, ra))
            if t_ex*grow > 0:
                c.pen.rectangle((bx0, by, bx0 + round((bx1-bx0)*t_ex*grow), by+7), fill=fade(t_col, ra))

        # Concise scientific synthesis (IoU vs char vs exact + domain CTC note)
        sa = ease(t, 5.45, 6.15)
        c.text((X, 1020), "1 wrong char fails a string: char accuracy is ~15–25 pts higher.",
               23, GREY, alpha=sa)
        c.text((X, 1054), f"Classical kept cleaner edges (83.8%; 90.0% fresh). Domain CTC ({o['ctc_params']//1000}k): "
                          f"{o['ctc_exact']['classical']:.1%}.", 23, INK, alpha=sa)
        c.text((X, 1088), "Fused CNN strokes limit neural recognition despite higher mask IoU.",
               23, GREY, alpha=sa)

        local = OCR + t - CREDITS
        ca = ease(local, 0, 1.0)
        c.line((X, 1146, RIGHT, 1146), fade(LINE, ca))
        c.text((X, 1170), "Check out my attempt:", 25, GREY, "italic", alpha=ca)
        c.text((X, 1208), "github.com/v1has/motion-defined-text", 29, INK, "monob", alpha=ca)
        c.text((X, 1268), "Inspired by Ghost Font (Eric Lu) · Time Blindness (CVPR 2026)", 20, SOFT,
               alpha=ease(local, .45, 1.35))
