"""
Prédicteurs musicaux supplémentaires (sans PyTorch).
Chaque classe expose : reset() et step(token) -> np.ndarray de logits (taille VOCAB_SIZE).
"""

import numpy as np

from .tokens import (BOS, EOS, NOTE_ON0, NOTE_OFF0, SHIFT0, VOCAB_SIZE, N_PITCHES,
                     LOW, HIGH, note_on, note_off, describe)


class BasePredictor:
    def reset(self):
        pass

    def step(self, token):
        raise NotImplementedError


class RandomWalkPredictor(BasePredictor):
    """Marche aléatoire sur les hauteurs du piano : la note suivante est proche de la précédente."""

    def __init__(self):
        self.pitch = 60  # do central
        self.rng = np.random.default_rng(7)

    def reset(self):
        self.pitch = 60

    def step(self, token):
        kind, value = describe(token)
        if kind == "on":
            self.pitch = max(LOW, min(HIGH, value))

        # déplacer la hauteur pour le prochain événement
        move = int(self.rng.integers(-3, 4))
        self.pitch = max(LOW, min(HIGH, self.pitch + move))

        logits = np.full(VOCAB_SIZE, -4.0)
        logits[SHIFT0:SHIFT0 + 16] = 1.5          # avancer dans le temps
        logits[note_on(self.pitch)] = 3.0         # jouer la note courante
        logits[note_off(self.pitch)] = 1.0        # l'arrêter
        return logits


class ArpeggioPredictor(BasePredictor):
    """Arpèges sur une suite d'accords (Do - Fa - Sol - Do)."""

    def __init__(self):
        self.chords = [
            [60, 64, 67],   # Do majeur
            [65, 69, 72],   # Fa majeur
            [67, 71, 74],   # Sol majeur
            [60, 64, 67],   # Do majeur
        ]
        self.chord_idx = 0
        self.note_idx = 0
        self.ticks = 0
        self.rng = np.random.default_rng(11)

    def reset(self):
        self.chord_idx = 0
        self.note_idx = 0
        self.ticks = 0

    def step(self, token):
        kind, value = describe(token)
        if kind == "shift":
            self.ticks += value

        # changer d'accord toutes les 16 étapes (1 noire)
        if self.ticks >= 16:
            self.chord_idx = (self.chord_idx + 1) % len(self.chords)
            self.note_idx = 0
            self.ticks = 0

        chord = self.chords[self.chord_idx]
        pitch = chord[self.note_idx % len(chord)]
        self.note_idx += 1

        logits = np.full(VOCAB_SIZE, -4.0)
        logits[SHIFT0:SHIFT0 + 16] = 1.0
        logits[note_on(pitch)] = 3.0
        logits[note_off(pitch)] = 1.0
        return logits


class ScaleWalkPredictor(BasePredictor):
    """Marche aléatoire dans la gamme de do majeur."""

    def __init__(self):
        self.scale = [60, 62, 64, 65, 67, 69, 71, 72]  # do majeur
        self.pos = 0
        self.rng = np.random.default_rng(13)

    def reset(self):
        self.pos = 0

    def step(self, token):
        kind, value = describe(token)
        if kind == "on" and value in self.scale:
            self.pos = self.scale.index(value)

        # saut de -1, 0 ou +1 dans la gamme
        move = int(self.rng.integers(-1, 2))
        self.pos = max(0, min(len(self.scale) - 1, self.pos + move))
        pitch = self.scale[self.pos]

        logits = np.full(VOCAB_SIZE, -4.0)
        logits[SHIFT0:SHIFT0 + 16] = 1.5
        logits[note_on(pitch)] = 3.0
        logits[note_off(pitch)] = 1.0
        return logits


class ChordBlockPredictor(BasePredictor):
    """Joue des accords en blocs (plusieurs notes simultanées) avec progression d'accords."""

    def __init__(self):
        self.progressions = [
            [60, 64, 67],   # Do
            [65, 69, 72],   # Fa
            [67, 71, 74],   # Sol
            [60, 64, 67],   # Do
        ]
        self.chord_idx = 0
        self.phase = 0      # 0 = jouer, 1 = soutenir, 2 = arrêter
        self.ticks = 0
        self.rng = np.random.default_rng(17)

    def reset(self):
        self.chord_idx = 0
        self.phase = 0
        self.ticks = 0

    def step(self, token):
        kind, value = describe(token)
        if kind == "shift":
            self.ticks += value

        if self.ticks >= 12:
            self.phase = (self.phase + 1) % 3
            if self.phase == 0:
                self.chord_idx = (self.chord_idx + 1) % len(self.progressions)
            self.ticks = 0

        chord = self.progressions[self.chord_idx]
        logits = np.full(VOCAB_SIZE, -4.0)
        logits[SHIFT0:SHIFT0 + 16] = 1.0

        if self.phase == 0:          # attaque de l'accord
            for p in chord:
                logits[note_on(p)] = 2.5
        elif self.phase == 2:        # relâchement
            for p in chord:
                logits[note_off(p)] = 2.5
        return logits