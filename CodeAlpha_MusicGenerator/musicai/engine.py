"""Chargement des modèles disponibles et génération d'un morceau complet (MIDI + WAV + notes)."""

import pickle
import time
import uuid
from pathlib import Path

from .midi_io import write_midi
from .sampler import generate_notes
from .synth import render_wav
from .dataset import load_pieces, pieces_to_token_lists
from .markov import MarkovModel
from .extra_predictors import RandomWalkPredictor, ArpeggioPredictor, ScaleWalkPredictor, ChordBlockPredictor

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

MODEL_LABELS = {
    "lstm": "LSTM (réseau de neurones)",
    "markov": "Markov ordre 4 (référence)",
    "markov_1": "Markov ordre 1 (bigrammes)",
    "markov_2": "Markov ordre 2 (trigrammes)",
    "random_walk": "Marche aléatoire",
    "arpeggio": "Arpèges d'accords",
    "scale_walk": "Marche dans la gamme",
    "chord_block": "Blocs d'accords",
}


class Engine:
    def __init__(self):
        self.predictors = {}
        self.info = {}
        self._load()

    def _load(self):
        # --- données d'entraînement (MIDI de démo) ---
        token_lists = []
        try:
            pieces = load_pieces(MODELS.parent / "data" / "midi")
            token_lists = pieces_to_token_lists(pieces, shifts=(0,))
        except Exception:
            token_lists = []

        # --- chaînes de Markov de différents ordres ---
        for order, key in ((1, "markov_1"), (2, "markov_2"), (4, "markov")):
            try:
                if token_lists:
                    model = MarkovModel(token_lists, order=order)
                    self.predictors[key] = model.predictor()
                elif key == "markov":
                    # fallback sur le fichier pkl existant
                    pkl = MODELS / "markov.pkl"
                    if pkl.exists():
                        with open(pkl, "rb") as f:
                            self.predictors["markov"] = pickle.load(f).predictor()
            except Exception as exc:
                self.info[key] = str(exc)

        # aussi charger le pkl markov existant si ce n'est pas déjà fait
        if "markov" not in self.predictors:
            pkl = MODELS / "markov.pkl"
            if pkl.exists():
                try:
                    with open(pkl, "rb") as f:
                        self.predictors["markov"] = pickle.load(f).predictor()
                except Exception as exc:
                    self.info["markov"] = str(exc)

        # --- prédicteurs algorithmiques (sans entraînement, disponibles immédiatement) ---
        self.predictors["random_walk"] = RandomWalkPredictor()
        self.predictors["arpeggio"] = ArpeggioPredictor()
        self.predictors["scale_walk"] = ScaleWalkPredictor()
        self.predictors["chord_block"] = ChordBlockPredictor()

        # --- LSTM (optionnel, nécessite PyTorch) ---
        lstm = MODELS / "lstm.pt"
        if lstm.exists():
            try:
                from .lstm import LSTMPredictor, load_checkpoint, pick_device
                model, extra = load_checkpoint(lstm)
                self.predictors["lstm"] = LSTMPredictor(model, pick_device())
                self.info["lstm"] = extra
            except Exception as exc:  # PyTorch absent ou fichier illisible
                self.info["lstm_error"] = str(exc)

    def available(self):
        return [{"id": k, "label": MODEL_LABELS[k]} for k in self.predictors if k in MODEL_LABELS]

    def generate(self, model="lstm", seconds=20, tempo=100, temperature=0.9, top_k=30, polyphony=6, seed=None):
        if model not in self.predictors:
            raise ValueError("Modèle indisponible. Lancez python train.py")
        seconds = min(max(float(seconds), 5), 90)
        tempo = min(max(float(tempo), 50), 180)
        notes, tokens = generate_notes(self.predictors[model], seconds, tempo,
                                       temperature=float(temperature), top_k=int(top_k),
                                       max_polyphony=int(polyphony), seed=seed)
        if not notes:
            raise RuntimeError("Aucune note générée, réessayez.")
        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        OUTPUTS.mkdir(exist_ok=True)
        beat = tempo / 60.0
        write_midi(OUTPUTS / f"{stamp}.mid", [(s * beat, e * beat, p, 80) for s, e, p in notes], tempo_bpm=tempo)
        render_wav([(s, e, p, 80) for s, e, p in notes], OUTPUTS / f"{stamp}.wav")
        return {
            "id": stamp, "model": model, "tempo": tempo, "duration": max(e for _, e, _ in notes),
            "notes": [[round(s, 3), round(e, 3), p] for s, e, p in notes],
            "midi": f"/outputs/{stamp}.mid", "wav": f"/outputs/{stamp}.wav",
        }
