"""Built-in seed dataset (offline fallback + tests).

A small set of **French -> English sentence pairs** with gold translations, plus a
compact **fr->en word dictionary**, so that with NO torch, NO audio, and NO network:

* the dictionary MT baseline translates (word-lookup) — the offline floor;
* the agent runs the cascade end-to-end on a TEXT input (ASR passthrough, dictionary
  MT, placeholder TTS), exercising decisions D1-D5;
* BLEU/chrF compute against the gold translations.

The sentences are original/synthetic (no copied corpus) and use everyday/news
vocabulary the dictionary covers, so the baseline is sensible and the fine-tuned
model on Colab clearly beats it. On Colab the real data (CoVoST 2 / FLEURS) is used.
"""

from __future__ import annotations

from typing import Dict, List

# id, src (French), tgt (English gold)
SEED_PAIRS: List[Dict[str, str]] = [
    {"id": "p01", "src": "Bonjour, comment allez-vous aujourd'hui ?", "tgt": "Hello, how are you today?"},
    {"id": "p02", "src": "Le chat noir dort sur le canape.", "tgt": "The black cat sleeps on the couch."},
    {"id": "p03", "src": "Je voudrais un cafe et un verre d'eau, s'il vous plait.", "tgt": "I would like a coffee and a glass of water, please."},
    {"id": "p04", "src": "La reunion commence demain matin a neuf heures.", "tgt": "The meeting starts tomorrow morning at nine o'clock."},
    {"id": "p05", "src": "Le president a signe un nouvel accord commercial.", "tgt": "The president signed a new trade agreement."},
    {"id": "p06", "src": "Les enfants jouent dans le parc apres l'ecole.", "tgt": "The children play in the park after school."},
    {"id": "p07", "src": "Cette entreprise a annonce de bons resultats ce trimestre.", "tgt": "This company announced good results this quarter."},
    {"id": "p08", "src": "Il fait froid et il va pleuvoir cet apres-midi.", "tgt": "It is cold and it will rain this afternoon."},
    {"id": "p09", "src": "Le train pour Paris part de la gare a midi.", "tgt": "The train to Paris leaves the station at noon."},
    {"id": "p10", "src": "Les chercheurs ont publie une nouvelle etude scientifique.", "tgt": "The researchers published a new scientific study."},
    {"id": "p11", "src": "Nous devons reduire la pollution dans les grandes villes.", "tgt": "We must reduce pollution in the big cities."},
    {"id": "p12", "src": "Le musee est ouvert tous les jours sauf le lundi.", "tgt": "The museum is open every day except Monday."},
    {"id": "p13", "src": "Elle travaille comme medecin dans un grand hopital.", "tgt": "She works as a doctor in a big hospital."},
    {"id": "p14", "src": "La banque centrale a maintenu son taux d'interet.", "tgt": "The central bank kept its interest rate."},
    {"id": "p15", "src": "Le film commence a vingt heures au cinema du centre.", "tgt": "The film starts at eight in the evening at the downtown cinema."},
    {"id": "p16", "src": "Merci beaucoup pour votre aide et votre patience.", "tgt": "Thank you very much for your help and your patience."},
    {"id": "p17", "src": "Le marche est ferme aujourd'hui a cause de la greve.", "tgt": "The market is closed today because of the strike."},
    {"id": "p18", "src": "Les equipes ont joue un match difficile hier soir.", "tgt": "The teams played a difficult match last night."},
    {"id": "p19", "src": "Cette technologie peut changer notre maniere de travailler.", "tgt": "This technology can change our way of working."},
    {"id": "p20", "src": "Le gouvernement va investir dans les energies renouvelables.", "tgt": "The government will invest in renewable energy."},
    {"id": "p21", "src": "Ou se trouve la station de metro la plus proche ?", "tgt": "Where is the nearest subway station?"},
    {"id": "p22", "src": "Les prix des aliments ont augmente cette annee.", "tgt": "Food prices have increased this year."},
    {"id": "p23", "src": "Le nouveau telephone a une meilleure batterie.", "tgt": "The new phone has a better battery."},
    {"id": "p24", "src": "Les medecins recommandent de boire beaucoup d'eau.", "tgt": "Doctors recommend drinking a lot of water."},
]

# Compact fr->en word dictionary (lowercased, accents stripped to match the baseline's
# normalization) covering the seed vocabulary. The dictionary baseline does a
# word-by-word lookup; unknown words pass through unchanged.
DICT_FR_EN: Dict[str, str] = {
    "bonjour": "hello", "comment": "how", "allez": "are", "vous": "you", "aujourd'hui": "today",
    "aujourdhui": "today", "le": "the", "la": "the", "les": "the", "un": "a", "une": "a",
    "chat": "cat", "noir": "black", "dort": "sleeps", "sur": "on", "canape": "couch",
    "je": "i", "voudrais": "would like", "cafe": "coffee", "et": "and", "verre": "glass",
    "d'eau": "of water", "eau": "water", "s'il": "if", "plait": "please", "reunion": "meeting",
    "commence": "starts", "demain": "tomorrow", "matin": "morning", "a": "at", "neuf": "nine",
    "heures": "o'clock", "president": "president", "signe": "signed", "nouvel": "new",
    "nouveau": "new", "nouvelle": "new", "accord": "agreement", "commercial": "trade",
    "enfants": "children", "jouent": "play", "joue": "played", "dans": "in", "parc": "park",
    "apres": "after", "ecole": "school", "cette": "this", "entreprise": "company",
    "annonce": "announced", "bons": "good", "bon": "good", "resultats": "results",
    "trimestre": "quarter", "il": "it", "fait": "is", "froid": "cold", "va": "will",
    "pleuvoir": "rain", "apres-midi": "afternoon", "train": "train", "pour": "for",
    "paris": "paris", "part": "leaves", "gare": "station", "midi": "noon", "chercheurs": "researchers",
    "ont": "have", "publie": "published", "etude": "study", "scientifique": "scientific",
    "nous": "we", "devons": "must", "reduire": "reduce", "pollution": "pollution",
    "grandes": "big", "grand": "big", "villes": "cities", "musee": "museum", "est": "is",
    "ouvert": "open", "tous": "every", "jours": "day", "sauf": "except", "lundi": "monday",
    "elle": "she", "travaille": "works", "comme": "as", "medecin": "doctor", "medecins": "doctors",
    "hopital": "hospital", "banque": "bank", "centrale": "central", "maintenu": "kept",
    "son": "its", "taux": "rate", "d'interet": "interest", "interet": "interest",
    "film": "film", "vingt": "eight", "cinema": "cinema", "centre": "downtown",
    "merci": "thank you", "beaucoup": "very much", "votre": "your", "aide": "help",
    "patience": "patience", "marche": "market", "ferme": "closed", "cause": "because",
    "greve": "strike", "equipes": "teams", "match": "match", "difficile": "difficult",
    "hier": "last", "soir": "night", "technologie": "technology", "peut": "can",
    "changer": "change", "notre": "our", "maniere": "way", "travailler": "working",
    "gouvernement": "government", "investir": "invest", "energies": "energy",
    "renouvelables": "renewable", "ou": "where", "se": "", "trouve": "is", "station": "station",
    "metro": "subway", "plus": "most", "proche": "nearest", "prix": "prices",
    "aliments": "food", "augmente": "increased", "annee": "year", "telephone": "phone",
    "meilleure": "better", "batterie": "battery", "recommandent": "recommend",
    "boire": "drinking", "of": "of", "to": "to",
}


def pairs() -> List[Dict[str, str]]:
    return [dict(x) for x in SEED_PAIRS]


def dictionary() -> Dict[str, str]:
    return dict(DICT_FR_EN)


def src_texts() -> List[str]:
    return [p["src"] for p in SEED_PAIRS]


def tgt_texts() -> List[str]:
    return [p["tgt"] for p in SEED_PAIRS]


__all__ = ["SEED_PAIRS", "DICT_FR_EN", "pairs", "dictionary", "src_texts", "tgt_texts"]
