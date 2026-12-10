"""Inférence du modèle de sentiment (transformers).

Fonctions réutilisables par les notebooks et par l'application :
- chargement du modèle fine-tuné et de son tokenizer ;
- prédiction des scores (logits) par lots, avec remplissage dynamique ;
- conversion des scores en probabilités et en classes.
"""
import numpy as np

LABELS = ["négatif", "neutre", "positif"]


def charger_modele(dossier, device):
    """Charge le modèle fine-tuné et son tokenizer depuis un dossier local."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(dossier))
    modele = AutoModelForSequenceClassification.from_pretrained(str(dossier)).to(device)
    modele.eval()

    etiquettes = [modele.config.id2label[i] for i in range(len(LABELS))]
    assert etiquettes == LABELS, f"Étiquettes inattendues : {etiquettes}"
    return modele, tokenizer


def predire_logits(modele, tokenizer, textes, device, max_length=256, taille_lot=128, taille_bloc=20_000):
    """Retourne les scores (logits) de chaque texte, dans l'ordre d'origine.

    Les textes sont traités par blocs pour limiter la mémoire ; au sein d'un bloc,
    les séquences sont triées par longueur afin de réduire le remplissage.
    """
    import torch
    from transformers import DataCollatorWithPadding

    textes = list(textes)
    collateur = DataCollatorWithPadding(tokenizer=tokenizer)
    utiliser_amp = device.type == "cuda"
    logits = np.zeros((len(textes), len(LABELS)), dtype=np.float32)

    for debut_bloc in range(0, len(textes), taille_bloc):
        bloc = textes[debut_bloc:debut_bloc + taille_bloc]
        ids = tokenizer(bloc, truncation=True, max_length=max_length)["input_ids"]
        ordre = np.argsort([len(x) for x in ids])

        for debut in range(0, len(ordre), taille_lot):
            indices = ordre[debut:debut + taille_lot]
            lot = collateur([{"input_ids": ids[i]} for i in indices])
            lot = {cle: valeur.to(device) for cle, valeur in lot.items()}
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=utiliser_amp):
                sortie = modele(**lot).logits
            logits[debut_bloc + indices] = sortie.float().cpu().numpy()

    return logits


def probabilites(logits):
    """Convertit les scores en probabilités (softmax)."""
    decales = logits - logits.max(axis=1, keepdims=True)
    exponentielles = np.exp(decales)
    return exponentielles / exponentielles.sum(axis=1, keepdims=True)


def predire_classes(logits):
    """Retourne la classe de sentiment prédite pour chaque ligne de scores."""
    return np.array(LABELS)[logits.argmax(axis=1)]
