"""Relais de lancement : permet ``python -m brain …`` depuis la racine du dépôt.

Le paquet vit dans ``src/brain/`` ; ce fichier ne fait que charger le vrai
paquet et transmettre les arguments au CLI.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from brain.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
