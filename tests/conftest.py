import os

# De tests rekenen met de beginwaarden (v0): een actief.json van je eigen training mag ze niet veranderen.
os.environ["FIVEAICHESS_MG_WEIGHTS"] = "geen"

# De tests starten de UCI-engine als subproces: dat mag het echte zoekdiepte-logboek van je partijen niet vervuilen.
os.environ["FIVEAICHESS_LOG"] = "geen"
