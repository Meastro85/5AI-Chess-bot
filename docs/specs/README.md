# Specs

Uitgeschreven specificaties om te laten coderen, per fase.

- opening/   : Engelse opening als OpeningProfile, einde van de openingsfase
- middle/    : middenspel-zoeker, evaluatie en overgang opening -> middenspel
- end_game/  : eindspel-evaluatie, overgang middenspel -> eindspel, tablebases

Codeerregels voor alle specs:
- Alles uit het bord afleiden (python-chess); UCI is stateloos.
- Geen openingsboek of theorie-bibliotheek in de bot.
- Alle gewichten en drempels in `config.py`, als beginwaarden die getraind of gekalibreerd worden.
- SafetyFilter draait altijd eerst, in elke fase.
- Eerst tests, dan code; één ding tegelijk veranderen en meten.

Bron voor middle/ en end_game/: het project-doc `fase_overgangen_plan.md` (stap 2 tot en met 4). Opening is nieuw uitgewerkt.
