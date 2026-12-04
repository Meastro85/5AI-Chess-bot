# Spec 1: Engelse opening als OpeningProfile

Doel: de opening-policy krijgt een Engelse opstelling als *doel* (geen zettenlijst, geen openingsboek). Alle gewichten staan in `config.py` en zijn beginwaarden (prior); de supervised training mag ze bijsturen. De SafetyFilter (SEE, diepte 2, mat-in-1) draait altijd eerst: geen opstellingsbonus mag een stuk weggeven.

## 1. Idee: OpeningProfile (uitbreidbaar naar andere openingen)

Een profiel beschrijft doelen, straffen en einde-condities. Engels is het eerste profiel; later kan er een tweede bij (bv. Londen of Italiaans) zonder de rest te herschrijven.

    @dataclass
    class OpeningProfile:
        name: str
        goals: list[Goal]        # (check-functie, gewicht)
        penalties: list[Goal]    # idem, negatief
        end_triggers: list[Trigger]
        max_ply: int             # harde bovengrens

De feature `opening_profile_score(board, color) -> float` is de som van behaalde doelen min straffen. Hij wordt feature 11 naast de 10 bestaande (centrumpionnen, centrumcontrole, ontwikkelingsvoorsprong, vroege dame, rokadevoortgang, koningsrisico, pionnenschild, torenverbinding, randpionnen, herhaald stuk). Vermijd dubbel tellen: rokade zit al in `rokadevoortgang`, dus daar geen tweede bonus.

## 2. Wanneer is het Engels profiel actief?

Detectie uit het bord, zonder boek:
- Wit: profiel actief als wit 1.c4 speelde (pion op c4, geen pion op e4 of d4 van wit) of als de bot zelf kiest voor Engels als eerste zet.
- Zwart: profiel "omgekeerd" (spiegel) actief als de bot zwart heeft en wit c4 speelde: doelen ...e5, ...Nc6, ...Nf6, ...g6/...Bg7 of ...d5.
- Als de bot wit is en de eerste zet nog niet gespeeld is: kies c4 (hoogste bonus).
- Als de stelling na een afwijking niet meer op het profiel lijkt (zie punt 5), schakelt de profielweging af en nemen de algemene features het over.

## 3. Doelen voor wit (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op c4: +3,0
2. Paard op c3: +2,0
3. Pion op g3 én loper op g2: +2,0 (samen)
4. Paard op f3: +1,5
5. Gerokeerd (korte rokade) vóór ply 14: +0,5 (de rest zit in `rokadevoortgang`)
6. Pion op d3 of e3 (centrumsteun): +1,0
7. Loper op g2 met vrije diagonaal h1-a8 (geen eigen pion op f3/e4 in de lijn): +1,0

Straffen:
- Eigen pion op e4 of f3 terwijl de loper op g2 staat (blokkeert de diagonaal), tenzij de pion binnen 2 plies geruild kan worden: -1,0
- Vroege h- of f-pionzet na de fianchetto (verzwakt de koningsvleugel): -1,0
- Vroege dame: bestaande feature `vroege dame`, niet dubbel tellen.

Zwart, symmetrische variant: spiegel dit (c5-structuur, ...g6, ...Bg7, ...Nc6). Omgekeerde variant: ...e5, ...Nc6, ...Nf6, ...d5 of ...g6/...Bg7, met dezelfde veiligheids- en ontwikkelingsregels.

## 4. Reactie op de tegenstander (afwijkingen)

Classificeer de tegenstander in een kleine set toestanden, volledig uit pionnen en stukken op het bord (geen zettenlijst):
- `opp_center`: tegenstander heeft pionnen op e4 én d4 (of ruimtevoordeel in het centrum). Gevolg: centrumcontrole en ontwikkelingsvoorsprong wegen zwaarder (bv. x1,5) dan de opstellingsscore.
- `opp_d5`: tegenstander speelt ...d5 en er is spanning op c4/d5. Gevolg: pak terug met een ontwikkelend paard, niet met de dame; bonus voor een stuk op c3/f3 dat d5 aanvalt.
- `opp_reversed`: tegenstander speelt ...e5 (omgekeerd Siciliaans). Gevolg: houd c4, Nc3, g3, Bg2, Nf3; extra bonus voor druk op d5 en e5.
- `opp_symmetric`: tegenstander speelt ...c5. Gevolg: ontwikkel normaal; let op de d-lijn en op b5/b4.
- `opp_flank`: tegenstander valt de fianchetto aan (...h5, ...b5, ...a5). Gevolg: structuur houden, geen zwakke velden maken, rustig verder ontwikkelen.
- `opp_gambit`: tegenstander biedt een pion aan. Gevolg: de SafetyFilter beslist; neem de pion alleen als er geen ontwikkelingsachterstand of tactische dreiging ontstaat.

Regel: de toestand van de tegenstander wijzigt de *weging* van features, niet de zetten zelf.

## 5. Wanneer schakelt het profiel af?

Profiel af (alleen algemene features) als:
- de structuur te ver afwijkt: bv. wit moet c4 opgeven of speelt een pion naar d4/e4 en blijft zo staan;
- de opstelling is gehaald (doelen 1 tot en met 4 behaald) en er is gerokeerd: dan hoeft het profiel niets meer te sturen.
