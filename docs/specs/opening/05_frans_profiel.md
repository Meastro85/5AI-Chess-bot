# Spec 5: Frans (French Defence) als OpeningProfile (zwart)

Zelfde ontwerp als `01_engelse_opening_profiel.md`, `03_italiaans_opening_profiel.md` en `04_caro_kann_profiel.md` (OpeningProfile met doelen, straffen en einde-triggers). Alle gewichten staan in `config.py` en zijn beginwaarden (prior). De SafetyFilter draait altijd eerst: geen bonus voor een zet die een stuk weggeeft. Geen openingsboek: alleen doelen op het bord.

Idee van de opening: zwart bouwt met ...e6 en ...d5 een stevige pionketen en een compact centrum. De prijs is een passieve lichtveldige loper op c8 (achter e6/d5) en een zwakke e6-pion. Zwart compenseert met pionbreuken (...c5 en soms ...f6), snelle ontwikkeling en activiteit op de damevleugel. Voor de bot is dit de "structuur-opening": het plan volgt uit de pionnen, niet uit lange theorie.

## 1. Wanneer is het profiel actief?

Alles uit het bord, zonder zettenlijst:
- Zwart: actief als de bot zwart heeft, wit een pion op e4 heeft en zwart een pion op e6 heeft of nog kan spelen. Is de bot zwart en wit speelde 1.e4: kies e6 (hoogste bonus), daarna d5.
- Speelt wit geen e4 (bv. 1.d4, 1.c4 of 1.Nf3): profiel niet actief; een ander profiel of de algemene features nemen over.
- Wit-versie bestaat niet voor dit profiel (Frans is een zwarte opening).

## 2. Doelen voor zwart (beginwaarden)

Alle doelen zijn in elke volgorde te behalen (transpositie):
1. Pion op e6: +3,0
2. Pion op d5: +3,0
3. Paard op f6 of c6: +2,0 (één van de twee)
4. Pionbreuk ...c5 klaar of gespeeld (c-pion op c5, of c5 mogelijk met steun): +2,0
5. Het andere paard of de loper op e7/d6: +1,0
6. Gerokeerd (korte rokade) vóór ply 16: +0,5 (de rest zit in `rokadevoortgang`)
7. Plan voor de passieve loper (c8): een veld op b7 (...b6), a6 (na ...b6) of g4/d7 bereikbaar, of de loper geruild: +0,5. Dit is een prior tegen de bekende zwakte van het Frans.

Straffen:
- Een vroege dame (Qh4, Qb6 zonder dreiging): bestaande feature `vroege dame`, niet dubbel tellen.
- ...dxe4 zonder reden (geeft het centrum op): -0,5. Niet straffen bij een zinvolle ruil (bv. na een witte aanval).
- Vroege vleugelpionzetten (...h6, ...a6, ...g6) vóór de basis klaar is: -0,5.
- ...f5 of ...f6 vóór de ontwikkeling klaar is en zonder tactische reden: -1,0 (verzwakt de e6-pion en de koning). Een geplande ...f6-breuk later is wel toegestaan.
- Een loper op c8 die vast blijft zitten na ply 16 zonder plan: -0,5.

## 3. Reactie op de tegenstander (afwijkingen)

Alles uit het bord afgeleid. Ze wijzigen de *weging* van features, niet de zetten zelf:
- `opp_advance`: wit speelt e5 (Advance). Spelplan: ...c5 zo snel mogelijk, ...Nc6, ...Qb6, ...cxd4. Weging: de breuk ...c5 en druk op d4 zwaarder.
- `opp_tarrasch`: wit speelt Nd2 (Tarrasch). Spelplan: ...c5 of ...Nf6 (de lijn is rustiger). Weging: ontwikkelingsvoorsprong.
- `opp_winawer`: wit speelt Nc3 en zwart pint met ...Bb4 (Winawer). Dubbele pionnen op c-lijn ontstaan; de koningsvleugel kan onder druk komen (Qg4). Weging: koningsveiligheid zwaarder.
- `opp_classical`: wit speelt Nc3 en zwart Nf6 (Klassiek). Normaal ontwikkelen; let op e5 en Bg5.
- `opp_exchange`: wit speelt exd5 en zwart exd5 (Ruil). Symmetrische, rustige structuur; ontwikkelen en rokeren, let op open e-lijn en de witte loper.
- `opp_kia`: wit speelt Nf3, d3 en g3 (Koningsindische aanval). Rustig ontwikkelen; ...c5 en ...Nc6 passen.
- `opp_kingside_attack`: wit zet stukken op de koningsvleugel (Bd3, Qg4, Ng5): koningsveiligheid zwaarder; de SafetyFilter beslist bij offers (zoals op h7).
- `opp_gambit`: wit biedt een pion aan. Neem alleen als de ontwikkeling niet achterblijft; de SafetyFilter beslist.
- `opp_other`: profiel niet actief (zie punt 1).

## 4. Wanneer schakelt het profiel af?

- De structuur wijkt te ver af: de e6- of d5-pion is geruild en niet meer terug te zetten in dezelfde vorm (bv. na ...dxe4 en ...e5 zonder terugpakken).
- De opstelling is gehaald (doelen 1 tot en met 5 behaald) en er is gerokeerd.
- Wit speelt geen e4 (zie punt 1).

## 5. Einde van de openingsfase (specifiek voor Frans)

Algemene triggers uit `02_einde_opening_tests_kalibratie.md` gelden altijd: A (ply 24), B (materiaal <= 90%), C (damesruil), D (tactische spanning), E (doelen bereikt).

Extra voor Frans:
- F. De ...c5-breuk is opgelost: cxd4, dxc5 of c5xd4 heeft plaatsgevonden. Het structuurplan is klaar.
- G. Het centrum is opgelost: exd5 exd5, of ...dxe4, of ...f6 is geruild. De ketting valt open.
- H. Rustige stelling zonder ruil: doelen 1 tot en met 6 zijn behaald maar nog niets geruild: de overgang volgt pas na 2 extra zetten.

Frans leidt vaak tot gesloten en strategische stellingen: overweeg `max_ply` iets hoger (bv. 26) voor dit profiel en kalibreer het met `calibrate_phase.py`.

## 6. Tests (eerst schrijven)

- ...e6 en ...d5 in beide volgordes: de profielscore is gelijk (transpositie).
- ...c5-breuk in de Advance-structuur wordt niet gestraft; ...f5 vroeg wel.
- Dubbele pionnen na Bxc3+ bxc3 (Winawer) worden niet als fout gestraft.
- Veiligheid: geen bonus voor een zet die een stuk weggeeft; de loper op b4 wordt niet gratis gepakt.
- Fase: de opening eindigt bij een pionruil op c5/d4/d5/e4, bij materiaal <= 90% en bij ply 24 tot 26.
- Concrete varianten die je als test gebruikt: controleer ze eerst met Stockfish (geen varianten uit het hoofd).
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3 met dit profiel als zwart, W/D/L met interval.

## 7. Kalibratie en ablatie

- Meet winstkans-regret per ply-bucket met en zonder `opening_profile_score` voor dit profiel.
- Controleer of de gewichten na supervised training wegzakken naar bijna 0. Zo ja: de opstelling is een prior zonder echte winst.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 8. Waarom dit profiel

- Leert een pionketen-structuur en pionbreuken (...c5), iets wat Engels, Italiaans en Caro-Kann niet geven.
- Geeft de bot een kans om "slechte loper"-problemen te zien en op te lossen.
- Levert strategische, gesloten stellingen: een goede test voor de middenspelzoeker en evaluatie.
- Nadeel: de passieve c8-loper en de koningsvleugel maken het risicovoller dan Caro-Kann; houd Caro-Kann als veiligere eerste keus.
