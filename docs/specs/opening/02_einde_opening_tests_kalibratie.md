# Spec 2: einde van de openingsfase, tests, kalibratie

Hoort bij `01_engelse_opening_profiel.md` en bouwt voort op het project-doc `fase_overgangen_plan.md` (PhaseTracker, overgangszone).

## 1. Einde van de openingsfase

Algemene triggers (eerste die vuurt wint; vergrendeld, opening -> middenspel is eenrichtingsverkeer):
- A. Harde grens: ply >= `max_ply` (start 24 = zet 12; kalibreer later).
- B. Materiaal: totale stukwaarde (beide kanten, pionnen meegeteld, start = 78) <= 90% (ongeveer 70). Eén ruil van lichte stukken (-6) is nog opening; een tweede ruil, een damesruil of een weggegeven stuk beëindigt de opening.
- C. Dames geruild.
- D. Tactische spanning: een stuk staat onder aanval met SEE > 0 voor de tegenpartij, of er is een schaak/mat-dreiging in 2.
- E. Doelen bereikt: beide kanten gerokeerd (of geen rokaderecht meer), >= 4 lichte stukken ontwikkeld en torens verbonden.

Extra triggers voor het Engels profiel (zodat niet elke opening hetzelfde einde heeft):
- F. Spanning in het centrum opgelost: een pionruil op d5, c4, e4 of d4 heeft plaatsgevonden (open lijn of vrijwel vrije structuur). Het plan van de opening is dan klaar.
- G. De c-pion is geruild (cxd5 of ...dxc4 zonder terugpakken): de opstelling verliest haar fundament.
- H. Rustige stelling zonder ruil: als doelen 1 tot en met 5 zijn behaald maar de zetlimiet nog niet bereikt is, volgt de overgang pas na 2 extra zetten. Zo begint de zoeker niet te vroeg in een gesloten stelling.

Een profiel mag een eigen `end_triggers`-lijst hebben (bv. voor gambits). Algemene triggers B, C en D gelden altijd.

## 2. Overgang na het einde

Zoals in `fase_overgangen_plan.md`:
- de eerste 4 plies na de opening stelt de policy top-5 voor en beslist de zoeker (alpha-beta met quiescence);
- de SafetyFilter blijft in alle fases;
- bij onzekerheid kiest de zoeker, niet de policy.

## 3. Tests (eerst schrijven)

- Wit speelt 1.c4 2.Nc3 3.g3 4.Bg2 5.Nf3 in meerdere volgordes: de score is gelijk (transpositie).
- Pion op e4 blokkeert Bg2: straf geldt; dezelfde stelling na een ruil: straf weg.
- `opp_center`: centrumweging x1,5; de opstelling telt nog mee maar minder.
- Veiligheid: nooit een opstellingsbonus voor een zet die een stuk weggeeft (FEN-regressies uit de partij: geen 8.Nxd5, 9.Qxd5, 10.Ng5).
- Fase: de opening eindigt bij materiaal <= 90% (test met één en twee lichte-stuk-ruilen), bij een pionruil op d5 en bij ply 24.
- Vergrendeling: de bot keert nooit terug naar de opening.
- Wedstrijd: >= 50 partijen tegen Stockfish Skill 0-3, W/D/L met interval; geen stuk gratis weggegeven in de eerste 15 zetten.

## 4. Kalibratie

- Begin met de beginwaarden uit spec 1, daarna `calibrate_phase.py`: meet winstkans-regret per ply-bucket voor policy en zoeker. Kies `max_ply` waar de zoeker de policy overtreft.
- Controleer of de opstellingsgewichten na supervised training wegzakken naar bijna 0. Zo ja: Stockfish vindt de opstelling niet nodig en het was alleen een prior. Zo nee: de heuristiek voegt echt iets toe.
- Kalibreer en test op gescheiden partijen (split op partij-id).

## 5. Suggesties voor het totaalbeeld

- Fase-einde per profiel, niet één globale grens: gesloten openingen (Engels, Londen) mogen langer duren dan open openingen met tactiek.
- "Opstelling klaar" (trigger E/H) is belangrijker dan de zetlimiet; de zetlimiet is het vangnet.
- Voeg `opening_profile_score` als feature toe aan de supervised dataset en doe een ablatie (met en zonder).
- Voeg een tweede, eenvoudig profiel toe (bv. Londen) om te testen of de structuur generaliseert, pas nadat Engels werkt.
- Leg keuzes vast in een experimentenlogboek (gewicht, trigger, winst), zodat je ze kunt verdedigen in de opdracht.
