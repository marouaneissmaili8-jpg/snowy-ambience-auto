# Snowy Ambience Auto

Bot YouTube 100 % automatique **sans banque d'images et sans API d'images** :
chaque jour, pour chaque chaîne, il **peint et anime de zéro** une scène cozy
hivernale (code Python + ffmpeg uniquement), fabrique un son calme original
(feu doux + nappe ambiante), génère une miniature photo brute sans texte, et
publie la vidéo à l'heure du créneau de la chaîne via YouTube.

## Les 3 chaînes

| # | Chaîne | Thème | Publication (Africa/Casablanca) |
|---|---|---|---|
| 1 | Snowy Hearth Ambience | chambre de cabane enneigée | **18:00** |
| 2 | Kiro Tapes | salon de cabane enneigée | **18:10** |
| 3 | Blush & Hearth | coin lecture / fenêtre enneigée | **18:20** |

Durées : rotation par chaîne dans `channels.json` (`durations_seconds`) —
des soirées complètes de **3 h** et quelques vidéos de **1 h 30**.
Les titres ne contiennent jamais « 3 hours ».

## Pipeline quotidien

Pour la chaîne `N` (`1`, `2`, `3`) :

1. **Peinture procédurale** (`lib/painting.py`) : la pièce est dessinée entièrement
   en code (PIL 2× puis downscale) — murs en rondins, cheminée en pierre avec
   flammes, lit/plaid, tapis, fenêtre panoramique ou double, rideaux, couronne,
   guirlande lumineuse, étagère, cadre, chat, extérieur nuit (lune, montagnes,
   sapins, cabane lointaine, neige). Variété : 4 layouts (miroir / fenêtres),
   7 palettes, décor aléatoire seedé, palette préférée par chaîne.
2. **Boucle animée sans couture** (`lib/scene.py`, 16 s @ 24 fps) : zoom/pan
   périodique, **flammes animées** dans l'âtre, vacillement de la lumière du
   feu, braises qui montent, **neige qui tombe uniquement dans les fenêtres**,
   guirlande qui scintille, bougies, poussières dorées, vignette. Rendu numpy/PIL
   pipé en RGB brut vers libx264 (crf 18, plafond ~4 Mbps).
3. **Vidéo longue** (`lib/video.py`) : la boucle est répétée en *stream copy*
   (aucun ré-encodage) jusqu'à la durée prévue (3 h ou 1 h 30).
4. **Son calme** (`lib/audio.py`, `lib/fire.py`, `lib/calm_music.py`) : crackle
   de feu synthétisé doux (passe-bas) + nappe maj7/9 très discrète, mixés
   **très calmes** (~-18 dB moyen, ~-4.5 dB max, limiteur 0.58), différents à
   chaque vidéo (11 progressions + seeds).
5. **Miniature** (`lib/thumbnail.py`) : l'image générée brute redimensionnée
   1280×720 — **aucun texte, aucun filtre, aucun overlay**.
6. **Upload YouTube** (`lib/youtube.py`) : vidéo privée + `publishAt` au créneau
   de la chaîne (18:00 / 18:10 / 18:20), miniature posée, titre / description
   riche / tags depuis `channels.json`.
7. **État** : `state/channel_N.json` enregistre chaque upload (seeds, durée,
   variante audio, video_id, publishAt) pour varier sans jamais répéter.

## Planification

### GitHub Actions (cloud, recommandé)

`.github/workflows/daily.yml` :
- `schedule`: `0 14 * * *` UTC (15:00 Maroc) → build + upload des 3 chaînes
  en parallèle, `publishAt` = 18:00 / 18:10 / 18:20 `Africa/Casablanca`.
- `workflow_dispatch`: `test=true` (boucle courte, aucun upload) ou
  `channel=1|2|3` pour lancer une seule chaîne.

**Secrets à créer** (Settings → Secrets and variables → Actions) :

| Secret | Contenu |
|---|---|
| `YOUTUBE_TOKEN_CH1` | JSON de `tokens/channel_1.json` |
| `YOUTUBE_TOKEN_CH2` | JSON de `tokens/channel_2.json` |
| `YOUTUBE_TOKEN_CH3` | JSON de `tokens/channel_3.json` |

> Aucune clé d'API image n'est nécessaire : tout est généré localement.

### Local (secours)

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
ffmpeg -version >/dev/null     # ffmpeg doit être installé

./venv/bin/python daily.py --channel 1 --test        # test court, sans upload
./venv/bin/python daily.py --channel 1 --no-upload   # rendu complet, sans upload
./venv/bin/python daily.py --channel 1               # rendu + upload programmé
./venv/bin/python daily.py --channel 1 --now-public  # upload public immédiat
./venv/bin/python daily.py --channel 1 --duration 5400   # forcer 1 h 30
```

## Autoriser une chaîne YouTube (OAuth)

Le client OAuth `cozybot-2` (`client_secrets.json`, non versionné) sert pour
les 3 chaînes : il faut juste autoriser chaque chaîne (brand account) une fois.

```bash
./venv/bin/python auth_youtube.py --channel 3 --port 8765
```

1. Ouvre l'URL affichée dans Chrome.
2. Connecte-toi avec le compte Google qui possède la chaîne.
3. Sur l'écran de consentement, **choisis la bonne chaîne/brand account**.
4. Le token est écrit dans `tokens/channel_N.json` (+ `.meta.json` avec le nom
   de la chaîne).

## Structure

```
channels.json              config des 3 chaînes (titres, descriptions, tags, durées, créneaux)
daily.py                   pipeline quotidien (peinture → boucle → son → mux → upload)
auth_youtube.py            helper OAuth par chaîne
lib/painting.py            peinture procédurale des pièces cozy (100 % code)
lib/scene.py               boucle animée sans couture (feu, neige, lumière)
lib/calm_music.py          nappe ambiante douce (11 progressions)
lib/fire.py                crackle de feu synthétisé doux
lib/audio.py               mix calme (feu devant, nappe discrète)
lib/video.py               boucle stream-copy + mux + probe
lib/youtube.py             upload, publishAt, miniature, tokens
lib/thumbnail.py           miniature brute 1280×720 sans texte
.github/workflows/daily.yml  cron quotidien + workflow_dispatch
```
