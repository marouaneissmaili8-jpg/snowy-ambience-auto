# Snowy Ambience Auto

Bot YouTube 100 % automatique **sans aucune banque d'images** : chaque jour, pour
chaque chaîne, il **génère de zéro** une vidéo d'ambiance cozy de 3 h (scène
hivernale AI unique + animation douce), un son calme distinct (feu de cheminée
doux + nappe ambiante), une miniature photo brute sans texte, et la publie à
**18:00 (Africa/Casablanca)** via YouTube.

## Pipeline quotidien

Pour la chaîne `N` (`1`, `2`, `3`) :

1. **Image** : génération IA (Pollinations, modèle `zimage`) d'un décor unique
   (chambre/cabane cozy, feu doré + neige froide derrière les fenêtres), prompt
   de la chaîne + seed différent à chaque vidéo.
2. **Boucle animée sans couture** : clip de `loop_seconds` (16 s) rendu en local
   (numpy/PIL) — zoom/pan lent périodique, vacillement du feu centré sur la
   cheminée détectée, braises qui montent, **neige qui tombe uniquement dans les
   fenêtres**, poussières dorées, vignette. Aucune retouche de l'image.
3. **Vidéo 3 h** : la boucle est répétée en *stream copy* (pas de ré-encodage),
   plafond ~4 Mbps.
4. **Son calme** : nappe ambiante douce (progression d'accords + seed différents
   selon l'historique) + crackle de feu synthétisé doux, mixés **très calmes**
   (feu devant, nappe discrète, ~-18 dB moyen, ~-4.5 dB max, limiteur 0.58).
5. **Miniature** : l'image générée brute, redimensionnée 1280×720 (aucun texte).
6. **Upload YouTube** : privé + `publishAt` = prochaine 18:00 Casablanca
   (YouTube publie tout seul à l'heure exacte), miniature posée, titre/desc/tags
   depuis `channels.json`.
7. **État** : ajoute l'upload à `state/channel_N.json` (varier prompts, titres,
   seeds, accords sans jamais répéter la même vidéo).

## Planification

### GitHub Actions (cloud, recommandé)

`.github/workflows/daily.yml` :
- `schedule`: `0 14 * * *` UTC (15:00 Maroc) → build + upload,
  `publishAt` = 18:00 `Africa/Casablanca`.
- `workflow_dispatch`: tester (`test=true` → boucle courte, aucun upload) ou
  lancer une seule chaîne (`channel=1|2|3`).

**Secrets à créer** (Settings → Secrets and variables → Actions) :

| Secret | Contenu |
|---|---|
| `YOUTUBE_TOKEN_CH1` | JSON de `tokens/channel_1.json` |
| `YOUTUBE_TOKEN_CH2` | JSON de `tokens/channel_2.json` |
| `YOUTUBE_TOKEN_CH3` | JSON de `tokens/channel_3.json` |
| `POLLINATIONS_API_KEY` | clé API Pollinations (génération des images) |

> **Minutes** : dépôt **public** = minutes Actions illimitées (les secrets ne
> sont jamais visibles). Dépôt privé = 2 000 min/mois gratuites ; un run
> quotidien (~25-35 min × 3 chaînes en parallèle) tient juste.
>
> ⚠️ La clé Pollinations est vérifiée par `gen.pollinations.ai` (l'ancienne API
> `image.pollinations.ai` renvoie 503). La clé dans `~/cozy-bot/.env` marche
> (penser à retirer les guillemets autour).

### Local (secours)

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python daily.py --channel 1 --test        # test court, sans upload
./venv/bin/python daily.py --channel 1 --no-upload   # rendu 3 h sans upload
./venv/bin/python daily.py --channel 1               # rendu + upload programmé 18:00
./venv/bin/python daily.py --channel 1 --now-public  # upload public immédiat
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
4. Accepte → le token est sauvé dans `tokens/channel_3.json` et la chaîne
   autorisée est affichée (titre, handle, id).
5. Copie le contenu du fichier dans le secret GitHub `YOUTUBE_TOKEN_CH3`.

## Structure

```
channels.json              réglages globaux + les 3 chaînes (prompts, titres, tags)
state/channel_N.json       historique uploads (créé/mis à jour par le bot)
daily.py                   orchestrateur (--channel N / --all / --test / --no-upload)
auth_youtube.py            flow OAuth local -> tokens/channel_N.json
lib/scene.py               image IA + boucle animée sans couture (numpy/PIL)
lib/audio.py               assemblage son calme (feu doux + nappe, mix discret)
lib/fire.py                générateur crackle de feu doux (100 % synthétisé)
lib/calm_music.py          nappe ambiante douce (100 % originale)
lib/thumbnail.py           miniature = image brute, 1280×720
lib/clips.py               helpers JSON (état)
lib/youtube.py             upload, publishAt, miniature
.github/workflows/daily.yml  cron quotidien (3 chaînes en parallèle)
```

## Champs d'une chaîne (`channels.json`)

```json
{
  "id": 1,
  "name": "Snowy Hearth Ambience",
  "theme": "snowy bedroom",
  "default_tags": ["cozy snowy bedroom", "..."],
  "titles": ["Cozy Snowy Bedroom Ambience ❄️🔥 Falling Snow & Crackling Fireplace for Deep Sleep", "..."],
  "scene_prompts": ["cozy luxury log cabin bedroom at night, ...", "..."]
}
```

- `scene_prompts` : 10 décors (le suffixe style « ultra-realistic cinematic… »
  est ajouté automatiquement par `lib/scene.py`).
- `titles` : titres sans « 3 hours », choisis en rotation.
- Description : générée automatiquement (ambiance, audio original, hashtags).

## Notes

- **Quota YouTube** : 1 upload = 1 600 unités ; 10 000 unités/jour/projet → 6
  uploads/jour max, donc 3 chaînes × 1/jour passe large.
- **OAuth consent screen** : l'app `cozybot-2` doit être *In production* (sinon
  le refresh token expire au bout de 7 jours).
- **Miniatures personnalisées** : la chaîne doit être vérifiée (téléphone) pour
  afficher la miniature perso ; sinon YouTube en génère une, le script continue.
- **Temps de rendu** : image ~15 s, boucle 16 s (~3,5 min), son 3 h (~8 min),
  mux (~20 s) → ~12-15 min par chaîne sur un PC ; sur runner GitHub ~25 min.
- **Rien n'est stocké en git** : vidéos, sons, thumbnails et tokens sont ignorés
  (`.gitignore`), seuls le code, la config et `state/` sont versionnés.
