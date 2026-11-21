# Hand-masking real ad frames (brief for annotators)

Goal: ground-truth masks of **branding** for the stage-1 segmenter of this repo (class-agnostic:
"is this pixel branding of any company"). Frames are 640x360 PNGs under
`data/real_ads/frames/<video>/tNNNN.png` (NNNN = time in 1/10 s). Tool: `ml/real_ads.py`; below, `ra` stands for
`python -I ml/real_ads.py` run from the repo root (paths below are relative to it). Frames,
sheets, grids and checks are not in git: `ra extract` and `ra sheet` rebuild them from the videos
listed in manifest.tsv.

## Per video
1. Read `data/real_ads/sheets/<video>.png` (contact sheet, frame names in yellow) to triage.
2. Pick ~5-9 frames: every frame with clearly visible branding (logos, wordmarks, emblems, end
   cards, packaging, vehicle badges, jersey/kit logos, app icons, store badges, brand channel bugs),
   plus 1-2 negatives you are confident contain no branding. Skip near-duplicates.
3. `ra grid <video> <frame>` -> read `data/real_ads/grids/<video>__<frame>.png`: the frame at 2x with a
   20 px grid labelled in frame units (640x360). For small logos: `ra grid <video> <frame> --crop x0,y0,x1,y1`
   (4x zoom, 10 px grid, labels still in frame units).
4. Write `data/real_ads/ann/<video>.json`:
   ```json
   {"t0105": {"brand": [[309,218,341,231]]},
    "t0592": {"brand": [[[290,165],[283,176],[278,188],[364,165]]], "ignore": [[30,25,640,160]]},
    "t0025": {"brand": []}}
   ```
   Also add `"brand_names": [...]`, one entry per `"brand"` shape in the same order: the brand
   whose logo it is, lower-case slug (`"nike"`, `"coca-cola"`, `"mcdonald-s"`, `"t-mobile"`),
   or `"unknown"` if you cannot tell. (For the stage-2 brand classifier.) Example:
   `{"t0105": {"brand": [[309,218,341,231], [[290,165],[283,176],[278,188]]], "brand_names": ["nike", "gatorade"]}}`
   shape = `[x0,y0,x1,y1]` box or `[[x,y],...]` polygon in frame units. Tight; one polygon per logo
   preferred, overlapping shapes are fine. A frame with `"brand": []` is a checked negative. Frames not
   listed are unused.
5. `ra check <video>` -> read `data/real_ads/checks/<video>.png` (brand red, ignore yellow; a 2-3 px
   ignore ring is added automatically around brand shapes). Fix misaligned shapes and re-check until good.

## Policy
- **brand**: any logo / wordmark / emblem of any company, incl. vehicle badges and grille emblems,
  packaging logos, app icons, store badges, brand channel bugs, sponsor boards, kit logos.
- **ignore** (`"ignore"` shapes): slogans/taglines, URLs, phone numbers, legal text, brand names in plain
  body font (captions/subtitles), team wordmarks, product names, uploader/third-party watermarks
  (e.g. "COLORIBUS.COM", "Best Cars Web Site"), marks too small or blurry to outline, packaging/bottle
  bodies around a logo, fictional in-ad brands you are unsure of.
- **not marked**: ordinary text, numbers, prices, UI icons.
- Wrong download (content not the named brand): still annotate whatever branding is there, and say so.
- Parody / misspelled wordmarks set in a real brand's logotype (with its emblem) are **brand**;
  logo-like badges of the advertiser (e.g. a responsible-drinking "e" badge) are **brand**.
- Round or irregular logos: polygons (8-16 points), not rectangles; a box over a round logo labels
  background as branding.
- Ignore boxes must not cover brand shapes (split them around the logo).
- Trademark design marks count as logos when clearly visible: adidas three stripes (on shoes, sleeves,
  trousers), the Nike swoosh, the Levi's Red Tab, the Burberry check is NOT (pattern -> ignore). Blurry or
  partial stripes -> ignore, never unmarked.
- Where a person/object occludes a logo, outline only the visible part of the logo, not the occluder.
- Responsible-drinking/gambling badges (GambleAware, "take time to think") and rating marks (ESRB) are
  **brand**; uploader/third-party video watermarks (iSpot.tv, CapCut, TikTok handles) are **ignore**.
- Model / trim badges and product names ("1500 SST", "Q6 e-tron", "BRAVIA") are **ignore**; sub-brands
  with their own logotype (Mustang pony, Bronco, Jumpman) are **brand**.
- Procter & Gamble slug: `p-and-g`.
- Brand mascots / characters (Michelin Man, GEICO gecko, Tony the Tiger, Duo owl) are not logos: **ignore**
  when prominent (don't leave them unmarked, don't use the frame as a negative). A mascot printed as the
  logo graphic itself (Michelin end-card Bibendum inside the logo box, Little Caesar emblem) is brand.

## Rules
Only write under `data/real_ads/ann/` (plus the grids/checks the tool makes). Don't edit code,
other videos, or anything else; don't commit. Report briefly per video: frames, brand shapes,
doubtful calls.
