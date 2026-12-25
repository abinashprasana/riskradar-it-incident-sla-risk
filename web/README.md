# KAIROS: the site

A static Next.js site that explains the study as a photographic darkroom. No server, database or analytics.

```bash
npm install
npm run dev      # local
npm run build    # static export to out/
npx serve out    # preview the built site
```

## The idea

A print developing in a tray stands for a ticket becoming clear one event at a time. The clock shows
*chronos*, the hours that really passed. The print shows *kairos*, what the model knew. A light switch
runs through the whole page: the red safelight shows what the model knew, and white light shows what
happened.

## Where things are

| Path | What it holds |
|---|---|
| `src/data/` | Results written by `python scripts/export_web_data.py`. Don't edit by hand; `tests/test_web_data.py` compares them with the study |
| `src/lib/light.ts` | The light switch. It allows one change per fade, so the red room can't be made to flash (WCAG 2.3.1) |
| `src/lib/gl.ts` | The WebGL the two effects share, including how a print develops: shadows first |
| `src/components/RoomCanvas.tsx` | The hero room. A depth image lets near things slide past far ones, and the liquid moves where it is touched |
| `src/components/DevelopCanvas.tsx` | The print in the tray. Both canvases stop drawing once settled, and plain images show without WebGL |
| `src/components/KairosMark.tsx` | The logo: a clock face cut by a K, with the slice between the hands as the moment to act. `icon.svg`, `favicon.ico` and `apple-icon.png` in `src/app/` are the same drawing with wider cuts |
| `src/components/DarkroomClock.tsx` | The dial, which doubles as a slider |
| `src/components/sections/` | One file per section, in page order in `src/app/page.tsx` |
| `public/art/` | Still images made with Higgsfield: the room in both lights and its depth, the tray, two phone prints, and the tongs, loupe and pencil. The dial and the sheet in the room are blank, and code draws on them |

`src/app/opengraph-image.jpg` is a capture of the hero with the logo kept and the menu and buttons hidden. Retake it if the
hero changes.

## Rules worth keeping

- Outcomes are never shown by colour alone, and never under the safelight.
- Text over a photograph needs its contrast checked against the photograph, in both lights.
- With reduced motion, prints appear finished and nothing moves by itself.
- The site address comes from `VERCEL_PROJECT_PRODUCTION_URL`, with the live address as the fallback.
