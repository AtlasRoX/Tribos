# The worn path: the visual design of Tribos

## The idea

A *τρίβος* is a path that exists because people walked it, again and again. A result becomes reliable in the same way: somebody
else takes another route and arrives at the same place. So in every Tribos picture **a line is a claim, and its form shows how
it was checked**. An argument alone is a row of dots. Two separate calculations that agree are two lines that part and meet. A
statement that Lean accepted is a paved band.

The logo already holds the idea. Its three parts leave three gaps, and the gaps are three paths that meet in one point. The
ground behind it is the map of a real surface with the same shape: the monkey saddle *z = x³ − 3xy²*, where three valleys meet.

## Lines: how far a claim was checked

The names are those of the app (`TIER_LABEL` in `web/src/services/campaignService.ts`), from the weakest to the strongest.

| Dark page | Light page | Level | Form |
| :---: | :---: | :--- | :--- |
| ![](../assets/brand/seal-argued-dark.svg) | ![](../assets/brand/seal-argued-light.svg) | Argued | separate dots |
| ![](../assets/brand/seal-sourced-dark.svg) | ![](../assets/brand/seal-sourced-light.svg) | Sourced | dashes that start at a post |
| ![](../assets/brand/seal-computed-dark.svg) | ![](../assets/brand/seal-computed-light.svg) | Computed | one line |
| ![](../assets/brand/seal-replicated-dark.svg) | ![](../assets/brand/seal-replicated-light.svg) | Replicated | two lines that part and meet |
| ![](../assets/brand/seal-certified-dark.svg) | ![](../assets/brand/seal-certified-light.svg) | Certified | two lines with ties |
| ![](../assets/brand/seal-lean-dark.svg) | ![](../assets/brand/seal-lean-light.svg) | Lean-verified | a paved band |

The end of a line is the status of a whole answer: a filled disc (verified), a ring with a centre (checked), a bar across the path
(failed), an open broken ring without a path (not evaluated). The files are `state-*.svg`.

The forms differ without their colours, so the marks also work in print and for people who do not tell the colours apart. Never
draw a stronger line than the check allows, not even for decoration.

## Colours

All of them come from `web/src/app/globals.css`.

| Meaning | Dark | Light | Token |
| :--- | :--- | :--- | :--- |
| The map sheet | `#0c151d` | `#f3f6f8` | `--bg-primary` |
| The mark, words | `#f4f9fc` | `#0b1a25` | `--text-heading` |
| The path; what can be acted on | `#6fb4ec` | `#0a4c86` | `--accent` |
| Checked | `#4fd1a5` | `#0b7a5b` | `--nvidia-green` |
| Proved in Lean | `#b7b3f5` | `#5a4bb0` | `--domain-violet` |
| Taken from others, or going back | `#f0b45b` | `#935000` | `--warning` |
| Contradicted | `#ff8a80` | `#b3261e` | `--danger` |
| Not known yet | `#8297a6` | `#546878` | `--text-faint` |

Green is only for what was checked. One flat colour for each thing: no gradients, no glow, no shadows.

## Type and shapes

- Google Sans, the typeface of the app: Bold for the name and for stations, Medium for the rest. Sentence case.
- In the SVG files the words are outlines, so they look the same everywhere. Each important word is also in the alternative text.
- Lines have round ends. A station is a ring, an end point is a disc. The path of a banner comes in from the left.
- Corners as in the app: 8 for controls, 12 for strips, 16 for large sheets.
- On a phone a banner is a third as wide. Words in the wide pictures are for a full page; pictures with words have a second file,
  `*-phone-*`, for less than 600 px.

## Motion

- One motion only: something goes along the path. A path is worn in once; after that a dot walks it, slowly, and rests.
- The picture is complete without motion. Nothing needed for understanding appears only while it moves.
- Nothing flashes, shakes or turns. A round takes 8 s or more; only the progress line is quicker.
- `prefers-reduced-motion` stops everything, and the finished picture stands.

## In the README

Show both pages with `<picture>`, and write the alternative text:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/strip-checked-dark.svg">
  <img src="docs/assets/readme/strip-checked-light.svg" width="100%" alt="Six pieces of path, from loose dots to a paved band.">
</picture>
```

One strip belongs to one section, under its heading. The strip shows what the section says. It has no words, so the heading stays
real text.

## In the app

Nothing in the app uses these parts yet. This is where they fit:

| Place | Part | How |
| :--- | :--- | :--- |
| Start page and empty lists | `empty-*.svg` | Three traces that nobody has walked. One sentence and one button below it. |
| A step that is running (plan panel, research round) | `progress-*.svg` | In front of the name of the step. Keep the name: the picture alone does not say what runs. |
| Findings (`TierSeal` in `ResearchLab.tsx`) | `seal-*.svg` | Before the word, never in place of it. |
| Status line of an answer (`verificationState.ts`) | `state-*.svg` | *Verified*, *checked*, *problems* and *not evaluated* match the four files. |
| Cover of a thesis, about window | `mark.svg`, `contours.svg` | The level lines in the colour of a border, the mark on top. |

`mark.svg` and `contours.svg` have no colour of their own: inline in a page they take the colour of the text (`currentColor`).
For the other parts, copy the shapes into a component and use the tokens above.

## On public pages

The website has the look of the launch film: a pixel lake by day and by night, a road of bricks, stone bridges and the
traveller with the staff. The scenes are code (`website/src/world.js`), not pictures. The rules above still hold there:

- Green is only for what was checked. A bridge is finished only where a claim is proved.
- Dark blue ground, flat colours, square corners. The type is Google Sans Flex.
- One scene in view moves at a time, and `prefers-reduced-motion` stops them all.

## Files and changes

| Folder | Contents |
| :--- | :--- |
| `docs/assets/readme/` | Hero, path diagram, strips, buttons; `shot-*.webp`: screenshots of the app, laid on the map |
| `docs/assets/brand/` | Mark, level lines, seals, states, empty state, progress |

Every SVG file has a `-dark` and a `-light` version, except `mark.svg` and `contours.svg`. They are drawn by `draw.py` in this folder.
Change the script, not the files:

```sh
python docs/design/draw.py --fonts DIR
```

`DIR` holds `GoogleSans-Medium.ttf` and `GoogleSans-Bold.ttf`, which are free under the SIL Open Font License.

A screenshot shows a real answer: the crop may leave parts out, but nothing inside it is changed. Formulas stand on the left and the
graph on the right; in the `-phone` version the graph is below. Take only answers whose values were checked.
