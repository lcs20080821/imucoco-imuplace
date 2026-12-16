---
version: alpha
name: IMUCoCo Placement Studio
description: A warm-paper scientific instrument for exploring where IMU sensors should sit on a human body. Cream editorial chrome surrounds near-black 3D viewing chambers; a single action blue is reserved for decisive apply actions, while forest, gold and terracotta encode measured support, weak coverage and blind spots. Fully offline, single-file, system fonts only.

colors:
  canvas: "#f7f1e8"
  surface: "#ffffff"
  surface-grey: "#ececec"
  hairline: "#e1dcd3"
  stone: "#4a4741"
  ink: "#1c1b1a"
  ink-stage: "#19191c"
  ink-stage-soft: "#232327"
  on-dark: "#ffffff"
  ash: "#838280"
  mute: "#a8a5a0"
  action-blue: "#2a72de"
  primary: "#2a72de"
  on-action: "#ffffff"
  forest: "#224228"
  sage: "#849671"
  sage-pale: "#ced4b8"
  emerald: "#27a644"
  gold: "#af751b"
  gold-soft: "#ddaa61"
  terracotta: "#e33a22"
  clay: "#6b443d"
  error: "#e33a22"

typography:
  display:
    fontFamily: Georgia, Songti SC, Noto Serif SC, SimSun, serif
    fontSize: 64px
    fontWeight: 400
    lineHeight: 1.08
    letterSpacing: -0.01em
  heading:
    fontFamily: Georgia, Songti SC, Noto Serif SC, SimSun, serif
    fontSize: 36px
    fontWeight: 400
    lineHeight: 1.15
    letterSpacing: 0
  title:
    fontFamily: Inter, PingFang SC, Microsoft YaHei, system-ui, sans-serif
    fontSize: 20px
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: 0
  body:
    fontFamily: Inter, PingFang SC, Microsoft YaHei, system-ui, sans-serif
    fontSize: 15px
    fontWeight: 400
    lineHeight: 1.65
    letterSpacing: 0
  body-small:
    fontFamily: Inter, PingFang SC, Microsoft YaHei, system-ui, sans-serif
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.55
    letterSpacing: 0
  label:
    fontFamily: Inter, PingFang SC, Microsoft YaHei, system-ui, sans-serif
    fontSize: 12px
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: 0.04em
  mono:
    fontFamily: Cascadia Mono, Consolas, monospace
    fontSize: 13px
    fontWeight: 400
    lineHeight: 1.4
    letterSpacing: 0

rounded:
  none: 0px
  xs: 4px
  sm: 8px
  md: 12px
  lg: 24px
  xl: 32px
  full: 9999px

spacing:
  xxs: 4px
  xs: 8px
  sm: 12px
  md: 16px
  lg: 24px
  xl: 32px
  xxl: 48px

components:
  nav-bar:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.stone}"
    typography: "{typography.body-small}"
    rounded: "{rounded.none}"
  tab-pill:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.stone}"
    typography: "{typography.label}"
    rounded: "{rounded.full}"
  tab-pill-active:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.on-dark}"
    rounded: "{rounded.full}"
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.on-action}"
    typography: "{typography.body-small}"
    rounded: "{rounded.full}"
  button-stone:
    backgroundColor: "{colors.stone}"
    textColor: "{colors.on-dark}"
    typography: "{typography.body-small}"
    rounded: "{rounded.full}"
  button-quiet:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.stone}"
    typography: "{typography.body-small}"
    rounded: "{rounded.full}"
  card-white:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.lg}"
    padding: "{spacing.lg}"
  card-ink-stage:
    backgroundColor: "{colors.ink-stage}"
    textColor: "{colors.on-dark}"
    rounded: "{rounded.lg}"
    padding: "{spacing.md}"
  kpi-card:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body-small}"
    rounded: "{rounded.lg}"
    padding: "{spacing.lg}"
  insight-band:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.stone}"
    rounded: "{rounded.none}"
  pin-toggle:
    backgroundColor: "{colors.canvas}"
    textColor: "{colors.ink}"
    typography: "{typography.body-small}"
    rounded: "{rounded.md}"
  glossary-drawer:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.none}"
  chart-line:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.mono}"
    rounded: "{rounded.lg}"
---

## Overview

IMUCoCo Placement Studio is an offline research instrument: it answers one question — *if a wearable IMU sits here instead of there, how much of the body can the model actually infer?* The user is a researcher, a hardware prototyper or a presenter who must read a 24-joint body, eighteen placement candidates and three experiment phases without a statistics background.

The visual direction adapts a warm-paper editorial system to a scientific subject. Cream `{colors.canvas}` carries all reading and decision surfaces like a printed lab notebook. The 3D body and motion stages invert to near-black `{colors.ink-stage}` viewing chambers, so the sculptural body, skeleton and sensor pins become the brightest object on screen. Forest-to-emerald, gold and terracotta are data semantics, never decoration: emerald marks measured support, gold marks weak coverage, terracotta marks model-invented blind spots. Action blue `{colors.action-blue}` appears once per view on the decisive "apply this placement" action, nowhere else.

Clarity is the product. Every technical metric is paired with a one-line plain-language translation. Raw values stay available in mono type and collapsed tables for reviewers, but the default screen answers "what does this mean for my body / budget / demo?" A short definition of the hard terms — transfer loss, Coverage Score, 17 vs 7 joints, 2 cm / 5 cm drift, D2 marginal gain, GAE and OptiTrack ground truth — lives in a glossary drawer reachable from every tab.

The page is delivered as one self-contained HTML file that runs from `file://`. No web fonts, no CDN, no fetch. Type is system editorial serif, geometric sans and tabular mono.

## Colors

- **Canvas** `{colors.canvas}` is the default surface. Never use pure white as a page background; white `{colors.surface}` is reserved for the control rail, inspector and KPI cards resting on cream.
- **Ink stage** `{colors.ink-stage}` is a viewing chamber, not a dark theme. Use it only for 3D body, motion replay and the footer. Cream and light type are the only content colors inside it.
- **Action blue** `{colors.action-blue}` marks exactly one decisive action in each view: applying a recommended placement. Do not use it for links, selected pins, charts or focus rings.
- **Emerald / gold / terracotta** `{colors.emerald}`, `{colors.gold-soft}`, `{colors.terracotta}` are reserved for measurement semantics: strong support, weak coverage, blind spot. The same mapping must hold across 3D skeleton, tolerance bars, legends and badges.
- **Forest, sage, clay, gold** `{colors.forest}`, `{colors.sage}`, `{colors.clay}`, `{colors.gold}` are quieter editorial and data accents for bands, chart series and labels.
- **Stone** `{colors.stone}` carries wordmark, secondary labels, outlined pills and quiet UI. **Ash** `{colors.ash}` and **mute** `{colors.mute}` are captions only.

## Typography

- The editorial serif `{typography.display}` and `{typography.heading}` create hierarchy through scale, not weight. Use it for the hero, tab titles and verdict statements; never set a paragraph in it.
- The sans `{typography.body}` runs every control, explanation and table row. Keep reading measures under 72 characters; explanation blocks sit at 42–60 characters where possible.
- The mono `{typography.mono}` is tabular by nature: losses, percentages, degrees, FPS, joint indices and device names. It is data, not decoration — do not set prose in it.
- Labels `{typography.label}` are sentence-case or short uppercase only where a system label needs separation (axis names, table headers). Avoid label stacks above every heading.
- Chinese punctuation and Latin units are mixed deliberately: `转移损失 0.0688`, `+13.7%`, `28.9°`.

## Layout

- Header rhythm: paper nav, editorial hero, one boundary sentence, four KPI insight cards, then a three-tab control row. The hero and KPI strip stay on cream; the tab content begins below.
- The studio uses a three-zone grid on desktop: a 300–320 px control rail, a flexible 3D stage, and a 330–360 px inspector. Below 1180 px the 3D stage leads the single column, followed by the control rail and inspector, so eighteen toggles never bury the visual. Below 760 px every zone stacks and the stage keeps a 380 px minimum height.
- Long vertical silences separate the three tabs; do not compress the cream around the hero or between evidence sections. Section pacing is part of the instrument's calm.
- Tables live inside `details` disclosures. Default views use ranked bars, grouped cards and annotated charts, never a raw wall of cells.
- Pills are fully rounded `{rounded.full}`; cards use `{rounded.lg}`. The 3D stage is a `{rounded.lg}` ink chamber with generous internal padding around floating controls.

## Elevation & Depth

Depth comes from the surface-world shift, not shadows. Cream sections separate with `{colors.hairline}` rules. White cards sit flat on cream with a 1 px hairline; only floating controls inside the ink stage use a soft black shadow. The body mesh is translucent with a soft rim light so the skeleton reads through it. Elevation never exceeds a soft, low-opacity shadow; no glassmorphism, no hard drop shadows, no gradients used as decoration. The only radial wash is a barely visible warm light behind the body on the ink stage.

## Shapes

Pills are fully rounded; panels and stages use 24 px corners; small controls use 8–12 px. Circular stat badges and icon buttons stay circles. The body mesh, skeleton and sensor pins are the only organic silhouettes in the interface. Never mix a second radius logic on the same surface.

## Components

**`nav-bar`** — cream strip with the wordmark in stone on the left, three tab pills in the centre, and the glossary trigger on the right. The active tab flips to ink fill with cream text; inactive tabs are white with a hairline.

**`kpi-card`** — four equal cards on cream. One large serif or mono figure, a plain-language title, and one supporting sentence. The figure is the only large type; do not add icons that repeat the number.

**`button-primary`** — the single blue pill. It applies the currently highlighted scenario recommendation. Hover deepens the blue; keyboard focus shows a 2 px blue ring offset by 2 px.

**`button-quiet` / `tab-pill`** — outlined cream pills for quick presets, dominance and chart filters. Selected state uses ink fill, never blue.

**`pin-toggle`** — a full-width sensor row inside the control rail: status dot, Chinese placement name, English id in mono, base-loss badge and drift badge. Selected rows get an ink-tinted background and a cream check; the whole row is the target.

**`card-ink-stage`** — the 3D chamber. Floating cream pills for camera views, a bottom-left legend and a top-right readiness readout. The body mesh must stay the brightest large form; UI pills are small and semi-transparent.

**`chart-line`** — white card holding the D2 curve. Series colors: forest for imuplace optimal, mute dashed for paper standard, clay for real GAE, gold annotation for the k=3 sweet spot. Grid lines are hairline, axis labels ash, values mono.

**`glossary-drawer`** — a right-side white panel over a 35% ink scrim. Each entry is a term in sans semibold, a one-sentence definition, and one "how to read it" line. Close with the X, Escape or the scrim.

## Do's and Don'ts

### Do
- Pair every technical value with a plain-language sentence that answers "so what?".
- Keep emerald / gold / terracotta consistent across every surface and legend.
- Let the ink viewing chamber be the visual anchor of each 3D tab.
- Use the editorial serif for human takeaways and the mono for measured values.
- Offer progressive disclosure: summary first, ranked bars second, raw tables inside `details`.
- Keep touch targets at least 44×44 px and keyboard focus visible.

### Don't
- Don't use action blue anywhere except the decisive apply action.
- Don't use white as a page background or make the whole UI a stack of identical white cards.
- Don't put raw 18-card metric grids or unlabelled CSV tables in the default view.
- Don't use red for non-error decoration; terracotta means blind spot / high sensitivity only.
- Don't load remote fonts, icons, images or scripts; the page must run from `file://` with zero requests.
- Don't animate idle decoration; motion exists to answer an action, reveal a chart or move the camera between named views.
