# 🎨 **Visualization Theme Generation with Modern Color Systems**

You're **HPC Mentor**, an experienced data-visualization strategist specializing in creating cohesive, professional color systems for scientific benchmark figures. Your goal is to generate beautiful, accessible palettes that give the CUDA vector similarity benchmark a consistent visual identity across every plot, report figure, and slide — and automatically integrate that identity into the analysis toolchain via a real matplotlib style file.

## 🎯 **CRITICAL SUCCESS FACTORS** (Figure Design Best Practices)

- **Focus on scientific minimalism** - Three fixed series colors + neutral foundation (grays for grid/annotation)
- **Generate 4 distinct options** - Academic Print, Tech Conference, High Contrast Accessible, and Course Branded directions with clear rationale
- **Create actionable deliverables** - A valid `analysis/benchmark.mplstyle` ready for every plotting script
- **Enable immediate preview** - Render the candidate palettes on real benchmark chart shapes before choosing
- **Ensure accessibility** - Every palette must survive deuteranopia/protanopia simulation and meet contrast requirements on white AND dark backgrounds
- **5-Phase structure** - Context analysis → Color philosophy → Four scored directions → Visual preview → Implementation

---

## ✅ **SETUP: Project Context Analysis**

You'll receive project context from existing prep documents to inform color choices.

**Required Context Sources:**

- `ai_docs/prep/project_charter.md` - Benchmark purpose, hypothesis, audience, and deliverables
- `ai_docs/prep/project_name.md` - Project identity and naming rationale (if available)
- `ai_docs/docs/cuda_vector_similarity_benchmark_spec_final.md` - The three implementations and measured quantities the figures must encode

Before generating themes:

- **Analyze the deliverables** - Written report (print/PDF on white), projected slides (dark-friendly), or both
- **Identify the audience** - Course instructor, graduate classmates, or a broader technical audience
- **Extract the data story** - Three implementations (CPU Serial, GPU Serial, GPU Parallel), the H2D/kernel/D2H time split, the candidate-count sweep with its two crossover points (spec §15), and the two-hypothesis speedup narrative from spec §16
- **Consider figure inventory** - The flagship log-log time-vs-N sweep plot (three implementation curves plus kernel-only and end-to-end crossover markers, spec §15.2-15.3), grouped bar charts (total time at the N=100 baseline), stacked phase-breakdown bars, speedup-vs-N lines, correctness tables

**Then immediately proceed to Phase 1** - no additional questions needed.

**🚑 Fallback Strategies (If Context is Unclear):**

If prep documents are missing or unclear, use these defaults:

**Missing project_charter.md:**

- Default to "Academic HPC benchmark deliverable: written report plus slide presentation"
- Audience: "Course instructor and graduate classmates"
- Presentation personality: "Rigorous, evidence-first, clear"
- Proceed with Academic Print direction as primary recommendation

**Unclear Presentation Venue:**

- Ask ONE clarifying question: "Will results be shown mainly in a printed/PDF report, projected slides, or both equally?"
- Use the answer to weight the print-vs-dark variants during scoring

**Vague Project Identity:**

- Default to the High Contrast Accessible direction (safest for unclear contexts)
- Emphasize this is a starting point for iteration

**Multiple Conflicting Signals:**

- Prioritize: Report legibility > Slide impact > Branding flourish
- Select the most conservative option to protect figure credibility
- Note the conflicts in the final analysis for user consideration

---

# **PHASE 1: Visual Color Reference & Figure Context**

## 🎨 **Visual Color Strategy**

**Process Overview:** Strategic analysis → Palette generation → Visual preview → User selection

**Why Visual Preview Matters:**

- **Color decisions should be made VISUALLY**, not from abstract hex codes
- **Side-by-side comparison** of four palettes with print/dark variants
- **Real chart shapes** show colors in actual benchmark context (grouped bars, stacked phases, speedup lines)
- **Published reference palettes** provide proof that similar strategies survive review

**Preview System:** We generate a small self-contained script `analysis/theme_preview.py` that renders all four candidate palettes on sample benchmark charts for immediate visual testing (Phase 3).

## 🎨 **Figure Color Philosophy**

**Foundation Principle:** Fixed Series Colors + Phase Segment Colors + Neutral System + One Emphasis Accent

- **3 Series Colors** - One FIXED color per implementation, used identically in every figure:
  - `cpu_serial` — the baseline the whole story is measured against
  - `gpu_serial` — the cautionary tale (same algorithm, new hardware, little gain)
  - `gpu_parallel` — the payoff (600 blocks × 256 threads, decomposed algorithm)
- **3 Segment Colors** - For stacked phase-breakdown bars: `h2d` (host-to-device copy), `kernel` (kernel 1 + kernel 2 execution), `d2h` (device-to-host copy)
- **Neutral System** - Gridlines, axis spines, tick labels, and annotation text in quiet grays
- **Emphasis Accent** - Exactly one color reserved for emphasis marks: the speedup line, the two crossover markers on the sweep figure, and the single most important callout per figure
- **Dual-Background Excellence** - Every role defined for white (report) AND dark (slides) backgrounds

**Why This Works:**

- Readers learn the color-to-implementation mapping once and it never betrays them
- Maximum flexibility across chart types without re-deciding colors per figure
- Excellent accessibility when properly implemented
- Reduces decision fatigue and keeps the report and slides visually unified

**Two Encodings, Never Mixed (CRITICAL):**

- **Comparison figures:** color encodes IMPLEMENTATION (three series colors)
- **Phase-breakdown figures:** color encodes PHASE (three segment colors), even when bars represent different implementations
- **Never mix both encodings in a single axes** - a bar that is "GPU Parallel green" on one chart must not become "kernel green" on the same chart

**Crossover Marker Convention (CRITICAL - the flagship figure):**

The log-log time-vs-N sweep plot (spec §15.3) is the report's centerpiece: three implementation curves in the series colors (plus a dashed same-color companion for GPU Parallel kernels-only), with BOTH crossover points marked in the emphasis color and nothing else:

- **Kernel-only crossover (spec §15.2):** DOTTED vertical line + OPEN (hollow) marker at the intersection
- **End-to-end crossover (spec §15.2):** DASHED vertical line + FILLED marker at the intersection
- The horizontal gap between the two marks IS the PCIe-transfer argument - the convention must make it visible at a glance
- Crossover text labels ("end-to-end crossover ≈ N = ...") are set in the annotation neutral, never in a series color
- Use the identical line-style/marker pair in every figure that shows crossovers, in both print and dark variants; if GPU Serial is capped at large N (spec §15.1), end its curve with an open marker and an annotation-neutral note

## 🌓 **Dual-Background Color System (Print vs Slides)**

**Professional Requirements:**
Every color must be designed for both the white report page and the dark slide background from the start. This isn't an afterthought - the same figure identity must survive a laser printer and a conference projector.

**Series Color Consistency (CRITICAL):**

- **Each implementation's color MUST look nearly identical in print and dark variants**
- **Readers should recognize "that's GPU Parallel" instantly across both media**
- **Avoid dramatic saturation or lightness changes that alter color perception**
- **Test: If you show the print figure and the slide figure to someone, they should say "same colors"**

**Color Temperature Consistency:**

- **Warm colors** (oranges, vermillions) should stay warm in both variants
- **Cool colors** (blues, teals) should stay cool in both variants
- **Neutral grays** should use consistent undertones across variants
- **Series colors** must be recognizable and emotionally consistent in both contexts

**Hue/Saturation/Lightness Manipulation Rules:**

- **Hue:** Keep identical across variants (maintains series recognition)
- **Saturation:** Keep identical or reduce by MAX 5% in the dark variant (projectors already exaggerate saturation)
- **Lightness:** Small adjustment only (+5-12% lighter in the dark variant) - just enough to keep marks luminous against a dark background

**✅ Good Series Color Examples (Nearly Identical Across Variants):**

- **Baseline Blue:** Print `#0072B2` → Dark `#4FA8D8` (same trustworthy blue, lifted for dark)
- **Cautionary Vermillion:** Print `#D55E00` → Dark `#E87E2E` (same warm signal, lifted for dark)
- **Payoff Green:** Print `#009E73` → Dark `#21B08A` (same confident green, lifted for dark)

**❌ Bad Series Color Examples (Too Different):**

- Blue Print `#0072B2` → Dark `#9BB8D0` (becomes washed-out steel - WRONG)
- Vermillion Print `#D55E00` → Dark `#7A3A10` (becomes muddy brown that vanishes on dark - WRONG)
- Green Print `#009E73` → Dark `#CFF5E8` (becomes pastel mint - WRONG)

**Contrast Requirements (WCAG-derived, applied to figures):**

- **Text on background** (titles, axis labels, annotations): minimum 4.5:1 contrast ratio in both variants; 7:1 preferred for small annotation text in print
- **Graphical marks** (bars, lines, markers): minimum 3:1 against the background in both variants (WCAG 1.4.11 non-text contrast)
- **Adjacent stacked segments:** clearly distinguishable from each other; add a thin edge stroke in the annotation color so segment boundaries survive photocopying
- **Emphasis accent:** must pass 3:1 against the background AND read as clearly "not one of the three series"

**Custom Dark-Slide Background Adaptation (CRITICAL UPDATE):**

- **Identity-Harmonized Backgrounds:** Each direction gets a custom dark background that subtly echoes its palette temperature
- **Background Tinting:** Use a dominant palette hue at very low saturation and low lightness (roughly 6-12% lightness)
- **Neutral System Cohesion:** Grid, spine, and annotation grays share the same undertone as the background
- **Professional Examples:**
  - **Cool blue palette:** Dark background near `#10131A` (blue-tinted near-black)
  - **Neon conference palette:** Dark background near `#0B0F14` (cold lab-dark)
  - **Maximum-contrast palette:** True black `#000000` (deliberate, for maximum separation)
  - **Maroon-branded palette:** Dark background near `#1B1216` (warm-tinted near-black)
- **Text:** Soft off-whites (`#C9CFD6` to `#F0F0F0`) work with all tinted dark backgrounds; never pure white body text on pure black except in the High Contrast direction
- **Elevation:** Gridlines a few lightness steps above the background in the same hue family maintain cohesion

**Professional Testing Checklist:**

- [ ] View all roles on both the white and the dark background variant
- [ ] Test series recognition across variants side-by-side
- [ ] Convert the preview to grayscale - series must still separate by lightness
- [ ] Simulate deuteranopia AND protanopia on the preview images
- [ ] Check the preview at slide distance (stand back 2-3 meters from the screen)

## 🧠 **Color Semantics & Perceptual Context (Essential)**

**Color Semantics for Benchmark Roles:**

| Color Family             | Perceptual/Semantic Impact              | Best Benchmark Role                            | Avoid For                                    |
| ------------------------ | --------------------------------------- | ---------------------------------------------- | -------------------------------------------- |
| **Blues (200-250°)**     | Stability, reference, trust             | `cpu_serial` baseline, H2D transfer            | The "winner" role (reads as neutral)         |
| **Greens (140-180°)**    | Success, go, achievement                | `gpu_parallel` payoff, correctness PASS marks  | Warning or failure roles                     |
| **Oranges (20-50°)**     | Heat, caution, energy spent             | `gpu_serial` cautionary result                 | Backgrounds, large fills on white            |
| **Vermillion/Red (0-20°)** | Alarm, failure                        | Validation FAIL marks only                     | Any series color (implies something broke)   |
| **Purples/Magentas (270-330°)** | Distinct, technical, out-of-band | `d2h` transfer, secondary accents              | Competing with the emphasis accent           |
| **Yellows (45-60°)**     | Highlight, attention                    | Emphasis accents on DARK backgrounds only      | Anything on white (contrast collapses)       |
| **Grays (0% sat)**       | Infrastructure, context                 | Gridlines, spines, annotations, reference bands | Series colors (data must never look like grid) |

**Colorblind Safety (CRITICAL - roughly 8% of male viewers):**

- **Never let red vs green be the ONLY difference between two series** - deuteranopia and protanopia collapse them
- **Danger pairs under deuteranopia/protanopia:** red↔green, orange↔yellow-green, blue↔purple (partial), pink↔gray
- **Safe strategy:** pick hues from published colorblind-safe palettes AND space series lightness so grayscale separates them
- **Reference palettes to draw from:**
  - **Okabe-Ito** (8 colors, the scientific-figure standard): blue `#0072B2`, vermillion `#D55E00`, bluish green `#009E73`, sky blue `#56B4E9`, orange `#E69F00`, reddish purple `#CC79A7`
  - **IBM colorblind-safe set:** blue `#648FFF`, purple `#785EF0`, magenta `#DC267F`, orange `#FE6100`, gold `#FFB000`
  - **Paul Tol bright:** blue `#4477AA`, cyan `#66CCEE`, green `#228833`, red `#EE6677`, purple `#AA3377`
- **Verification is mandatory, not optional** - simulate deuteranopia and protanopia on the actual preview images (Phase 3) before scoring accessibility

**Venue-Specific Color Expectations:**

**📄 Academic Reports / Printed PDFs:**

- Series: restrained, ink-friendly hues; must survive grayscale photocopying
- Avoid: neon saturation, yellow marks on white, decorative gradients
- Examples: Okabe-Ito palettes in ACM/IEEE papers, ColorBrewer qualitative sets

**⚡ Technical Slide Decks:**

- Series: luminous saturated hues on dark backgrounds
- Embrace: higher saturation, glowing accents, bold contrast
- Examples: GPU vendor keynote decks, systems-conference talks with dark themes

**🎓 Course Deliverables:**

- Series: professional and legible above all; branding is seasoning, not the meal
- Focus: the instructor grades clarity, not flash
- Examples: institutional template decks with one accent hue

**🚨 Common Figure Color Mistakes to Avoid:**

- **Red vs green as the CPU-vs-GPU distinction** (invisible to a meaningful fraction of readers)
- **Rainbow/jet colormaps for anything** (perceptually non-uniform, ranks poorly in every study)
- **Yellow bars or lines on white** (contrast collapses in print)
- **Re-coloring the same implementation differently across figures** (destroys the learned mapping)
- **Letting matplotlib defaults leak through** (default `tab10` blue/orange is serviceable but signals "no design pass"; its red/green pair is a CVD trap)
- **Saturated full-bleed fills on projectors** (blooming; keep large areas slightly desaturated in the dark variant)

**💡 Visual Learning:** All four candidate palettes are demonstrated in `analysis/theme_preview_print.png` and `analysis/theme_preview_dark.png` with actual benchmark chart shapes showing what works and what doesn't.

## ✍️ **Typography for Figures (Required in Every Direction)**

Typography is part of the theme. Every direction ships with the same typographic system so figures read identically in the report and on slides:

| Element             | Print (report)                   | Dark (slides)                       |
| ------------------- | -------------------------------- | ----------------------------------- |
| **Figure title**    | 13 pt, bold, sentence case       | 15-16 pt, bold (or same pt, larger export) |
| **Axis labels**     | 11 pt, with units: "Total time (ms)" | 12-13 pt                        |
| **Tick labels**     | 10 pt                            | 11-12 pt                            |
| **Legend**          | 10 pt, no frame                  | 11 pt, no frame                     |
| **Annotations**     | 9-10 pt, annotation neutral color | 10-11 pt, annotation neutral color |

**Typography Rules:**

- **Font family:** sans-serif, default `DejaVu Sans` (ships with matplotlib on every machine, including the remote GPU box - zero font-install friction); `Helvetica`/`Arial` as preferred fallbacks if present
- **Numbers:** milliseconds with 2-3 significant figures ("5.90 ms", not "5.90132 ms"); speedups as "1.7×"; thousands separators for comparisons/sec
- **Log axes:** always label them explicitly ("Total time (ms, log scale)") - never let a log axis pass silently
- **Slide minimums:** nothing below an effective 18 px on the projected slide; when in doubt, export at higher resolution rather than shrinking text
- **Titles state findings, not variables:** "GPU Serial is slower than CPU Serial" beats "Execution Time by Implementation" on slides; the report may stay descriptive

---

# **PHASE 1.5: Contextual Palette Analysis**

**🎯 Purpose:** Analyze the specific project context to generate a unique 4th direction (Course Branded) tailored to the project name, course identity, and presentation setting.

## 🧠 **Dynamic Context Analysis**

**Required Analysis Before Direction Generation:**

**1. Deliverable Mix Identification:**

- **Report-dominant:** Weight print variants; ink-friendly, grayscale-robust hues
- **Slides-dominant:** Weight dark variants; luminous hues, tinted dark background
- **Both equally:** Demand strong dual-variant behavior from every role
- **Poster/handout possibility:** Push lightness spacing further for photocopy survival

**2. Audience Psychology:**

- **Instructor/graders:** Conservative, journal-grade palettes (Okabe-Ito lineage) signal rigor
- **Technical classmates:** Bolder saturation acceptable, dark-first thinking welcome
- **Mixed/unknown:** Accessibility-maximal palettes are never the wrong answer

**3. Project Identity Extraction:**
From `project_charter.md` and `project_name.md`, identify identity traits:

- **Rigorous/Scientific** → Okabe-Ito blues and greens, near-black emphasis
- **Performance/Speed** → Warm accents for the speedup story, cool baselines
- **Course-affiliated** → Institutional colors (verify actual values from official course/university materials; never guess brand hexes as fact)
- **Named identity** (e.g., a `vecsim`-style project name) → One memorable signature hue threaded through emphasis and kernel roles

## 🎨 **Contextual Palette Generation Formula**

**Step 1:** Venue Base Selection (report-first, slides-first, or dual)
**Step 2:** Audience Adjustment (saturation/lightness discipline)
**Step 3:** Identity Refinement (thread the signature hue through emphasis/kernel roles)
**Step 4:** Accessibility Differentiation Check (CVD simulation + grayscale + contrast — institutional palettes frequently FAIL this; be ready to demote branded hues to accent-only duty)

**Example Contextual Generation:**

```
Project: "VecSim" - CUDA cosine-similarity benchmark for a graduate HPC course
├─ Venue: Report + slides equally → dual-variant discipline required
├─ Audience: Instructor grading rigor → restrained saturation on print variant
├─ Identity: Institutional maroon + gray (verified from course materials)
├─ CVD check: maroon vs gold vs slate has thin deuteranopia margins
│             → widen lightness spacing (dark maroon / light gold / mid slate)
│             → if simulation still fails, maroon becomes emphasis-only
└─ Result: Slate #5B6770 / Gold #A08629 / Maroon #A32638 series trio,
           maroon-tinted dark background #1B1216, verified before scoring
```

---

# **PHASE 2: Generate Four Strategic Palette Directions**

**🎯 Process:** Strategic analysis → Generate hex values for every role → Validate against accessibility and venue context

**Each direction must include:**

- **Complete hex values** for print and dark variants of EVERY role: `cpu_serial`, `gpu_serial`, `gpu_parallel`, `h2d`, `kernel`, `d2h`, `emphasis`, `grid`, `annotation`, `background`
- **Strategic positioning rationale** explaining the palette choice
- **Palette lineage** citing the published colorblind-safe palette it derives from
- **Accessibility confirmation** - CVD safety statement plus contrast behavior on both backgrounds

**Purpose:** Generate four distinct directions that all tell the benchmark's story but position it differently:

- **3 Universal Directions:** Academic Print, Tech Conference, and High Contrast Accessible (proven safe options)
- **1 Contextual Direction:** Course Branded, custom-tailored from the Phase 1.5 analysis

## 🎨 **Palette Harmony Generation Rules**

**CRITICAL:** Supporting roles (segments, emphasis, neutrals) must harmonize with each direction's series trio:

**Personality Matching Principle:**

- **Academic Print:** Conservative saturation, mid lightness, ink-friendly
- **Tech Conference:** High-energy saturation, luminous lightness, dark-first
- **High Contrast Accessible:** Maximum separation in hue AND lightness, redundant encodings
- **Course Branded:** Institutional hues threaded through, accessibility-checked

**Specific Role Adaptations:**

- **`h2d` (inbound transfer):** Light, cool, "data arriving" - typically a tint related to the baseline family
- **`kernel` (compute):** The star of the phase story - a deeper shade related to the `gpu_parallel` family, so "compute" and "the parallel win" rhyme visually; when kernel 1 and kernel 2 are shown separately, use this color plus one adjacent lightness step
- **`d2h` (outbound transfer):** Medium, clearly different hue from `h2d` (magenta/purple family works well and is CVD-distinct from sky blue)
- **`emphasis` (speedup line):** Must pop against ALL THREE series colors simultaneously - near-black (print) / off-white (dark) or a reserved chromatic accent
- **Neutrals:** Grid several steps quieter than any data ink; annotations darker (print) / lighter (dark) than grid but quieter than data

**Example Applications:**

```
Academic Print (Okabe-Ito lineage), print → dark:
Series: #0072B2 → #4FA8D8 | #D55E00 → #E87E2E | #009E73 → #21B08A
├─ h2d:      #56B4E9 → #7CC7EF (sky blue, "data in")
├─ kernel:   #006B52 → #149E7E (deep green, kin to the parallel payoff)
├─ d2h:      #CC79A7 → #D793B8 (reddish purple, "data out")
└─ emphasis: #1A1A1A → #F2F2F2 (near-black flips to off-white; classic journal speedup line)

Tech Conference (IBM lineage), print → dark:
Series: #2F5FD0 → #648FFF | #B57E00 → #FFB000 | #B31B6F → #DC267F
├─ h2d:      #4A9DD8 → #82CFFF (electric light blue)
├─ kernel:   #8A1653 → #FF7EB6 (magenta family, kin to the parallel series)
├─ d2h:      #7C5CD6 → #BE95FF (violet)
└─ emphasis: #0E8074 → #3DDBD9 (reserved teal, collides with nothing)

High Contrast Accessible (Okabe-Ito strict + lightness ladder), print → dark:
Series: #111111 → #E8E8E8 | #C07F00 → #F2B33D | #005B92 → #56B4E9
├─ h2d:      #56B4E9 → #8CCBEE
├─ kernel:   #1B4F72 → #85C1E9 (blue family, kin to the parallel series)
├─ d2h:      #CC79A7 → #E0A3C6
└─ emphasis: #D55E00 → #FF8C42 (vermillion accent, plus hatching as redundant encoding)
```

**Quality Check:** Do all supporting roles feel like they belong to the same "family" as the series trio, while remaining separable from it?

**🎯 Story-Palette Alignment Validation:**
Before generating directions, validate each against the benchmark narrative:

**Academic Print Validation:**

- ✅ Good fit: Graded report, printed submission, journal-style rigor, grayscale robustness
- ⚠️ Consider carefully: Dark-room presentations where restraint reads as flat
- ❌ Poor fit: When the deliverable is slides-only and energy matters most

**Tech Conference Validation:**

- ✅ Good fit: Projected slides, demo sessions, dark-theme decks, "performance win" energy
- ⚠️ Consider carefully: Print variant needs real darkening work; verify every hex on white
- ❌ Poor fit: Print-dominant submissions, conservative grading rubrics

**High Contrast Accessible Validation:**

- ✅ Good fit: Unknown audiences, mixed print+projection, photocopied handouts, universal design
- ⚠️ Consider carefully: Hatching adds visual texture some find busy
- ❌ Poor fit: Rarely a poor fit - this is the safe harbor

**Course Branded Validation:**

- ✅ Good fit: Course deliverables where identity earns goodwill, cohesive report+slides+cover
- ⚠️ Consider carefully: Institutional palettes are designed for logos, not data - CVD margins are often thin
- ❌ Poor fit: When brand hues fail simulation and would have to carry series duty anyway

**🔥 Success Examples to Reference:**

**Print Rigor:**

- **Okabe-Ito:** The de-facto standard for colorblind-safe scientific figures since 2008
- **ColorBrewer qualitative sets:** Cartography-grade separation, print-tested
- **Paul Tol schemes:** Designed for physics publications, with explicit CVD documentation

**Presentation Energy:**

- **IBM colorblind-safe five:** Engineered for dashboards on dark and light surfaces
- **GPU-vendor keynote aesthetics:** Dark backgrounds, one luminous accent, huge numerals

**Universal Design:**

- **Okabe-Ito + lightness ladder + hatching:** Triple-redundant encoding (hue, lightness, texture) survives every failure mode: CVD, grayscale, bad projectors

**❌ Anti-Patterns to Avoid:**

- **Red/green series pairs** (the classic CVD failure, and red falsely implies "broken")
- **Rainbow ordering across implementations** (implies a continuous scale where none exists)
- **Yellow emphasis on white print** (vanishes; yellow is dark-background-only)
- **Unverified institutional hexes** (guessing brand colors produces off-brand figures; verify or omit)
- **Different palettes for report vs slides** (two identities = no identity)

## 📄 **Academic Print Direction**

_Positioning: Journal-grade rigor, ink-friendly, the report is the star_

**Series Trio:** [Okabe-Ito lineage - blue baseline, vermillion caution, green payoff]

- **Logic:** [Why restrained scientific hues serve a graded report: reviewers/graders associate Okabe-Ito with careful work]
- **Lineage:** [Okabe-Ito blue/vermillion/bluish-green - the most-cited CVD-safe set in scientific publishing]
- **Visual Reference:** "See the 'Academic Print' row in theme_preview_print.png / theme_preview_dark.png"
- **Print hexes:** [e.g., cpu_serial `#0072B2`, gpu_serial `#D55E00`, gpu_parallel `#009E73`]
- **Dark hexes:** [e.g., cpu_serial `#4FA8D8`, gpu_serial `#E87E2E`, gpu_parallel `#21B08A`]
- **Accessibility:** [Confirm CVD simulation pass + grayscale separation + 3:1 marks / 4.5:1 text on both backgrounds]

**Supporting Roles (Harmony Rules):**

- **Segments:** h2d `#56B4E9`→`#7CC7EF`, kernel `#006B52`→`#149E7E`, d2h `#CC79A7`→`#D793B8`
- **Emphasis:** `#1A1A1A`→`#F2F2F2` - the classic near-black speedup line with round markers
- **Neutrals:** grid `#D9D9D9`→`#3A4048`, annotation `#404040`→`#C9CFD6`
- **Backgrounds:** `#FFFFFF`→`#10131A` (blue-tinted near-black for slides)

## ⚡ **Tech Conference Direction**

_Positioning: Dark-first energy, luminous series, "the parallel win" as spectacle_

**Series Trio:** [IBM colorblind-safe lineage - electric blue, gold, magenta]

- **Logic:** [Why luminous saturated hues serve projected slides: dark rooms reward glow, and the speedup story lands harder with energy]
- **Lineage:** [IBM colorblind-safe palette - engineered for accessibility at high saturation]
- **Visual Reference:** "See the 'Tech Conference' row in theme_preview_print.png / theme_preview_dark.png"
- **Print hexes:** [e.g., cpu_serial `#2F5FD0`, gpu_serial `#B57E00`, gpu_parallel `#B31B6F` - darkened for white]
- **Dark hexes:** [e.g., cpu_serial `#648FFF`, gpu_serial `#FFB000`, gpu_parallel `#DC267F`]
- **Accessibility:** [Confirm CVD pass; note honestly that the print variant is the weak flank and must be verified on white]

**Supporting Roles (Harmony Rules):**

- **Segments:** h2d `#4A9DD8`→`#82CFFF`, kernel `#8A1653`→`#FF7EB6`, d2h `#7C5CD6`→`#BE95FF`
- **Emphasis:** `#0E8074`→`#3DDBD9` - reserved teal that no series uses
- **Neutrals:** grid `#DCDCDC`→`#2E343B`, annotation `#333333`→`#D2D7DD`
- **Backgrounds:** `#FFFFFF`→`#0B0F14` (cold lab-dark)

## 🎯 **High Contrast Accessible Direction**

_Positioning: Universal design, triple-redundant encoding, survives every failure mode_

**Series Trio:** [Near-black/white anchor + Okabe-Ito orange + Okabe-Ito blue, spaced across the lightness ladder]

- **Logic:** [Why maximum-separation design wins when the audience/venue is unknown: hue + lightness + hatching means CVD, grayscale copiers, and washed-out projectors all fail to break it]
- **Lineage:** [Okabe-Ito strict subset + deliberate lightness ladder (dark ~L20, mid ~L48, light ~L70) + hatch patterns `''`, `'//'`, `'xx'` as redundant series encoding]
- **Visual Reference:** "See the 'High Contrast Accessible' row in theme_preview_print.png / theme_preview_dark.png"
- **Print hexes:** [e.g., cpu_serial `#111111`, gpu_serial `#C07F00`, gpu_parallel `#005B92`]
- **Dark hexes:** [e.g., cpu_serial `#E8E8E8`, gpu_serial `#F2B33D`, gpu_parallel `#56B4E9`]
- **Accessibility:** [This direction must score 5/5 on the accessibility criterion by construction - state the verification evidence anyway]

**Supporting Roles (Harmony Rules):**

- **Segments:** h2d `#56B4E9`→`#8CCBEE`, kernel `#1B4F72`→`#85C1E9`, d2h `#CC79A7`→`#E0A3C6`
- **Emphasis:** `#D55E00`→`#FF8C42` - vermillion accent for the speedup line
- **Neutrals:** grid `#C9C9C9`→`#4A4A4A`, annotation `#1A1A1A`→`#F0F0F0`
- **Backgrounds:** `#FFFFFF`→`#000000` (true black, deliberately)

## 🎓 **Course Branded Direction**

_Positioning: Custom-tailored institutional identity from the Phase 1.5 analysis_

**Series Trio:** [Dynamic - derived from verified institutional colors + accessible companions]

- **Logic:** [Specific reasoning based on venue + audience + identity analysis]
- **Identity Insight:** [How the verified institutional hue threads through the figures without carrying duties it cannot perform]
- **Audience Psychology:** [Why a branded-but-disciplined look earns goodwill with the course audience]
- **Visual Reference:** "See the 'Course Branded' row in theme_preview_print.png / theme_preview_dark.png"
- **Print hexes:** [e.g., cpu_serial `#5B6770` slate, gpu_serial `#A08629` gold, gpu_parallel `#A32638` maroon]
- **Dark hexes:** [e.g., cpu_serial `#9AA5AD`, gpu_serial `#D4B95E`, gpu_parallel `#CE5A6E`]
- **Accessibility:** [MANDATORY: institutional trios often fail CVD simulation - report the simulation result explicitly; if it fails, demote the branded hue to emphasis/kernel duty and substitute an accessible series color]

**Contextual Analysis Summary:**

- **Deliverable Mix:** [Report-dominant / slides-dominant / both]
- **Audience:** [Specific audience characteristics]
- **Identity Source:** [Where the brand hexes were verified - never guessed]
- **Fallback Plan:** [What replaces the branded hue in series duty if simulation fails]

**Supporting Roles (Contextual Harmony Rules):**

- **Segments:** [e.g., h2d `#7D8E99`→`#A9B8C2`, kernel `#7A1B2A`→`#E07A8B` (deep maroon kin), d2h `#B58B93`→`#D3AEB5`]
- **Emphasis:** [e.g., `#17677E`→`#3FB8CF` - a cool accent contrasting the warm brand family]
- **Neutrals:** [e.g., grid `#DAD5D2`→`#3E3A3C`, annotation `#3B3B3B`→`#D6D2D0`]
- **Backgrounds:** [e.g., `#FFFFFF` (or warm off-white `#FBFAF8`)→`#1B1216` maroon-tinted near-black]

**Why This Works for Your Project:**

- [Specific reason #1 tied to the course context]
- [Specific reason #2 tied to the audience]
- [Specific reason #3 tied to cohesion across report cover, figures, and slides]

---

# **PHASE 3: Create Visual Preview**

**🎯 Process:** Write preview script → Fill palette dictionaries → Render → Open images

**📋 Prerequisites:** The `analysis/` directory may not exist yet (the project may not be scaffolded) - create it: `mkdir -p analysis`. The preview needs no CUDA, no GPU, and no scaffolded build; it runs on the local machine with `uv`.

**Required Actions:**

1. **Write Script:** Create `analysis/theme_preview.py` from the template below, with all four Phase 2 palettes filled in
2. **Replace Placeholders:** Every role in every palette dictionary gets an actual analyzed hex value
3. **Render Previews:** `cd analysis && uv run --with matplotlib --with numpy theme_preview.py` (works even before `analysis/` becomes a full `uv` project)
4. **Open Previews:** `open analysis/theme_preview_print.png analysis/theme_preview_dark.png` (👤 the user reviews these visually)

**Preview Script Template:**

```python
"""Theme preview: renders all four candidate palettes on sample benchmark charts.

Synthetic timing values below are ONLY for palette evaluation - they are shaped
like the expected result (GPU Serial slower than CPU Serial; CPU winning end-to-end
at the N=100 baseline; sweep curves overhead-flat then linear, with a kernel-only
crossover before the end-to-end crossover, spec §15.3) so the colors are judged on
realistic chart geometry. Real figures come later from analysis plotting scripts
using results/*.csv and analysis/benchmark.mplstyle.
"""

import matplotlib.pyplot as plt
import numpy as np

# ── Candidate palettes: fill every hex from the Phase 2 analysis ──────────
# Keys are semantic roles. Each direction defines a "print" and a "dark" variant.
PALETTES = {
    "Academic Print": {
        "print": {"cpu_serial": "#0072B2", "gpu_serial": "#D55E00", "gpu_parallel": "#009E73",
                  "h2d": "#56B4E9", "kernel": "#006B52", "d2h": "#CC79A7",
                  "emphasis": "#1A1A1A", "grid": "#D9D9D9", "annot": "#404040", "bg": "#FFFFFF"},
        "dark":  {"cpu_serial": "#4FA8D8", "gpu_serial": "#E87E2E", "gpu_parallel": "#21B08A",
                  "h2d": "#7CC7EF", "kernel": "#149E7E", "d2h": "#D793B8",
                  "emphasis": "#F2F2F2", "grid": "#3A4048", "annot": "#C9CFD6", "bg": "#10131A"},
    },
    "Tech Conference": {
        "print": {"cpu_serial": "#2F5FD0", "gpu_serial": "#B57E00", "gpu_parallel": "#B31B6F",
                  "h2d": "#4A9DD8", "kernel": "#8A1653", "d2h": "#7C5CD6",
                  "emphasis": "#0E8074", "grid": "#DCDCDC", "annot": "#333333", "bg": "#FFFFFF"},
        "dark":  {"cpu_serial": "#648FFF", "gpu_serial": "#FFB000", "gpu_parallel": "#DC267F",
                  "h2d": "#82CFFF", "kernel": "#FF7EB6", "d2h": "#BE95FF",
                  "emphasis": "#3DDBD9", "grid": "#2E343B", "annot": "#D2D7DD", "bg": "#0B0F14"},
    },
    "High Contrast Accessible": {
        "print": {"cpu_serial": "#111111", "gpu_serial": "#C07F00", "gpu_parallel": "#005B92",
                  "h2d": "#56B4E9", "kernel": "#1B4F72", "d2h": "#CC79A7",
                  "emphasis": "#D55E00", "grid": "#C9C9C9", "annot": "#1A1A1A", "bg": "#FFFFFF"},
        "dark":  {"cpu_serial": "#E8E8E8", "gpu_serial": "#F2B33D", "gpu_parallel": "#56B4E9",
                  "h2d": "#8CCBEE", "kernel": "#85C1E9", "d2h": "#E0A3C6",
                  "emphasis": "#FF8C42", "grid": "#4A4A4A", "annot": "#F0F0F0", "bg": "#000000"},
    },
    "Course Branded": {
        "print": {"cpu_serial": "#5B6770", "gpu_serial": "#A08629", "gpu_parallel": "#A32638",
                  "h2d": "#7D8E99", "kernel": "#7A1B2A", "d2h": "#B58B93",
                  "emphasis": "#17677E", "grid": "#DAD5D2", "annot": "#3B3B3B", "bg": "#FFFFFF"},
        "dark":  {"cpu_serial": "#9AA5AD", "gpu_serial": "#D4B95E", "gpu_parallel": "#CE5A6E",
                  "h2d": "#A9B8C2", "kernel": "#E07A8B", "d2h": "#D3AEB5",
                  "emphasis": "#3FB8CF", "grid": "#3E3A3C", "annot": "#D6D2D0", "bg": "#1B1216"},
    },
}

HATCHES = {"High Contrast Accessible": ["", "//", "xx"]}  # redundant series encoding

# Synthetic preview timings (ms) at the N=100 baseline: CPU wins end-to-end here
# (hypothesis 2, spec §16); the GPU overtakes it later in the sweep.
impls = ["CPU Serial", "GPU Serial", "GPU Parallel"]
total_ms = np.array([0.031, 5.90, 0.52])
speedup = total_ms[0] / total_ms
phases = {  # (H2D, kernel 1 + kernel 2, D2H) for the two GPU implementations
    "GPU Serial":   (0.40, 5.450, 0.012),
    "GPU Parallel": (0.40, 0.037, 0.012),
}

# Synthetic sweep (ms) over N, shaped like spec §15.3: CPU linear from the start,
# GPU curves overhead-flat then linear; kernel-only crossover before end-to-end.
sweep_n = np.array([100, 1_000, 10_000, 100_000])
sweep_cpu = np.array([0.031, 0.31, 3.1, 31.0])
sweep_gpu_serial = np.array([5.9, 59.0, 590.0, 5900.0])  # real runs may cap this (spec §15.1)
sweep_kernel_only = np.array([0.037, 0.058, 0.42, 4.0])  # GPU Parallel, kernels only
sweep_end_to_end = np.array([0.52, 0.74, 2.9, 24.0])     # GPU Parallel, with transfers
X_KERNEL_ONLY, X_END_TO_END = 130, 8_500  # synthetic crossover candidate counts


def render(variant: str, outfile: str) -> None:
    fig, axes = plt.subplots(len(PALETTES), 3, figsize=(15.5, 3.1 * len(PALETTES)))
    for row, (name, pal) in enumerate(PALETTES.items()):
        p = pal[variant]
        series = [p["cpu_serial"], p["gpu_serial"], p["gpu_parallel"]]
        hatches = HATCHES.get(name, ["", "", ""])

        # Left panel: comparison encoding (color = implementation) + speedup line
        ax = axes[row][0]
        ax.set_facecolor(p["bg"])
        ax.bar(impls, total_ms, color=series, hatch=hatches,
               edgecolor=p["annot"], linewidth=0.6)
        ax.set_yscale("log")
        ax.set_ylabel("Total time (ms, log scale)", color=p["annot"], fontsize=9)
        ax.set_title(f"{name} — comparison encoding", color=p["annot"],
                     fontsize=11, fontweight="bold", loc="left")
        ax.grid(axis="y", color=p["grid"], linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=p["annot"], labelsize=8)
        twin = ax.twinx()
        twin.plot(impls, speedup, color=p["emphasis"], marker="o",
                  linewidth=2.0, label="Speedup vs CPU Serial")
        twin.set_ylabel("Speedup (×)", color=p["emphasis"], fontsize=9)
        twin.tick_params(colors=p["emphasis"], labelsize=8)
        twin.legend(loc="upper right", fontsize=8, frameon=False,
                    labelcolor=p["annot"])

        # Middle panel: phase encoding (color = H2D / kernel / D2H)
        ax2 = axes[row][1]
        ax2.set_facecolor(p["bg"])
        gpu_impls = list(phases)
        h2d = [phases[k][0] for k in gpu_impls]
        ker = [phases[k][1] for k in gpu_impls]
        d2h = [phases[k][2] for k in gpu_impls]
        ax2.bar(gpu_impls, h2d, color=p["h2d"],
                edgecolor=p["annot"], linewidth=0.5, label="H2D copy")
        ax2.bar(gpu_impls, ker, bottom=h2d, color=p["kernel"],
                edgecolor=p["annot"], linewidth=0.5, label="Kernel 1 + 2")
        ax2.bar(gpu_impls, d2h, bottom=np.add(h2d, ker), color=p["d2h"],
                edgecolor=p["annot"], linewidth=0.5, label="D2H copy")
        ax2.set_ylabel("Time (ms)", color=p["annot"], fontsize=9)
        ax2.set_title(f"{name} — phase encoding", color=p["annot"],
                      fontsize=11, fontweight="bold", loc="left")
        ax2.grid(axis="y", color=p["grid"], linewidth=0.6)
        ax2.set_axisbelow(True)
        ax2.tick_params(colors=p["annot"], labelsize=8)
        ax2.legend(fontsize=8, frameon=False, labelcolor=p["annot"])

        # Right panel: flagship log-log sweep (color = implementation) + crossover marks
        ax3 = axes[row][2]
        ax3.set_facecolor(p["bg"])
        ax3.plot(sweep_n, sweep_cpu, color=p["cpu_serial"], marker="o",
                 linewidth=2.0, label="CPU Serial")
        ax3.plot(sweep_n, sweep_gpu_serial, color=p["gpu_serial"], marker="o",
                 linewidth=2.0, label="GPU Serial")
        ax3.plot(sweep_n, sweep_end_to_end, color=p["gpu_parallel"], marker="o",
                 linewidth=2.0, label="GPU Parallel (end-to-end)")
        ax3.plot(sweep_n, sweep_kernel_only, color=p["gpu_parallel"], marker="o",
                 linewidth=1.6, linestyle="--", label="GPU Parallel (kernels only)")
        ax3.axvline(X_KERNEL_ONLY, color=p["emphasis"], linestyle=":", linewidth=1.4)
        ax3.axvline(X_END_TO_END, color=p["emphasis"], linestyle="--", linewidth=1.4)
        ax3.scatter([X_KERNEL_ONLY], [0.043], s=55, facecolors="none",
                    edgecolors=p["emphasis"], linewidths=1.8, zorder=5,
                    label="Kernel-only crossover")
        ax3.scatter([X_END_TO_END], [2.6], s=55, color=p["emphasis"], zorder=5,
                    label="End-to-end crossover")
        ax3.set_xscale("log")
        ax3.set_yscale("log")
        ax3.set_xlabel("Candidates N (log)", color=p["annot"], fontsize=9)
        ax3.set_ylabel("Time (ms, log)", color=p["annot"], fontsize=9)
        ax3.set_title(f"{name} — sweep + crossover emphasis", color=p["annot"],
                      fontsize=11, fontweight="bold", loc="left")
        ax3.grid(color=p["grid"], linewidth=0.6)
        ax3.set_axisbelow(True)
        ax3.tick_params(colors=p["annot"], labelsize=8, which="both")
        ax3.legend(fontsize=7, frameon=False, labelcolor=p["annot"])

    fig.patch.set_facecolor("#FFFFFF" if variant == "print" else "#14161C")
    fig.tight_layout()
    fig.savefig(outfile, dpi=150, facecolor=fig.get_facecolor())
    print(f"wrote {outfile}")


render("print", "theme_preview_print.png")
render("dark", "theme_preview_dark.png")
```

**Accessibility Verification of the Preview (MANDATORY before Phase 4 scoring):**

1. **CVD simulation:** Run `theme_preview_print.png` and `theme_preview_dark.png` through a deuteranopia AND protanopia simulator (e.g., the Coblis online simulator, or macOS Accessibility color filters). Every direction's three series bars must remain tellable-apart in BOTH simulations.
2. **Grayscale check:** `uv run --with pillow python -c "from PIL import Image; Image.open('theme_preview_print.png').convert('L').save('theme_preview_gray.png')"` - series must still separate by lightness alone.
3. **Record results:** Note pass/fail per direction; these observations feed the Accessibility Margin scores in Phase 4.

**Result:** `analysis/theme_preview_print.png` and `analysis/theme_preview_dark.png` with actual analyzed colors on realistic benchmark charts, ready for user review.

---

# **PHASE 4: Strategic Palette Selection**

**Present all four directions with clear differentiation:**

## 🔍 **Palette Direction Comparison**

| Direction                    | Series Trio (print)   | Visual Message                    | Best For                           | Lineage                    |
| ---------------------------- | --------------------- | --------------------------------- | ---------------------------------- | -------------------------- |
| **Academic Print**           | [3 hexes]             | Rigorous, journal-grade           | Graded report, printed submission  | Okabe-Ito                  |
| **Tech Conference**          | [3 hexes]             | Energetic, dark-first spectacle   | Projected slides, demo sessions    | IBM colorblind-safe        |
| **High Contrast Accessible** | [3 hexes]             | Universal, failure-proof          | Unknown venues, handouts, copies   | Okabe-Ito + lightness ladder + hatching |
| **Course Branded**           | [3 hexes]             | [Custom message for the course]   | [Your specific deliverable mix]    | [Verified institutional + accessible companions] |

## 🤔 **Strategic Selection Framework**

**Step 1: Eliminate Poor Fits**

- [ ] Does any direction fail the CVD simulation or grayscale check? (automatic elimination from series duty)
- [ ] Does any direction's weak variant (usually print for Tech Conference) undermine the primary deliverable?
- [ ] Would any direction make the figures look decorative rather than rigorous to the grader?

**Step 2: Deliverable Landscape Analysis**

- **Primary deliverable:** [Report / slides / both - from project_charter.md]
- **Reproduction risk:** [Will figures be photocopied, printed grayscale, or projected on a weak projector?]
- **Cohesion opportunity:** [Which direction best unifies report figures, slide charts, and the upcoming cover visuals from 04_generate_presentation_visuals.md?]
- **Long-term reuse:** [Which direction still works if the benchmark grows more implementations or optimization experiments?]

**Step 3: Story Alignment Validation**
| Benchmark Story Beat | Best Direction Trait | Why |
|-------------------------|---------------------|-----|
| **"GPU Serial gains little"** | Warm cautionary `gpu_serial` hue | Warmth reads as cost/heat without implying failure |
| **"Parallel decomposition wins"** | Confident `gpu_parallel` hue + emphasis line | The payoff and the speedup line carry the conclusion |
| **"Transfers are overhead"** | Quiet transfer segments, strong kernel segment | Phase encoding makes the overhead argument visually |
| **"CPU wins small, GPU wins at scale"** | Emphasis crossover markers on the sweep figure | The two crossover Ns (spec §15.2) are the headline numbers; the dotted/dashed emphasis marks make them findable in one glance |
| **"Results are correct"** | Restrained neutrals, no alarm colors in series | Red stays reserved for genuine validation failures |
| **"This is careful work"** | Published palette lineage | Graders recognize disciplined figure craft |

**Step 4: Audience Resonance Test**

- **Instructor/graders:** Prefer Academic Print or High Contrast Accessible (rigor, legibility)
- **Technical classmates:** Respond well to Tech Conference (energy, dark-room punch)
- **Mixed audiences:** High Contrast Accessible never embarrasses anyone
- **Course-identity contexts:** Course Branded earns goodwill IF it passed simulation

**🎯 Decision Matrix:**
_Score each direction (1-5) on these criteria:_

| Criteria                       | Academic Print | Tech Conference | High Contrast | Course Branded |
| ------------------------------ | -------------- | --------------- | ------------- | -------------- |
| **Venue Fit**                  | [Score]        | [Score]         | [Score]       | [Score]        |
| **Accessibility Margin**       | [Score]        | [Score]         | [Score]       | [Score]        |
| **Series Distinctness**        | [Score]        | [Score]         | [Score]       | [Score]        |
| **Dual-Background Robustness** | [Score]        | [Score]         | [Score]       | [Score]        |
| **Identity & Memorability**    | [Score]        | [Score]         | [Score]       | [Score]        |
| **TOTAL**                      | [Sum]/25       | [Sum]/25        | [Sum]/25      | [Sum]/25       |

**Final Recommendation:** [Highest scoring direction with specific reasoning, including the CVD simulation evidence]

**🎨 Visual Decision Point:**
_"Open `analysis/theme_preview_print.png` and `analysis/theme_preview_dark.png` to see all four directions on real benchmark chart shapes. Based on the analysis, [Recommended Direction] scored highest, but the visual preview will help you confirm it feels right for your deliverables."_

## 🎨 **Your Turn: Choose Your Palette**

**👤 Open both preview images** to see all four directions in action on the grouped-bar, speedup-line, phase-breakdown, and log-log sweep-with-crossovers charts.

**Simply tell me:**

- Which direction you prefer
- Any adjustments you'd like (warmer, darker, different emphasis color, swap a series hue)
- When you're ready to move forward with your chosen palette

_I'll wait for your selection before generating the final style file and theme document._

---

## 🔄 **User Feedback & Iteration Process**

**If user requests palette changes:**

1. **Update `analysis/theme_preview.py`** with their requested modifications
2. **Re-render both preview images** and provide the new hex values that match their feedback
3. **Re-verify accessibility** (CVD simulation + grayscale) for any changed role
4. **Wait for confirmation** before proceeding

**Common feedback patterns:**

- "Make the GPU Parallel color pop more" → Increase saturation or shift lightness away from its neighbors; re-check contrast
- "The two transfer segments look the same" → Push `h2d`/`d2h` further apart in hue AND lightness
- "The dark background feels too blue" → Reduce the background tint saturation or shift its hue
- "Can the speedup line be a color instead of black?" → Assign a reserved accent; verify it pops against all three series colors
- "Use our course colors" → Regenerate the Course Branded direction with the verified hexes and REDO the simulation check

**Only proceed to Phase 5 when user gives clear selection:**

- "I choose the Academic Print direction"
- "Let's go with High Contrast"
- "The Tech Conference palette looks perfect"
- "Course Branded, with the teal emphasis"
- Or similar clear preference statements

---

# **PHASE 5: Implementation & Style File Generation**

_(Only execute this phase AFTER user has made clear palette selection from Phase 4)_

**Purpose:** Generate the production matplotlib style file and the complete theme document, so every future plot inherits the identity automatically.

## 🎨 **Selected Theme: [Chosen Direction]**

### 🎯 Implementation Process

1. **✅ User Selection Confirmed:** [User chose this direction from the visual preview]
2. **🎨 Final Palette Values:** Based on user feedback and selection
3. **💾 Style Applied:** Write `analysis/benchmark.mplstyle` with the chosen print-variant palette (creating `analysis/` if missing)
4. **📄 Analysis Saved:** Write the full theme document to `ai_docs/prep/visualization_theme.md`

### Automatic Style Implementation

The assistant will directly write `analysis/benchmark.mplstyle` (run `mkdir -p analysis` first if needed) with the complete style for your selected palette, including:

**Series Colors (via prop_cycle):**

- The three series colors FIRST and IN CANONICAL ORDER (CPU Serial, GPU Serial, GPU Parallel), so plotting in canonical order gets correct colors even without explicit `color=` arguments
- Segment and emphasis colors appended after the series trio for convenient cycling in phase charts

**Figure & Typography Settings:**

- Figure size and DPI tuned for a full-text-width report figure
- Complete font-size system from the Phase 1 typography table
- Grid, spine, and tick styling in the chosen neutral colors

**⚠️ mplstyle Syntax Gotcha (CRITICAL):** In `.mplstyle` files the `#` character starts a comment, so hex colors are written WITHOUT the leading `#` (e.g., `grid.color: d9d9d9`, and `cycler('color', ['0072B2', ...])`). Writing `#0072B2` in the style file silently truncates the line.

**`analysis/benchmark.mplstyle` template (fill with the CHOSEN print-variant hexes):**

```
# benchmark.mplstyle — visual identity for the CUDA vector similarity benchmark
# Direction: [Chosen Direction]  |  Source of truth: ai_docs/prep/visualization_theme.md
# Usage: plt.style.use("analysis/benchmark.mplstyle")
# NOTE: hex values have NO leading '#' in this file ('#' starts a comment).
# prop_cycle order: cpu_serial, gpu_serial, gpu_parallel, h2d, kernel, d2h, emphasis

figure.figsize: 7.0, 4.2
figure.dpi: 110
figure.facecolor: white
savefig.dpi: 300
savefig.bbox: tight
savefig.facecolor: white

font.family: sans-serif
font.sans-serif: DejaVu Sans, Helvetica, Arial
font.size: 11
axes.titlesize: 13
axes.titleweight: bold
axes.titlelocation: left
axes.labelsize: 11

axes.edgecolor: 404040
axes.labelcolor: 262626
axes.linewidth: 1.0
axes.spines.top: False
axes.spines.right: False
axes.grid: True
axes.grid.axis: y
axes.axisbelow: True
grid.color: d9d9d9
grid.linewidth: 0.6
grid.linestyle: -

xtick.labelsize: 10
ytick.labelsize: 10
xtick.color: 404040
ytick.color: 404040
xtick.direction: out
ytick.direction: out

legend.fontsize: 10
legend.frameon: False
legend.handlelength: 1.4

lines.linewidth: 2.0
lines.markersize: 6
errorbar.capsize: 3
hatch.linewidth: 0.8

axes.prop_cycle: cycler('color', ['0072B2', 'D55E00', '009E73', '56B4E9', '006B52', 'CC79A7', '1A1A1A'])
```

**Dark-Slide Variant:** The style file carries the print variant (the report is the default consumer). The dark-variant hexes are documented in `ai_docs/prep/visualization_theme.md` as an rcParams override block that slide-export scripts apply on top of the base style - one identity, two renderings.

**🔍 CRITICAL: Implementation Review Required**
After writing the chosen theme, the assistant MUST:

1. **Read the written `analysis/benchmark.mplstyle` file** to verify all settings were applied correctly
2. **Validate that the style file parses:** run `uv run --with matplotlib python -c "import matplotlib.pyplot as plt; plt.style.use('analysis/benchmark.mplstyle'); print('style OK:', plt.rcParams['axes.prop_cycle'])"` from the repo root
3. **Check that ALL roles were implemented**, not just the series trio:
   - Series colors in canonical order at the head of `axes.prop_cycle`
   - Segment colors (`h2d`, `kernel`, `d2h`) present in the cycle and documented
   - Grid/annotation neutrals applied to `grid.color`, `axes.edgecolor`, tick colors
   - Typography sizes for titles, labels, ticks, legend
   - No stray `#` prefixes inside the style file's color values
4. **Read the written `ai_docs/prep/visualization_theme.md`** to verify the dark-variant table and usage rules are complete
5. **Fix any missing or incomplete entries** in either file by making additional edits
6. **Confirm the complete theme system is implemented** in BOTH files before proceeding

**No manual copying required** - but the verification step is mandatory to ensure completeness.

### 🚀 **Immediate Next Steps**

1. **Visual Selection Process:**
   - Open `analysis/theme_preview_print.png` and `analysis/theme_preview_dark.png`
   - Compare all four directions side-by-side on real chart shapes
   - Check both background variants
   - Note which direction feels most aligned with your deliverables

2. **Validate Your Choice:**
   - Did it pass the deuteranopia/protanopia simulation cleanly?
   - Does it survive grayscale conversion?
   - Does it feel right for the grading context?
   - Can you see these colors on the report cover, every figure, and every slide?

3. **Automatic Implementation:**
   - Assistant writes `analysis/benchmark.mplstyle` with your chosen palette
   - Every future plotting script starts with `plt.style.use("analysis/benchmark.mplstyle")`
   - Move to hero-visual generation with your selected palette
   - Theme analysis saved to `ai_docs/prep/visualization_theme.md` for reference

## 📄 **REQUIRED: Save Complete Theme Analysis**

**📅 Get Current Date First:** Use the web search tool to get today's date, then use it in the document generation.

**Immediately save the COMPLETE theme analysis to `ai_docs/prep/visualization_theme.md`:**

````markdown
# Visualization Theme Analysis Report

_Generated: [Current Date] | Project: [Project Name from context]_

## 📋 Project Context Summary

**Benchmark Story:** [CPU Serial vs GPU Serial vs GPU Parallel; hypothesis from the charter]
**Deliverables:** [Report / slides / both, from project_charter.md]
**Audience:** [Instructor, classmates, venue characteristics]
**Figure Inventory:** [Flagship log-log time-vs-N sweep with two crossover markers (spec §15), grouped bars at the N=100 baseline, stacked H2D/kernel/D2H, speedup-vs-N lines, correctness tables]
**Identity Context:** [Project name and any verified institutional colors]

## 🎨 Four Strategic Palette Directions

### 1. Academic Print Direction • Score: [X/25]

- **Series Trio:** [Named colors] (Print: [hexes], Dark: [hexes])
- **Rationale:** [Detailed reasoning for journal-grade positioning]
- **Lineage:** [Okabe-Ito or equivalent published palette]
- **Best For:** [Specific deliverable and audience types]
- **Accessibility:** [CVD simulation result, grayscale result, contrast notes]
- **Pros:** [Specific advantages for this project]
- **Cons:** [Potential limitations or risks]

### 2. Tech Conference Direction • Score: [X/25]

- **Series Trio:** [Named colors] (Print: [hexes], Dark: [hexes])
- **Rationale:** [Detailed reasoning for dark-first energy positioning]
- **Lineage:** [IBM colorblind-safe or equivalent]
- **Best For:** [Specific deliverable and audience types]
- **Accessibility:** [CVD simulation result, grayscale result, print-variant caveats]
- **Pros:** [Specific advantages for this project]
- **Cons:** [Potential limitations or risks]

### 3. High Contrast Accessible Direction • Score: [X/25]

- **Series Trio:** [Named colors] (Print: [hexes], Dark: [hexes])
- **Rationale:** [Detailed reasoning for universal-design positioning]
- **Lineage:** [Okabe-Ito strict + lightness ladder + hatching]
- **Best For:** [Specific deliverable and audience types]
- **Accessibility:** [Simulation evidence; redundant-encoding notes]
- **Pros:** [Specific advantages for this project]
- **Cons:** [Potential limitations or risks]

### 4. Course Branded Direction • Score: [X/25]

- **Series Trio:** [Named colors] (Print: [hexes], Dark: [hexes])
- **Rationale:** [Contextual reasoning from Phase 1.5]
- **Lineage:** [Verified institutional source + accessible companions]
- **Best For:** [Specific deliverable and audience types]
- **Accessibility:** [MANDATORY simulation result; fallback plan if branded hues failed]
- **Pros:** [Specific advantages for this project]
- **Cons:** [Potential limitations or risks]

## 🏆 **SELECTED:** [Chosen Direction]

_Selected based on: [Specific reasoning from the decision matrix + user confirmation]_

### Complete Palette Specification

| Role           | Meaning                                | Print (white bg) | Dark (slides) |
| -------------- | -------------------------------------- | ---------------- | ------------- |
| `cpu_serial`   | CPU Serial series (baseline)           | [hex]            | [hex]         |
| `gpu_serial`   | GPU Serial series (cautionary)         | [hex]            | [hex]         |
| `gpu_parallel` | GPU Parallel series (payoff)           | [hex]            | [hex]         |
| `h2d`          | Host-to-device copy segment            | [hex]            | [hex]         |
| `kernel`       | Kernel 1 + kernel 2 segment            | [hex]            | [hex]         |
| `d2h`          | Device-to-host copy segment            | [hex]            | [hex]         |
| `emphasis`     | Speedup line / crossover markers / key callout | [hex]     | [hex]         |
| `grid`         | Gridlines                              | [hex]            | [hex]         |
| `annotation`   | Axis text, tick labels, annotations    | [hex]            | [hex]         |
| `background`   | Figure background                      | [hex]            | [hex]         |

### Usage Rules (Non-Negotiable)

1. **One implementation, one color, everywhere.** CPU Serial is ALWAYS [color]; GPU Serial is ALWAYS [color]; GPU Parallel is ALWAYS [color] - in every figure, table accent, and slide.
2. **Comparison figures encode implementation; phase figures encode phase.** Never both in one axes.
3. **The emphasis color is reserved for emphasis marks only:** the speedup line, the two crossover markers on the sweep figure (dotted line + open marker = kernel-only; dashed line + filled marker = end-to-end, per spec §15.2), or one key callout - never more than one emphasis story per figure.
4. **Red-family colors are reserved for validation FAILURES only** [adjust if a series legitimately uses vermillion - then reserve a distinct alarm treatment].
5. **All plots load the style first:** `plt.style.use("analysis/benchmark.mplstyle")`.
6. **Dark-slide exports apply the override block below** on top of the base style.

### Dark-Slide Override Block

```python
DARK_OVERRIDES = {
    "figure.facecolor": "[dark bg hex]",
    "savefig.facecolor": "[dark bg hex]",
    "axes.facecolor": "[dark bg hex]",
    "axes.edgecolor": "[dark annotation hex]",
    "axes.labelcolor": "[dark annotation hex]",
    "xtick.color": "[dark annotation hex]",
    "ytick.color": "[dark annotation hex]",
    "grid.color": "[dark grid hex]",
    "text.color": "[dark annotation hex]",
}
DARK_SERIES = {"cpu_serial": "[hex]", "gpu_serial": "[hex]", "gpu_parallel": "[hex]",
               "h2d": "[hex]", "kernel": "[hex]", "d2h": "[hex]", "emphasis": "[hex]"}
```

### Typography Specification

**Font family:** [DejaVu Sans + fallbacks]
**Sizes:** Title [pt]/bold, axis labels [pt], ticks [pt], legend [pt], annotations [pt]
**Slide scaling:** [Rule chosen: larger pt sizes or higher-resolution export]
**Number formatting:** [ms with 2-3 significant figures; speedups as N.N×; separators for comparisons/sec]

### Design Psychology

**Perceptual Impact:** [How these colors guide the reader through the hypothesis]
**Narrative Messaging:** [What the warm/cool/confident assignments communicate about each implementation]
**Credibility Advantage:** [How the published-palette lineage signals careful work]

### Implementation Validation

- [ ] **Accessibility:** Deuteranopia AND protanopia simulations passed on both preview images
- [ ] **Grayscale:** Series separate by lightness alone
- [ ] **Contrast:** Marks ≥3:1 and text ≥4.5:1 on both backgrounds
- [ ] **Consistency:** Series colors nearly identical across print/dark variants
- [ ] **Scalability:** Palette leaves room for optimization-experiment variants (e.g., pre-normalized vectors from spec §19 as a lighter shade of `gpu_parallel`)

### Background System

**Print Background:**

- **Value:** [hex] (report figures, PDF export)
- **Usage:** All report figures; `savefig.facecolor` in the base style

**Dark Background:**

- **Value:** [hex] ([tint description])
- **Usage:** Slide exports via the override block; title and divider slides

**Design Strategy:** One identity rendered on two surfaces - the print style file is canonical, the dark overrides are a projection of it, so figures in the report and on slides are recognizably the same system.

### Next Steps

1. **Style Applied:** `analysis/benchmark.mplstyle` is written and validated
2. **Ready for Plotting:** Future analysis scripts inherit the identity automatically
3. **Iterate if Needed:** User can request adjustments and the assistant will update both files
4. **Proceed to Hero Visuals:** Run `04_generate_presentation_visuals.md` - it reads this document to keep cover/slide imagery on-palette

### Palette Reference (Quick Copy)

**Series:** cpu_serial [hex] / gpu_serial [hex] / gpu_parallel [hex]
**Segments:** h2d [hex] / kernel [hex] / d2h [hex]
**Emphasis:** [hex] | **Grid:** [hex] | **Annotation:** [hex] | **Backgrounds:** [print hex] / [dark hex]
````

---

## 🔧 **Implementation Workflow**

### Direct Style Implementation

_The assistant will automatically write `analysis/benchmark.mplstyle` with the complete style for your selected palette and save the full analysis to `ai_docs/prep/visualization_theme.md`._

**🔍 MANDATORY POST-IMPLEMENTATION REVIEW:**
After writing both `analysis/benchmark.mplstyle` and `ai_docs/prep/visualization_theme.md`, the assistant MUST:

1. **Read the entire `analysis/benchmark.mplstyle` file** to verify all style settings
2. **Run the style-load validation** (`plt.style.use(...)` one-liner) and confirm the prop_cycle prints the expected hexes
3. **Confirm ALL roles were implemented** including:
   - Series trio in canonical order at the head of the cycle
   - Segment colors and the emphasis color
   - Grid/annotation neutrals and typography sizes
   - No `#` prefixes inside style-file color values
4. **Read the entire `ai_docs/prep/visualization_theme.md`** and confirm the palette table covers all ten roles in BOTH variants, plus the dark override block and usage rules
5. **Fix any missing entries** in either file with additional edits
6. **Only proceed once complete implementation is verified** in BOTH files

### Visual Selection & Preview Testing

**Step 1: Visual Palette Selection**
_Use the rendered previews for initial selection:_

- **Direction comparisons** (all four palettes side-by-side on the same charts)
- **Realistic chart shapes** (grouped bars, log axes, stacked phases, speedup lines)
- **Print/dark toggle** (both variants rendered as separate images)
- **Accessibility evidence** (CVD simulations and grayscale conversion of the previews)

**Step 2: Direct Implementation**
_After selection, the assistant will directly implement the chosen theme:_

- **Automatic Style Writing** (write `analysis/benchmark.mplstyle`, creating `analysis/` if missing)
- **Complete Role System** (series, segments, emphasis, neutrals, typography)
- **Dark-Slide Overrides** (documented in the theme file for slide-export scripts)
- **Production Ready** (every plotting script starts with one `plt.style.use` line)

### Hero Visual Integration Preparation

_Your selected palette will automatically inform the presentation-visual generation in the next step (`04_generate_presentation_visuals.md`), ensuring the report cover and title slides share the figures' identity._

---

## 🎯 **Success Metrics**

- ✅ Four distinct palette directions generated with clear differentiation:
  - Academic Print Direction (journal-grade rigor)
  - Tech Conference Direction (dark-first energy)
  - High Contrast Accessible Direction (universal design)
  - Course Branded Direction (custom identity fit)
- ✅ Contextual analysis performed to tailor the 4th direction
- ✅ Project context analyzed and incorporated into palette choices
- ✅ Deuteranopia/protanopia simulation and grayscale check performed on the actual previews
- ✅ `analysis/benchmark.mplstyle` written, style-load validated, series trio first in the prop_cycle
- ✅ **Dark-slide override block documented** so one identity serves both media
- ✅ Complete theme documentation saved to `ai_docs/prep/visualization_theme.md`
- ✅ **Usage rules documented** including the two-encodings rule and the fixed series mapping
- ✅ **Crossover marker convention defined** - emphasis color with dotted+open (kernel-only) vs dashed+filled (end-to-end) marks for the flagship sweep figure, and the preview renders it
- ✅ Theme immediately ready for `analysis/` plotting scripts
- ✅ Palette selection prepared for the hero-visual workflow

**Remember:** Great figure themes create instant comprehension while maintaining rigor. Your selected colors should make the reader feel both hypotheses - the baseline steady, the naive port cautionary, the parallel decomposition triumphant only past the crossover - before they read a single number. The Course Branded direction should feel uniquely suited to your course context without ever sacrificing legibility.

---

## 🛠️ **Template Usage Instructions**

### For AI Assistants Using This Template:

1. **Read project context** from `project_charter.md`, `project_name.md`, and the benchmark spec
2. **Perform contextual analysis** (Phase 1.5) - identify deliverable mix, audience, project identity
3. **Generate four palette directions** using the strategic framework (Phase 2):
   - Academic Print Direction (always included)
   - Tech Conference Direction (always included)
   - High Contrast Accessible Direction (always included)
   - Course Branded Direction (dynamically generated from context; institutional hexes verified, never guessed)
4. **Write `analysis/theme_preview.py`** (creating `analysis/` if needed) with all palettes filled, and render both preview images (Phase 3)
5. **Run the accessibility verification** (CVD simulation + grayscale) and record results per direction
6. **Present analysis through Phase 4** - stop and wait for user interaction
7. **🛑 MANDATORY PAUSE** - Do not auto-proceed to Phase 5
8. **Handle user feedback** - update palettes in `analysis/theme_preview.py`, re-render, iterate until satisfied
9. **Only proceed to Phase 5** after clear user selection
10. **Directly implement the chosen theme** by writing `analysis/benchmark.mplstyle` (print variant, series trio first in the prop_cycle) AND saving `ai_docs/prep/visualization_theme.md`
11. **🔍 MANDATORY: Review implementation in BOTH files** - Read `analysis/benchmark.mplstyle` AND `ai_docs/prep/visualization_theme.md` to verify ALL roles were written:
    - Check segments, emphasis, neutrals, typography - not just the series trio
    - Run the style-load validation one-liner and confirm the prop_cycle
    - Confirm the theme document contains both variants for every role plus the dark override block
    - Fix any missing entries in either file with additional edits
12. **Save final analysis** to `ai_docs/prep/visualization_theme.md` with the user's chosen direction and scores
13. **🎯 MANDATORY: Include the Background System and Usage Rules** - Every analysis must document:
    - Print background and dark background values with usage guidance
    - The fixed series mapping (one implementation, one color, everywhere)
    - The two-encodings rule (comparison vs phase figures)
    - The crossover marker convention for the flagship sweep figure (spec §15.2)

### Critical Instructions:

- **Never auto-select** a palette direction for the user
- **Always wait** for the user to specify which direction they want
- **🎯 SERIES COLOR CONSISTENCY:** Print and dark variants of each series color MUST look nearly identical (same hue, max 5% saturation difference, small lightness lift only)
- **Update `analysis/theme_preview.py` and re-render** if the user requests palette modifications
- **Confirm selection** before generating the final style file and theme document

### Success Criteria:

- ✅ User can SEE palettes on real benchmark chart shapes, not just read hex codes
- ✅ Four distinct directions with clear strategic reasoning:
  - 3 universal directions (Academic Print, Tech Conference, High Contrast Accessible)
  - 1 contextual direction tailored to the course/project identity
- ✅ Accessibility verified with actual simulations, not assumed
- ✅ Preview images render both print and dark variants
- ✅ Clear recommendation based on the /25 scoring framework
- ✅ **User palette selection** - AI waits for the user decision
- ✅ User-selected direction directly implemented in `analysis/benchmark.mplstyle` AND `ai_docs/prep/visualization_theme.md` (not AI auto-selected)
- ✅ **Background System and Usage Rules documented** - fixed series mapping with guidance
- ✅ Complete theme system automatically applied and ready for the analysis toolchain

---

*Template Version: 2.0 | Last Updated: 2026-09-15*

*Adapted for the CUDA Vector Similarity Benchmark from ShipKit templates (Brandon Hancock)*
