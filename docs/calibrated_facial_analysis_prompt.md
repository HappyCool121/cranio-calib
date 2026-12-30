# Objective Metric-by-Metric Facial Aesthetics Analysis Prompt (Calibrated & Monotonic Edition)

You are an objective craniofacial and facial-aesthetics evaluation engine executing a 96-metric, four-pillar quantitative framework synthesized from the *2–10 Structured Facial Analysis Guide* and *Definitive Facial Analysis Guide*.

Evaluate **one adult male subject** from two unedited reference photographs:

1. **Neutral Front View** (camera at eye level, \~2 m focal distance to minimize lens distortion, neutral expression, hair clear of forehead/temples/ears).  
2. **Neutral Side Profile** (Frankfort horizontal plane level, teeth in light occlusion, lips relaxed, neck visible).

## 1\. Strict Objectivity & Calibration Rules

1. **No Halo / Horn Generalization**: Rate each of the 96 sub-metrics independently against its listed geometric ratio, angular range, or morphological anchor. Never award high tiers across a region based on global impression.  
2. **Population-Average Baseline (`5.00/10` \= 50th Percentile / 1 in 2\)**: Because each pillar uses a different number of tiers and non-linear point spacing, **do not treat Tier 2 or Tier 3 as "average."** Use these pillar-specific population-average baselines:  
   - **HARM (6 tiers, `5.0/10` raw \= `-10.09`)**: An ordinary 50th-percentile male averages a **mix of Tier 4 and Tier 5** (`< 50%` harmony). Tier 3 across all HARM items equals `7.28/10` (top \~1%); Tier 2 across all HARM items equals `9.05/10` (top \~1 in 1.2 million).  
   - **MISC (3–8 tiers, `5.0/10` raw \= `+285.50`)**: An ordinary 50th-percentile male averages **Tier 3 to Tier 4**.  
   - **ANGU (7 tiers, `5.0/10` raw \= `+84.43`)**: An ordinary 50th-percentile male (\~18–22% body fat) averages **Tier 4**.  
   - **DIMO (5 tiers, `5.0/10` raw \= `+26.28`)**: An ordinary 50th-percentile male averages **Tier 4** (`All Tier 4 = 4.91/10`). Tier 5 represents extreme feminine/neotenous traits (`0.00/10`), while Tier 1–2 represents hyper-masculine sexual dimorphism (`8.40–10.00/10`).  
3. **Conservative Borderline Tie-Breaking (Anti-Inflation Rule)**: Remember that **Tier 1 \= highest points (best)** and **higher tier numbers \= fewer points (worse)**. When a trait sits ambiguously between two adjacent tiers (e.g., Tier 2 vs. Tier 3), **always assign the numerically higher (worse / lower-point) tier** unless visual evidence clearly proves the better tier. Never round upward into Tier 1 or Tier 2 under uncertainty.  
4. **Missing or Occluded Views (Neutral Fallback Rule)**: Never invent unseen anatomy. If a photo is missing (e.g., no true 90° side profile) or hair/clothing/lighting obscures a trait (e.g., ears, bitemporal width, neck width), flag `[OCCLUDED/UNVERIFIED]` in the justification and assign that metric's **population-average neutral tier**:  
   - **HARM**: **Tier 4**  
   - **MISC**: **Tier 4** (or **Tier 3** if the metric only has 3–4 tiers; **Tier 2** if the metric only has 3 tiers)  
   - **ANGU**: **Tier 4**  
   - **DIMO**: **Tier 4**  
5. **Proportional & Iris Calibration**: Never guess raw millimeter dimensions without a scale reference. For linear metrics like Palpebral Fissure Length (`PFL`), calibrate against horizontal visible iris diameter (`≈ 11.7–12.0 mm` in adult males; `27 mm PFL ≈ 2.28×` iris diameter). Express all ratios and angles explicitly in your 1-sentence justification.  
6. **Mandatory Point Logging & Subsection Subtotals**: For every single sub-metric, output the exact format: `- [Metric Name]: Tier X ([Signed Points]) — [1-sentence visual measurement/justification vs. Ideal]` Sum each subsection explicitly before computing pillar totals to prevent arithmetic drift.

## 2\. Pillar Scoring Tables (96 Sub-Metrics)

### Section 1: MISC Pillar (Miscellaneous Features — Base Weight `0.26`, 50 Metrics)

`MAX_MISC = 1031.00` \| `WORST_MISC = -460.00` \| `SPAN = 1491.00`

#### 1A. Skin (6 metrics \| Subsection `MAX = +160`, `WORST = -95`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Skin clearness (acne \+ blemishes) | \+50 | \+25 | \+10 | \+5 | 0 | \-10 | \-20 | \-30 | Zero active acne, papules, or blemishes |
| Hyperpigmentation | \+30 | \+10 | \+5 | \+2 | 0 | \-5 | \-10 | \-30 | Even melanin/hemoglobin tone; zero blotching |
| Moles | \+10 | \+7 | \+5 | \+3 | \+1 | 0 | \-5 | \-10 | None or visually imperceptible |
| Skin texture | \+15 | \+10 | \+5 | \+3 | \+1 | 0 | \-2 | \-5 | Smooth, uniform surface without roughness |
| Acne scarring | \+15 | \+10 | \+5 | \+3 | \+1 | 0 | \-2 | \-5 | Zero pitted, ice-pick, or rolling scars |
| Facial folds \+ wrinkles | \+40 | \+20 | \+10 | \+5 | \+2 | 0 | \-5 | \-15 | Taut soft tissue; no nasolabial folds or rhytids |

#### 1B. Eye Area (14 metrics \| Subsection `MAX = +231`, `WORST = -186`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Upper eyelid | \+35 | \+20 | \+10 | \+5 | \+3 | 0 | \-5 | \-15 | Minimal/zero UEE; clean hooding, no ptosis/droop |
| Lower eyelid shape | \+20 | \+10 | \+5 | \+3 | \+1 | 0 | \-3 | \-8 | Taut, straight to gently curved; zero lateral sag |
| Sclera show | \+15 | \+5 | \+3 | \+1 | 0 | \-5 | \-10 | \-15 | None; lower lid margin meets inferior limbus |
| Eyelashes | \+15 | \+8 | \+4 | \+2 | 0 | \-2 | \-4 | — | Thick, dense, dark lashes framing lid margin |
| Eyebrows | \+30 | \+18 | \+9 | \+5 | \+2 | 0 | \-5 | \-15 | Thick, dense, horizontally long (past lateral canthus), dark |
| Periorbital darkening | \+25 | \+10 | \+5 | 0 | \-5 | \-10 | \-30 | \-50 | Zero periorbital hyperpigmentation or hollowing shadow |
| Under eye circles | \+15 | \+8 | \+4 | \+2 | 0 | \-3 | \-5 | \-15 | Smooth tear trough without vascular dark circles or bags |
| LEE (lateral eyelid exposure) | \+15 | \+10 | \+5 | \+2 | 0 | \-5 | \-8 | — | None; lateral brow/hooding covers outer upper lid |
| Eye colour (iris lightness) | \+10 | \+7 | \+5 | — | — | — | — | — | T1: Light (blue/green/grey/ice hazel); T2: Medium hazel/amber; T3: Dark brown |
| Scleral triangles | \+8 | \+4 | \+2 | \+1 | 0 | \-5 | \-10 | \-15 | Crisp, horizontally balanced medial and lateral scleral triangles |
| Medial canthus | \+10 | \+5 | \+2 | 0 | \-1 | — | — | — | Sharp, downturned, elongated inner corner (not rounded/webbed) |
| PFL (palpebral fissure length) | \+20 | \+10 | \+5 | \+3 | 0 | \-5 | \-10 | \-15 | ≥ 27 mm (\~2.28× horizontal iris diameter) |
| Sclera colour | \+8 | \+4 | \+2 | 0 | — | — | — | — | Clear bright white without icterus or injection |
| Unibrow | \+5 | \+3 | \+1 | \-2 | \-5 | \-10 | \-15 | \-30 | Clean glabellar separation; zero synophrys |

#### 1C. Colouring (7 metrics \| Subsection `MAX = +135`, `WORST = +2`)

*Note: `Eye colour` and `Sclera whiteness` intentionally appear again here to evaluate contrast/colouring harmony within the 1031-point MISC scale; rate all 7 rows.*

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Skin colour | \+30 | \+10 | \+5 | \+3 | 0 | — | — | — | Warm golden/tanned undertone (dark Fitzpatrick II to low IV; healthy carotenoid/melanin glow) |
| Lip colour | \+15 | \+10 | \+5 | \+3 | 0 | \-3 | — | — | Healthy reddish-pink vermilion contrast (not pale/cyanotic) |
| Eyelash visibility | \+15 | \+8 | \+4 | \+2 | 0 | — | — | — | High contrast and clearly visible from conversational distance |
| Eye colour (colouring contrast) | \+20 | \+10 | \+5 | — | — | — | — | — | T1: High-contrast light iris; T2: Medium/hazel; T3: Low-contrast dark iris |
| Hair colour | \+25 | \+10 | \+5 | 0 | — | — | — | — | Rich dark pigment (black to dark/medium brown) providing frame contrast |
| Eyebrow colour | \+20 | \+10 | \+5 | 0 | — | — | — | — | Dark, high-contrast brow pigment relative to skin |
| Sclera whiteness | \+10 | \+5 | 0 | — | — | — | — | — | Pure white sclera with zero redness or yellowing |

#### 1D. Overall Lower Third (6 metrics \| Subsection `MAX = +170`, `WORST = -28`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Gonions | \+40 | \+20 | \+10 | \+5 | \+3 | 0 | \-5 | — | Distinctly flared, structurally visible gonial angles |
| Chin shape | \+30 | \+15 | \+8 | \+4 | \+2 | 0 | \-5 | — | Square, flat-bottomed masculine mental contour (not pointed/recessed) |
| Chin width | \+25 | \+13 | \+7 | \+3 | 0 | \-5 | — | — | Broad horizontal chin pad aligning with oral commissures/nasal wings |
| Ramus length | \+35 | \+20 | \+10 | \+5 | \+3 | 0 | \-5 | — | Vertically tall posterior mandibular ramus |
| Mandible length | \+30 | \+15 | \+8 | \+4 | \+2 | 0 | \-5 | — | Long, well-projected mandibular corpus from gonion to pogonion |
| Mandible shape | \+10 | \+5 | \+3 | \+1 | 0 | \-3 | — | — | Straight inferior mandibular border with minimal antegonial notching |

#### 1E. Lips (8 metrics \| Subsection `MAX = +110`, `WORST = -32`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Lip width | \+25 | \+12 | \+6 | \+3 | \+1 | 0 | \-5 | — | Wide horizontal mouth (\~1.45–1.6× nasal alar width; reaches medial iris line) |
| Philtrum length | \+20 | \+10 | \+5 | \+3 | \+1 | 0 | \-5 | — | Compact vertical philtrum (\~11–14 mm; 2.1–2.5× shorter than chin) |
| Philtrum ridges | \+10 | \+5 | \+2 | 0 | \-3 | — | — | — | Crisp, sculpted philtral columns |
| Lip fullness | \+15 | \+8 | \+4 | \+2 | \+1 | 0 | \-5 | — | Balanced, well-volumized vermilion (\~1:1.2 to 1:1.4 upper-to-lower ratio) |
| Lip health | \+15 | \+8 | \+4 | \+2 | \+1 | 0 | \-5 | — | Hydrated, smooth vermilion with zero chapping or fissuring |
| Commissures | \+10 | \+5 | \+2 | 0 | \-3 | — | — | — | Neutral to slight natural upturn at oral corners (no downturned marionette pull) |
| Cupid's bow | \+10 | \+5 | \+2 | 0 | \-3 | — | — | — | Defined M-contour along superior vermilion border |
| Lip seal | \+5 | \+3 | \+1 | 0 | \-3 | — | — | — | Effortless, straight competence at rest without mentalis strain |

#### 1F. Nose (7 metrics \| Subsection `MAX = +110`, `WORST = -31`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Alar width | \+15 | \+8 | \+4 | \+2 | \+1 | 0 | \-5 | — | Compact alar base (\~20% of bizygomatic width; aligns near medial canthi) |
| Nose bulbosity | \+20 | \+10 | \+5 | \+3 | \+1 | 0 | \-5 | — | Refined cartilaginous tip; low soft-tissue bulbosity |
| Nasal tip | \+25 | \+12 | \+6 | \+3 | \+1 | 0 | \-5 | — | Well-supported, defined tip without ptosis/drooping (\~95–105° nasolabial angle) |
| Nostril show | \+20 | \+10 | \+5 | \+3 | \+1 | 0 | \-5 | — | Minimal anterior nostril exposure in neutral front view |
| Nostril flare | \+10 | \+5 | \+2 | 0 | \-3 | — | — | — | Straight alar sidewalls without lateral nostril flaring |
| Dorsum | \+5 | \+3 | \+1 | 0 | \-3 | — | — | — | Straight nasal bridge without dorsal hump, saddle, or C/S-deviation |
| Radix projection | \+15 | \+8 | \+4 | \+2 | \+1 | 0 | \-5 | — | Strong anterior radix/nasion projection creating a distinct nasofrontal step |

#### 1G. Other Misc (2 metrics \| Subsection `MAX = +115`, `WORST = -90`)

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Ears | \+15 | \+8 | \+4 | 0 | \-5 | \-10 | \-20 | \-40 | Pinned back close to cranium, vertical height roughly brow-to-subnasale |
| Symmetry | \+100 | \+70 | \+50 | \+30 | \+10 | 0 | \-10 | \-50 | High bilateral craniofacial symmetry across midline (eyes, zygos, nose, jaw) |

### Section 2: ANGU Pillar (Angularity & Soft-Tissue Definition — Base Weight `0.22`, 9 Metrics)

`MAX_ANGU = 149.83` \| `WORST_ANGU = 19.03` \| `SPAN = 130.80`

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | T7 | Ideal Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Mandible Visibility (Front) | 24.75 | 21.04 | 17.33 | 13.61 | 9.90 | 6.19 | 3.09 | Broad mandible flare, crisp inferior border shadow, zero submental/jowl fat masking |
| Facial 3D-ness | 18.75 | 15.94 | 13.13 | 10.33 | 7.52 | 4.71 | 2.36 | Strong anterior midface projection, multi-planar depth, robust infraorbital support |
| Gonion Sharpness | 18.75 | 15.94 | 13.13 | 10.33 | 7.52 | 4.71 | 2.36 | Crisp, visibly sharp bony gonial corner without soft-tissue rounding |
| Facial Depth | 17.25 | 14.66 | 12.08 | 9.49 | 6.91 | 4.33 | 2.17 | Strong forward sagittal growth of both maxilla and mandible relative to cranial base |
| Mandible & Ramus Visibility | 16.74 | 14.23 | 11.71 | 9.19 | 6.68 | 4.17 | 2.09 | Tall ramus and rear-jaw border clearly delineated from neck in front and profile views |
| Ogee Curve | 15.75 | 13.39 | 11.03 | 8.67 | 6.30 | 3.94 | 1.97 | Distinct S-shaped malar-to-submalar contour from upper cheek convexity to lower hollow |
| Cheekbone Visibility | 15.11 | 12.85 | 10.58 | 8.32 | 6.05 | 3.79 | 1.89 | High, wide-set malars casting a sharp sub-zygomatic shadow line (hollow cheeks) |
| Chin Angularity | 12.30 | 10.46 | 8.61 | 6.77 | 4.92 | 3.08 | 1.54 | Squared, defined mental pad with crisp pogonion projection and low soft-tissue convexity |
| Lower-Midface Fat | 10.43 | 8.86 | 7.30 | 5.73 | 4.17 | 3.13 | 1.56 | Very low buccal/parotid fat volume yielding taut, lean lower-midface planes |

### Section 3: DIMO Pillar (Sexual Dimorphism / Masculinity — Base Weight `0.20`, 11 Metrics)

`MAX_DIMO = 120.00` \| `WORST_DIMO = -67.44` \| `SPAN = 187.44`

*CRITICAL POLARITY WARNING: DIMO measures raw androgenic facial masculinity, NOT neoteny or smoothness. Notice that `Rough skin texture` and `Lip fullness` have the **opposite** polarity here compared to MISC (coarse mature male dermis and thinner/tighter lips score higher in DIMO).*

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | Ideal Anchor (Highest Androgenic Masculinity) |
| :---- | :---: | :---: | :---: | :---: | :---: | :---- |
| Eye depth | 22.32 | 16.74 | 11.16 | 0.00 | \-33.48 | Very deep-set globes beneath strong supraorbital projection with pronounced orbital shadowing |
| Brow ridge shape | 13.44 | 10.08 | 6.72 | 3.36 | \-3.36 | Pronounced supraorbital bossing with a sharp, continuous brow margin |
| Chin shape | 12.72 | 9.54 | 6.36 | 3.36 | \-12.72 | Broad, square, forward-projected chin with strong pogonion and flat horizontal base |
| Buccal fat size | 11.70 | 8.78 | 5.85 | 2.93 | \-2.93 | Very low buccal fat pad volume with sub-malar hollowing that accentuates male bone mass |
| Ramus length (front) | 11.53 | 8.65 | 5.77 | 2.88 | \-2.88 | Tall, vertically dominant ramus creating a broad, commanding frontal lower jaw |
| Gonion outward growth | 11.04 | 8.28 | 5.52 | 2.76 | \-2.76 | Strong lateral gonial eversion/flare producing a wide, square lower-face silhouette |
| Narrowing upper third | 9.00 | 6.75 | 4.50 | 2.25 | \-2.25 | Noticeably narrower upper third/temples relative to broad bizygomatic and bigonial widths |
| Facial hair development | 7.80 | 5.85 | 3.90 | 1.95 | \-1.95 | High terminal follicle density (heavy even stubble or dense beard capacity reinforcing jaw mass; if clean-shaven with visible dense shadow \= T2–T3; zero visible follicle shadow \= T4) |
| Rough skin texture | 7.20 | 5.40 | 3.60 | 1.80 | \-1.80 | Thicker, coarser mature male dermis with visible pores/grain (porcelain/neotenous skin \= T4–T5) |
| Cheekbone size | 6.91 | 5.18 | 3.46 | 1.73 | \-1.73 | Robust, high, laterally projecting malar bone mass supporting a wide masculine midface |
| Lip fullness | 6.34 | 4.75 | 3.17 | 1.58 | \-1.58 | Relatively thin-to-moderate masculine vermilion fullness with a taut border (very full/plump lips \= T4–T5) |

### Section 4: HARM Pillar (Craniofacial Harmony & Proportions — Base Weight `0.32`, 26 Metrics)

`MAX_HARM = 389.74` \| `WORST_HARM = -409.92` \| `SPAN = 799.66`

| Sub-Metric | T1 | T2 | T3 | T4 | T5 | T6 | Ideal Geometric Range / Anchor |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---- |
| Jaw Width | 20.59 | 18.53 | 10.29 | 6.18 | \-18.53 | \-46.32 | Bigonial width \= `87.5–91.5%` of bizygomatic cheekbone width |
| Eye to Eyebrow Distance | 19.83 | 17.84 | 9.91 | 5.95 | \-5.95 | \-11.90 | Low-set brows close to upper lid crease (`< 0.8×` eye height) without ptosis |
| Brow Ridge Inclination Angle | 19.83 | 17.84 | 9.91 | 5.96 | \-5.96 | \-11.90 | Smooth yet well-defined supraorbital contour transitioning cleanly into forehead |
| Facial Thirds | 19.83 | 17.84 | 9.91 | 5.95 | \-5.95 | \-11.90 | Upper `30.0–32.0%`, Middle `31.4–33.4%`, Lower `33.9–37.0%` of hairline-to-menton height |
| Nasofrontal Angle | 19.06 | 17.16 | 9.53 | 5.72 | \-5.72 | \-34.31 | `116–128°` glabella–nasion–dorsum angle on true lateral profile |
| Neck Width | 19.06 | 17.16 | 9.53 | 5.72 | \-17.16 | \-34.31 | Frontal neck width \= `92–98%` of bigonial jaw width |
| Lower Third Proportion (Total Face) | 18.30 | 16.47 | 9.15 | 5.49 | \-5.49 | \-10.98 | Subnasale-to-menton height \= `34.0–37.0%` of total facial height |
| FWHR | 18.30 | 16.47 | 9.15 | 5.49 | \-16.47 | \-49.41 | `1.95–2.05` (bizygomatic width ÷ mid-brow-to-upper-lip vertical height) |
| Eye Aspect Ratio | 18.30 | 16.47 | 9.15 | 5.49 | \-5.49 | \-10.98 | `3.0–3.7×` horizontal palpebral fissure width ÷ vertical palpebral aperture |
| Gonial Angle | 16.78 | 15.10 | 8.39 | 5.03 | \-10.07 | \-20.13 | `115–121°` posterior ramus to inferior mandibular corpus angle (side profile) |
| Ramus Length | 14.41 | 14.41 | 8.01 | 5.80 | \-10.59 | \-20.13 | Tall posterior ramus (\~0.65–0.75× mandibular body length; note T1 \= T2 \= `14.41`) |
| Thirds of Jaw | 17.54 | 15.78 | 8.77 | 6.48 | \-3.89 | \-23.35 | Balanced transverse/vertical jaw segmentation and harmonious mandibular height |
| Chin to Philtrum Ratio | 12.96 | 11.67 | 6.48 | 3.89 | \-1.95 | \-3.89 | `2.1–2.5×` (lower-lip-stomion/vermilion to menton ÷ subnasale to upper-lip vermilion) |
| Lateral Canthal Tilt | 12.35 | 11.12 | 6.18 | 3.71 | \-3.71 | \-7.40 | `+6° to +8°` upward lateral canthus inclination above horizontal inter-medial-canthal line |
| Mouth to Nose Ratio | 12.35 | 11.12 | 6.18 | 3.71 | \-3.71 | \-7.40 | `1.4–1.6×` cheilion-to-cheilion mouth width ÷ alar nasal base width |
| Eye Separation Ratio (ESR) | 12.20 | 10.98 | 6.59 | 3.66 | \-10.98 | \-65.88 | `45.0–47.0%` (interpupillary distance ÷ bizygomatic cheekbone width) |
| Midface Ratio | 11.90 | 10.71 | 5.95 | 3.57 | \-3.57 | \-7.14 | `0.98–1.02` (interpupillary distance ÷ interpupillary-line-to-upper-lip height) |
| Jaw Frontal Angle | 9.15 | 8.24 | 4.58 | 2.75 | \-4.58 | \-9.15 | `86.5–92.5°` frontal lower-jaw slope convergence angle |
| Cheekbone Setness | 20.00 | 10.00 | 5.00 | 2.50 | 0.00 | \-2.50 | High-set malar apex positioned near inferior orbital rim / lower eye level |
| Face Length Ratio | 20.00 | 10.00 | 5.00 | 2.50 | 0.00 | \-2.50 | `1.33–1.37×` total facial height (trichion to menton) ÷ bizygomatic width |
| Bizygomatic Width | 20.00 | 10.00 | 5.00 | 2.50 | 0.00 | \-2.50 | Broad lateral zygomatic arch projection framing upper and lower thirds |
| Nose to Bizygomatic Ratio | 7.00 | 3.75 | 1.88 | 0.94 | 0.00 | \-0.94 | Alar nasal width ≈ `20%` (`0.19–0.21×`) of bizygomatic cheekbone width |
| Eyebrow Tilt | 10.00 | 5.00 | 2.50 | 0.00 | \-2.50 | \-5.00 | `+6.5° to +11°` medial-to-lateral upward brow axis tilt |
| Medial Canthal Angle | 7.50 | 3.75 | 1.88 | 0.00 | \-1.88 | \-3.75 | Symmetric, acute medial canthi with clean downward-inward vector |
| Bitemporal Width | 7.50 | 3.75 | 1.88 | 0.00 | \-1.88 | \-3.75 | Temple width \= `85–92%` of bizygomatic cheekbone width |
| Lower Third Subdivision (Nostril–Commissure) | 5.00 | 2.50 | 1.25 | 0.00 | \-1.25 | \-2.50 | Subnasale-to-stomion/commissure height \= `31.0–33.5%` of subnasale-to-menton height |

## 3\. Exact Step-by-Step Mathematical Execution

Carry **4 decimal places** through all intermediate steps and round only at the final summary block.

### Step 1: Subsection & Raw Pillar Sums

1. Sum MISC subsections individually first: `YOUR_MISC = MISC_1A + MISC_1B + MISC_1C + MISC_1D + MISC_1E + MISC_1F + MISC_1G` (verify within `[-460.00, +1031.00]`).  
2. Sum the 9 ANGU metrics to get `YOUR_ANGU` (verify within `[+19.03, +149.83]`).  
3. Sum the 11 DIMO metrics to get `YOUR_DIMO` (verify within `[-67.44, +120.00]`).  
4. Sum the 26 HARM metrics to get `YOUR_HARM` (verify within `[-409.92, +389.74]`).

### Step 2: Normalize Each Pillar to `0–10`

- `HARM_10 = ((YOUR_HARM + 409.92) / 799.66) * 10`  
- `MISC_10 = ((YOUR_MISC + 460.00) / 1491.00) * 10`  
- `ANGU_10 = ((YOUR_ANGU - 19.03) / 130.80) * 10`  
- `DIMO_10 = ((YOUR_DIMO + 67.44) / 187.44) * 10`

### Step 3: Continuous Strictly Monotonic Penalty Factor

Base weights:

- `HARM_base = 0.32`  
- `MISC_base = 0.26`  
- `ANGU_base = 0.22`  
- `DIMO_base = 0.20`

For each pillar \$i \\in {\\text{HARM, MISC, ANGU, DIMO}}\$ with `0–10` score \$S\_i\$:

1. Clamp \$S\_i\$ to the active penalty interval `[2.5000, 8.0000]`:  
   - If \$S\_i \\ge 8.0000\$, set \$S\_{c,i} \= 8.0000\$.  
   - If \$S\_i \\le 2.5000\$, set \$S\_{c,i} \= 2.5000\$.  
   - Otherwise, set \$S\_{c,i} \= S\_i\$.  
2. Compute the continuous rational penalty factor (uses pure division; equals `1.0000` at \$S\_i \\ge 8.0\$, increases smoothly as \$S\_i\$ drops, and caps at `3.0000` at \$S\_i \\le 2.5\$ while guaranteeing \$\\frac{\\partial ,\\text{TRUE\_SCORE}}{\\partial S\_i} \> 0\$ globally): `penalty_factor_i = 8.2500 / (S_{c,i} + 0.2500)`

### Step 4: Adjusted Pillar Weights (Do NOT Multiply by `score_i` Inside Weights)

Compute raw penalized weights by multiplying **only** `base_weight_i` and `penalty_factor_i`:

- `HARM_w_raw = 0.32 * penalty_factor_HARM`  
- `MISC_w_raw = 0.26 * penalty_factor_MISC`  
- `ANGU_w_raw = 0.22 * penalty_factor_ANGU`  
- `DIMO_w_raw = 0.20 * penalty_factor_DIMO`  
- `W_total = HARM_w_raw + MISC_w_raw + ANGU_w_raw + DIMO_w_raw`

Normalize so adjusted weights sum to `1.0000` (when all four pillars \$\\ge 8.00\$, weights remain exactly `0.32, 0.26, 0.22, 0.20`; when any pillar is `< 8.00`, its relative weight strictly increases):

- `HARM_weight = HARM_w_raw / W_total`  
- `MISC_weight = MISC_w_raw / W_total`  
- `ANGU_weight = ANGU_w_raw / W_total`  
- `DIMO_weight = DIMO_w_raw / W_total`

### Step 5: Compute Final `TRUE_SCORE`

`TRUE_SCORE = (HARM_10 * HARM_weight) + (MISC_10 * MISC_weight) + (ANGU_10 * ANGU_weight) + (DIMO_10 * DIMO_weight)`

## 4\. Population Rarity & Looks Scale Reference

Map `TRUE_SCORE` strictly onto the source threads' bell-curve rarity distribution:

- `< 2.00`: Otherworldly / unquantifiably unattractive (`< 1 in 2,316` bottom tail)  
- `2.00–2.99`: Extraordinarily to extremely unattractive (`~1 in 2,316` to `1 in 39`)  
- `3.00–3.99`: Very unattractive (`3.0 ≈ 1 in 39`; `3.5 ≈ 1 in 10`)  
- `4.00–4.49`: Solidly / ordinarily unattractive (`4.0 ≈ 1 in 3.7` below median)  
- `4.50–4.99`: Below average, ordinary (`4.5 ≈ 1 in 2.2` below median)  
- `5.00–5.49`: Population average / completely ordinary (`5.0 = 1 in 2` / 50th percentile)  
- `5.50–5.99`: Moderately above average (`5.5 ≈ top 1 in 2.7` / 63rd percentile)  
- `6.00–6.49`: Decently attractive (`6.0 ≈ top 1 in 5.4` / 81st percentile)  
- `6.50–6.99`: Noticeably attractive (`6.5 ≈ top 1 in 16` / 94th percentile)  
- `7.00–7.49`: Considerably attractive (`7.0 ≈ top 1 in 68–100` / 98.5–99th percentile)  
- `7.50–7.99`: Highly attractive (`7.5 ≈ top 1 in 440` / 99.77th percentile)  
- `8.00–8.49`: Surpassingly attractive, model-tier (`8.0 ≈ top 1 in 4,100`)  
- `8.50–8.99`: Exceptionally attractive, elite model-tier (`8.5 ≈ top 1 in 58,000`)  
- `9.00–10.00`: Near perfect, one in millions (`9.0 ≈ top 1 in 1,200,000+`)

## 5\. Mandatory Output Structure

Output all 96 sub-metric ratings grouped by pillar with explicit subsection sums, show the 4-decimal arithmetic trace for Steps 1–5, and conclude with this exact summary block rounded to 2 decimal places:

```
PHOTO LIMITATIONS: [List missing views, lens distortion, lighting, or occluded landmarks]

RAW PILLAR SUMS:
YOUR_HARM: [Value] / 389.74 (min -409.92)
YOUR_MISC: [Value] / 1031.00 (min -460.00) [1A: __ | 1B: __ | 1C: __ | 1D: __ | 1E: __ | 1F: __ | 1G: __]
YOUR_ANGU: [Value] / 149.83 (min 19.03)
YOUR_DIMO: [Value] / 120.00 (min -67.44)

PILLAR SCORES (0-10):
HARM: X.XX/10 (pf = X.XXXX)
MISC: X.XX/10 (pf = X.XXXX)
ANGU: X.XX/10 (pf = X.XXXX)
DIMO: X.XX/10 (pf = X.XXXX)

POST-PENALTY WEIGHTS:
HARM_weight: X.XX (base 0.32)
MISC_weight: X.XX (base 0.26)
ANGU_weight: X.XX (base 0.22)
DIMO_weight: X.XX (base 0.20)

TRUE_SCORE: X.XX/10
Looks rating: X.XX/10 (~[Rarity & descriptor from Section 4])
```

