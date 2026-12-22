# Bookshelf vision experiment: build spec

Dec 22, 2026 · @Chris Mountford

This experiment asks one question: given a pile of shelf photos taken over time, which physical books exist, what are they, where was each one when, and how sure can we be? It also looks for the smallest model that answers well enough.

## Scope

This stage builds a laptop-based test bench, not a product. It has one user, the operator (Christo).

**In scope**

- Import photos of whole shelves, stacks, single spines and covers.
- Find, read and identify the books, keeping several candidates when unsure.
- Merge overlapping photos of the same shelf, and track books that stay, move, leave or arrive.
- Record when and where each photo was taken, editable and allowed to be unknown, and derive libraries from that.
- Let models and people add evidence for or against any result, and compare models using what has built up.

**Out of scope for now:** sign-up, public pages, maps, alerts, QR cards, lending, e-books and audiobooks.

**Fixed rules**

- Everything runs locally by default. No photo leaves the laptop unless a hosted model is explicitly switched on.
- “Unknown” is a valid result. An unidentified book is still counted and shown.
- Original photos and raw model outputs are never changed or overwritten.

**The app is the test bench.** Evaluation data comes only from normal use: photos are uploaded, models interpret them, and the user adds input when they want to. Do not build a separate test suite or a hand-prepared test set.

## Core concepts

The system holds a **probability cloud**: which book, in which place, at which time. A photo starts the cloud. Each interpretation by a model or a person adds evidence that sharpens, shifts or blurs it.

Nothing is ever simply true or false, and no step has to happen for the cloud to be useful. User input is welcome, carries a lot of weight and is never required.

| Concept | Meaning | Example |
| --- | --- | --- |
| Photo | An image with a time and a location, either of which may be unknown | Photo 12, Tuesday afternoon, near the station |
| Sighting | One spine or cover visible in one photo | The third spine from the left in photo 12 |
| Copy | One physical book, seen in one or more sightings | A worn paperback of Dune |
| Identity | The work and edition a copy might be | Dune 85%, Dune Messiah 10%, other 5% |
| Evidence | One interpretation by a model or person, for or against something | Model X reads “DUNE” on this spine |
| Library | The copies probably at one place over a period | The books at home this summer |

“Same book” is two questions: is it the same edition, and is it the same object? Both are answered with probabilities. Identical copies may never be separable.

Identity can stop at any level: a book → a work → likely editions → one edition → one printing.

## Pipeline

Each stage has a fixed input and output, so any method can be swapped without touching the others. Each stage can be rerun alone from stored results.

1. **Import.** Hash and store the original. Fill in time and location from the file or device where available. Otherwise default to the current time and location, marked as such, or leave the location unknown if it isn’t available. Let the user edit both at any time.
2. **Describe the scene.** Guess the type of place (home, street library, bookshop, public library, unknown) and whether the photo shows shelves, a stack or single books.
3. **Find books.** Return an outline, orientation and reading order for each spine or cover, including unreadable ones.
4. **Read.** Extract text, and separately note publisher logo, colours, typography, series design, stickers and wear.
5. **Identify.** Look up candidates and return a ranked list with scores, always including “none of these”.
6. **Merge photos.** Decide which photos show the same shelf and align them, using time, location, image features and the order of neighbouring spines.
7. **Match copies.** Link sightings to physical copies across photos and dates, and classify each as stayed, moved, not seen or new.
8. **Revise.** When new evidence arrives from a model or a person, update every linked probability, including those for older photos.

**Methods to support**

- Finding and reading in one step: a vision model on the whole photo.
- Finding first: a spine detector, then OCR, a vision model or both on each crop.
- Identifying: text search in a local book database, comparison with known cover and spine images, and optional web product search (off by default).

**Rules for matching copies**

- One copy cannot appear twice in a single photo.
- Overlapping photos taken together must not create duplicate copies.
- A hidden or out-of-frame area is not evidence that a book is missing. Store which part of the shelf each photo covers.
- A move is a likely match to be scored, never assumed from the title alone.

## Time, location and libraries

Time and location are part of the first version, alongside photos and books. Together they are what turn separate sightings into a library.

**On every photo**

- **Time taken:** value, precision (exact, day, month, year or unknown) and source. Upload time is also stored separately. If the file has no time, the upload time is used as an editable default, with its source marked as assumed.
- **Location:** coordinates, accuracy in metres, an optional place name and source. Any of these can be unknown. If the file has no location, the device’s current location is used as an editable default where the browser allows it.
- **Editable:** the user can add, change or clear either one. The original value stays in the history.
- **Never required:** a photo with neither is processed normally. Denying location permission blocks nothing.

**Deriving a library**

1. Photos close together in location suggest the same place. The scene helps separate a home from the street library outside it.
2. Shared books and neighbouring spines can link photos when location is missing or imprecise.
3. The books probably at a place over a period form its library.
4. The chance that a book is still there falls as time passes without a sighting, and faster at a street library than at home.
5. Photos that can’t be linked stay in an “unplaced” group until more evidence arrives.

## Data model

Evidence is only ever added. The current view of books, places and times is calculated from it.

| Record | Key fields |
| --- | --- |
| user | id, name, role (the operator is the first user) |
| photo | id, file hash, uploaded by, uploaded at, capture session |
| photo (time) | taken at, precision, source |
| photo (location) | latitude, longitude, accuracy, place name, source |
| place | id, type, name, approximate location, visibility |
| shelf | id, place (may be unknown), name |
| photo\_shelf | photo, shelf, area covered, alignment, probability |
| sighting | id, photo, outline, order on shelf, crop file |
| copy | id, notes; no title stored here |
| work / edition | id, title, authors / publisher, year, ISBN, format, external ids |
| evidence | id, subject, type, value, for or against, raw score, source (user or model run), time |
| evidence\_link | evidence, the crops or earlier evidence it was based on |
| model\_run | id, stage, method, model name and version, settings, prompt version, raw output, duration, cost |
| weight\_event | id, source, evidence type, new weight, reason, set by, time |
| belief | subject, candidates with probabilities, calculated at, evidence and weights used |
| evaluation | id, pipeline settings, photo set, belief version compared with, scores |

**Evidence types:** outline, text, work, edition, printing, ISBN, same copy, same shelf, place, place type, time taken, location, not a book, no books missed in this photo.

Keep editions simple at first: one work has many editions, and printing is an optional note.

## How evidence builds up

Every probability can be traced back through its evidence to a crop in an original photo. The review page shows that trail for any book.

1. A model interprets a photo and proposes candidates.
2. Another model can support, contradict or refine them.
3. A user can do the same, whenever they feel like it.
4. Each addition updates the belief. Earlier beliefs are kept, so the change over time can be seen.

**Rules**

- **Raw scores stay raw.** A model’s stated confidence is stored but not treated as a probability until calibrated.
- **Agreement is not always independent.** Models reading the same crop share its blur and glare, and may share training errors. Their agreement counts for less than agreement between separate photos.
- **Alternatives survive.** Keep the leading candidates and an “other” share. No probability reaches exactly 0 or 1.
- **Ripples are limited.** Strong evidence about one edition can nudge similar spines elsewhere, not settle them.

Start with a simple, documented way of combining evidence, and replace it only when a comparison shows something better.

## User input and weight

A user is one more source of evidence, usually a very strong one.

On the review page, a user can:

- support, reject or change a title, author or edition
- say “can’t tell” or “not a book”
- redraw, split or merge outlines
- say two sightings are, or are not, the same copy
- edit the time, location or place
- scan a barcode, or add a photo of the cover or publishing page

The app never nags for any of this.

Each input records the user, time, method (by eye, book in hand, barcode, publishing page) and whether a model’s suggestion was visible first, because people tend to accept plausible suggestions.

**Barcodes** are strong evidence of an ISBN, not proof. They can be covered, reused or scanned against the wrong spine, and one ISBN can cover several printings.

**Weight**

- Every source, model or person, has a weight for each type of evidence. Someone may be strong on titles and weak on editions.
- The operator starts with a very high weight, through the same mechanism as every other source.
- Weights can rise or fall, for all of a source’s evidence or only from a given date. In the worst case a weight falls to almost nothing.
- A weight change recalculates the affected beliefs and evaluations from stored outputs, without rerunning models. The original evidence stays on record.

## Models

The goal is the smallest model that solves the problem well enough, not the largest one the laptop can run. Models are tried from small to large, and a hosted model is simply a higher step.

| Step | Type | Candidates to check at build time |
| --- | --- | --- |
| 0 | OCR only, no language model | Any well-supported local OCR engine |
| 1 | Vision model, about 2–4 billion parameters | Qwen3.5 2B or 4B, Gemma 4 E4B |
| 2 | Vision model, about 8–9 billion | Qwen3-VL 8B, Qwen3.5 9B |
| 3 | Vision model, about 26–35 billion | Gemma 4 26B, Qwen3.8 27B |
| 4 | Hosted frontier model | Chosen only if step 3 falls short |

These names come from December 2026 search listings and have not been tested. The coding agent should confirm availability, image support and licence before use.

**Requirements**

- Models are chosen in a settings file. Changing one needs no code change.
- Each stage can use a different model.
- If a model won’t run on the laptop, record “not runnable here” and carry on. This is not a failed quality result.
- Pin the exact model version, compression level, prompt and settings for every run.
- Hosted models need a key, an explicit switch and a spending cap that stops the run when reached.

## Evaluation

A model is compared with the current belief about each book, built from all the **other** evidence. A book counts in proportion to how strong that evidence is. There are no pass marks; finding what is good enough is a result of the experiment.

| Question | Measure |
| --- | --- |
| Are books found? | Agreement with the best-supported outlines |
| Are works identified? | Probability the model gives to the best-supported answer, and whether it is in the top five |
| Are editions identified? | The same, where edition evidence exists |
| Is confidence honest? | Stated probability compared with how often it holds up |
| How bad are mistakes? | Share that are confident but contradicted by strong evidence |
| Are photos merged well? | Books counted twice, and books wrongly joined |
| Are places and moves tracked? | Agreement on same place, stayed, moved, not seen and new |
| Is it practical? | Seconds per photo and cost |

**Reading the results**

- **Say what the score rests on.** Each report shows how much of its evidence came from users, barcodes, other models or repeat photos.
- **Agreement between models is not accuracy.** With no user or barcode evidence, a report measures consensus and must be labelled that way.
- **A model never marks its own work.** Its own evidence, and evidence derived from it, is removed from the comparison.
- **Silence is not support.** A book the user leaves alone gains no weight from that.
- **Show uncertainty by shelf,** because books in one photo share the same lighting and angle.
- **Hold back whole shelves** from prompt and weight tuning.

**Finding what is good enough**

1. Plot each model’s results against its size, time and cost.
2. Look for the point where a bigger model stops improving the belief by a meaningful amount.
3. The operator looks at real shelves at that point and judges whether it feels good enough. Record that view and its date.

## Experiments

1. **Whole photo or separate spines?** Compare a vision model on the full photo with finding spines first, at each model step.
2. **What does each clue add?** Identify books from text alone, then add design features, then image comparison.
3. **Can spines reveal editions?** Measure how often design narrows or settles the edition, using books that have barcode or publishing page evidence.
4. **Do more photos help?** Compare one photo with two to five overlapping photos of the same shelf.
5. **Can moved books be followed?** Test moves within a shelf, between shelves and between rooms, including two copies of one edition.
6. **Does later evidence repair earlier results?** Add covers and barcodes afterwards, then measure the change in old sightings.
7. **How much does user input change?** Compare beliefs built from models alone with those that include the user, then lower the user’s weight and see what shifts.
8. **Which model is enough?** Combine the results above into the smallest acceptable setup.

## Building evidence through use

Only the first step needs a person.

1. Upload one or more photos. Time and location are filled in if available.
2. A model interprets them and creates the first beliefs.
3. Other models can be run on the same photos at any time, adding to or challenging those beliefs.
4. The user can add input on any book, time or place, in any amount, or none.
5. Everything is stored together, so any later model can be compared using it.

If the user has looked over a whole photo, one optional tap records “no books missed”. This is the main way to learn about books that every model overlooked.

**Photos worth uploading over time**

- Several overlapping views of the same home shelves.
- The same shelves weeks later, after books have moved.
- 10–20 street libraries, with return visits to a few.
- Bookshop and public library shelves, small stacks and single covers.

## Build order

Each milestone should work on its own before the next begins.

1. **Photo, time, place, books.** Upload photos with editable time and location, either of which may be unknown. One local vision model proposes books with probabilities, and the user can add input, including barcodes. Done when a photographed shelf appears as books at a place and time, and each one traces back to its evidence.
2. **More than one opinion.** Run several models on the same photos, combine their evidence and see them side by side. Done when a second model visibly changes the probabilities.
3. **Model steps.** Add OCR only, spine finding first and larger models. Done when experiments 1 and 2 have reports.
4. **Editions.** Add design clues and image comparison. Done when experiment 3 has a report.
5. **Several photos.** Merge overlapping photos. Done when experiment 4 has a report.
6. **Libraries over time.** Match copies across dates and places, and derive the library at each place. Done when experiments 5 and 6 have reports.
7. **Changing weights.** Raise or lower a source’s weight in the app and recalculate. Done when experiment 7 has a report.
8. **Decision.** A short report on experiment 8, recommending the smallest acceptable setup and whether hosted models are needed.

The user, time, location, evidence, weight\_event and belief records exist from milestone 1.

**Suggested technology:** Python, SQLite, files stored by hash, and a small web page served from the laptop. Start with Ollama for local models, behind an interface that allows others. The agent may propose alternatives with reasons.

## Assumptions and later features

**Assumptions to challenge**

- Book data comes from a local import of [Open Library’s monthly data files](https://openlibrary.org/developers/dumps). Its live service is [not meant as a backend for other services](https://openlibrary.org/developers/api). The files are large, so test a partial import first.
- Some books will be missing from that data. A person can create a work or edition by hand.
- Photos may lack time, location or both. The experiment must work without them.

**Agreed for the later product, not built now**

- One index across all street libraries within an adjustable radius, 2 km by default, seeded by whichever ones people scan.
- Street library sightings fade after 30 days and are hidden by default after 90.
- A “wanted” list with nearby alerts.
- Taking a photo is the only effort asked of anyone. QR codes are never required.
- Private and public places use the same records with different visibility. A photo is published only when it clearly shows a street library.
- Moments: photos kept as dated memories of the books present, with an optional note.

**Design consequence:** keep place type, visibility, user and time on the records from the start, so these features need no redesign.
