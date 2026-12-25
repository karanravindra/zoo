# Tagger

Take a dataset (images or text), embed it, look at the embeddings, tag items, train probes on the tags, and run a
decision model over the items. Embedding is a CLI step; everything else happens on a website (FastAPI + React). No
training, so no Lightning or W&B here.

| | |
| --- | --- |
| Data | one or more `--source`s: a folder of images (or of parquet files), a `.jsonl`/`.json`/`.csv`/`.parquet` file, or a Hugging Face dataset. Several sources make one corpus |
| Files | `<DATA_ROOT>/tagger/<name>/` (see `store.py` for the layout) |
| Extra dependencies | the `tagger` uv group (FastAPI, uvicorn, httpx) for the website, and Node for building its frontend. [Ollama](https://ollama.com) for text embeddings (`ollama pull embeddinggemma-2:270m`) and for decision runs (`ollama pull d3`) |

```
uv run projects/tagger/cli.py embed --name faces --source /path/to/images                     # images (default SigLIP 2)
uv run projects/tagger/cli.py embed --name faces --column image --limit 1700 --source data/face_sets/afhq data/face_sets/ffhq data/face_sets/celeba data/face_sets/fairface data/face_sets/utkface data/face_sets/lfw   # six face datasets, one corpus (see "Face datasets" below)
uv run projects/tagger/cli.py embed --name reviews --modality text --source reviews.jsonl    # text (default embeddinggemma-2, run by Ollama)
uv run projects/tagger/cli.py embed --name reviews --modality text --source reviews.jsonl --model bge-base   # a second embedding, from Hugging Face
uv run projects/tagger/cli.py embed --name wikiart --source data/wikiart --column image --limit 10000   # paintings: a folder of downloaded parquet shards; style, genre and artist show as names
uv run projects/tagger/cli.py embed --name flickr8k --source data/flickr8k --column image --split all --caption caption_0 caption_1 caption_2 caption_3 caption_4   # photos with their captions: an image embedding and an image+caption one
uv run projects/tagger/cli.py embed --name wildchat --modality text --source allenai/WildChat-1M --column conversation --turns first --limit 10000   # chat data: each conversation's first user message
uv run projects/tagger/cli.py embed --name faces --column image --limit 1700 --source data/face_sets/afhq data/face_sets/ffhq data/face_sets/celeba data/face_sets/fairface data/face_sets/utkface data/face_sets/lfw --model dinov2-base   # same items, DINOv2 (appearance, not concepts)
uv run projects/tagger/cli.py embed --name faces --column image --limit 1700 --source data/face_sets/afhq data/face_sets/ffhq data/face_sets/celeba data/face_sets/fairface data/face_sets/utkface data/face_sets/lfw --model dinov3-base   # DINOv3; gated on the Hub, accept its license first
uv run projects/tagger/cli.py embed --name afhq --source data/afhq_v2 --split all --model bioclip-2   # a second embedding of the same items: BioCLIP 2, trained on species photos (jaguar vs leopard); needs the `tagger` group (open_clip)
uv run projects/tagger/cli.py project --name faces --n-neighbors 15                           # precompute a UMAP (optional)

(cd projects/tagger/web && npm install && npm run build)                                      # once, and after changing the frontend
uv run --group tagger projects/tagger/cli.py serve                                            # the website, at http://127.0.0.1:8000
```

Face datasets: `data/face_sets/<name>/` holds parquet shards downloaded from the Hub (with `huggingface_hub.hf_hub_download`;
a source needs its shards in one flat folder), and each folder is one `--source`, so the `source` column tells them apart in the plot:

| `source` | Hub dataset | shards taken | images in them | columns that show up |
| --- | --- | --- | --- | --- |
| `afhq` | `huggan/AFHQ` | both (sorted by class, so all of them) | 16,130 | `label` (cat, dog, wild; from a `labels.json`) |
| `ffhq` | `merkol/ffhq-256` | 3 of 15, evenly spaced | 14,000 of 70,000 | none |
| `celeba` | `flwrlabs/celeba` (aligned, with attributes) | 2 of 19 train shards, spaced | 17,133 | `celeb_id` and its 40 attributes (`Smiling`, `Eyeglasses`, `Blond_Hair`, ...) |
| `fairface` | `HuggingFaceM4/FairFace` (padding 0.25) | 1 of 2 train shards | 43,372 | `fairface_age` (a bucket such as `20-29`), `gender`, `race` (names from a `labels.json`) |
| `utkface` | `nu-delta/utkface` | all 3 (filenames start with the age, so the shards may be sorted by it) | 23,705 | `utkface_age` (an integer), `gender`, `ethnicity`, `date`, `file_name` |
| `lfw` | `bitmind/lfw` | the only one | 13,233 | `filename` (it holds the person's name) |

`--limit 1700` takes a random 1,700 of each, 10,200 in all. Columns a source lacks are empty for its items. A column the sources hold as different kinds of value (the two ages) stays apart, as `<source>_<column>`, instead of becoming one column of mixed strings; one that they hold alike (`gender`) is one column. The
attribute, age and race columns are the datasets' own labels, shown as they came (as colors or filters, not as tags).

The website serves `web/dist`. To work on the frontend, run `serve` and, in `web/`, `npm run dev` (Vite proxies `/api` to
port 8000).

Tests (they use a synthetic dataset and a fake Ollama, never your data or a model):

```
uv run --group tagger pytest projects/tagger/tests                                            # the API
(cd projects/tagger/web && npm test)                                                          # selection geometry, tour, decision drafts
(cd projects/tagger/web && npm run typecheck && npm run lint)
```

Files:
- `config.py`: `EmbedConfig`, `ProjectConfig` and `ServeConfig`, the commands' flags.
- `data.py`: `load_source` turns the sources into one items table: `id`, `value` (image path or text), `source` (which
  source the item came from; named after its folder or dataset id, `--limit` applies to each), and the sources' other scalar columns (a folder's sub-folder names become `label`; a column that sources hold as different kinds of value, such as a string in one and an integer in another, is kept apart as `<source>_<column>`). Images of a Hugging Face dataset are saved
  under the dataset folder (JPEG and PNG as they are, anything else as PNG), and its class-label columns show their names (a folder of shards carries none: put a `labels.json`, column -> list of names, in
  the folder; WikiArt's came from `https://datasets-server.huggingface.co/info?dataset=huggan/wikiart`).
  To take part of a big dataset, download a few of its parquet shards (`huggingface_hub.snapshot_download(repo, repo_type="dataset", allow_patterns=[...], local_dir="data/<name>")`, evenly spaced if the shards may be sorted) and pass that folder as the source. A text column of chat messages (a list of `{role, content}`, as in WildChat) becomes one text per
  conversation: `--turns first` keeps the first user message (what people ask), `--turns all` renders every message as
  `role: content` (long, so slower to embed and to score). `--limit` samples before flattening. `load_dataset` is not streaming, so give it a file or a small dataset, not a multi-terabyte
  one (sample it to a parquet file first).
- `embedders.py`: `ImageEmbedder` (SigLIP/CLIP-style `get_image_features`), `TextEmbedder` (CLS or mean pooling) and
  `OllamaTextEmbedder` (an Ollama server's `/api/embed`), all returning unit-norm float32 arrays. `--model` takes a
  registry key, `ollama:<tag>` or any Hugging Face id. A new modality is a class with `embed(values, ...)` plus a branch in
  `make_embedder`.
- `projection.py`: PCA and a cached cosine UMAP.
- `probe.py`: tasks (named sets of tags) and the logistic-regression probe trained on them.
- `decide.py`: decision models over Ollama: question validation, saved decisions, results, and the background run.
- `store.py`: dataset paths, listing, and reading/writing items, embeddings and tags.
- `cli.py`: `embed`, `project` and `serve`.
- `server.py`: the API (and, once built, the site). It keeps no selection; the browser sends item ids.
- `web/`: the frontend: Vite, React, TypeScript, Tailwind and [shadcn/ui](https://ui.shadcn.com) (Base UI, `nova`
  preset; add components with `npx shadcn@latest add <name>` inside `web/`). `src/store.tsx` holds the shared state,
  `src/components/Scatter.tsx` is the canvas plot (`TourPlot.tsx` turns it, with the maths in `src/lib/tour.ts`),
  `src/panels/` has one file per tab, `src/lib/api.ts` types the API.
- `labels.py`: `facet:value` labels from several labellers (`facets.json`, `labels.parquet`); nothing in the app calls it yet.
- `tests/`: the API tests (`conftest.py` makes the project importable).

## Embedding models

Text defaults to **`embeddinggemma-2`**: Ollama's `embeddinggemma-2:270m`, the 270M text core of Google's EmbeddingGemma 2
(768 dimensions, 8K-token context, 100+ languages). Pull it once, keep Ollama running, then embed:

```
ollama pull embeddinggemma-2:270m
uv run projects/tagger/cli.py embed --name fineweb_edu --modality text --source data/fineweb_edu/fineweb-edu-10k.parquet
uv run projects/tagger/cli.py project --name fineweb_edu --model embeddinggemma-2
```

It is an instruction-tuned embedder: every text is sent with Google's *clustering* prefix, `task: clustering | query: `
(the same prefix for all items, the "symmetric" case in its [guide](https://ai.google.dev/gemma/docs/embeddinggemma/inference-embeddinggemma-with-sentence-transformers)),
which suits exploring, tagging and probing. Ollama cuts a text longer than the model's context. A second embedding of an
existing dataset must come from the same `--source`, so the items line up; the site opens on the newest embedding and the
top bar switches between them. Other text models: `--model bge-small | bge-base | minilm` (Hugging Face), any Hugging
Face id, or `--model ollama:<tag>` for another Ollama embedding model (no prefix). Hosts other than localhost: `OLLAMA_HOST`.

### Images with captions

An image dataset that has text describing each image (a caption, or the prompt that made it) can be embedded with it:
`--caption <column> [<column> ...]` keeps the usual image embedding and adds a second one, `<model>-caption`, which is the
image vector beside the vector of its captions (a line per column, embedded by the text default, or `--caption-model`).
The two are not averaged into one vector, since they live in different spaces; they sit side by side, scaled so that two
items' similarity is `(1 - w)` × how alike the pictures look + `w` × how alike the captions read (`--caption-weight w`, 0.5
by default). That gives neighbours that look alike *and* are about the same thing, which pictures alone do not (a dog on
snow and a dog on a beach). The top bar switches between the two embeddings, so you can compare them; `project` each with
`--model <model>-caption`. Run it once with the same `--source`: the image half is reused if it exists, and only a missing
half is computed. `--split all` joins every split of a dataset (Flickr8k has train, validation and test). Which blend
gives the better map is a matter of looking: it has not been measured.

## The website

- **Plot**: a UMAP (or the first two PCs) of the chosen embedding, colored by any low-cardinality column, by tag, by a
  probe's predictions or by a decision's answers (numbers get a gradient). Tools: lasso, box and pan; scroll to zoom,
  double-click to reset, right-drag always pans, Shift adds to the selection and Alt takes away. Click a color in the
  legend to select it (with Shift or Alt to add or take away). Hover a point for its picture or text, source, tags,
  probe predictions and decision scores.
- **Selection** tab: tag or untag the selection, *Zoom in* (fit a layout on the selection alone with the settings of the
  Project tab; see below), *Find similar* (the items nearest the selection's centroid, which
  can be selected), and tick items to drop them from the selection or keep only them. Click an item for the whole text.
  *Picture size* sets how many pictures fit across.
- **Search** tab (image datasets): type a text query ("a person wearing sunglasses"); the best *k* items by cosine
  similarity become the selection, shown with their scores, so tagging, *Zoom in* and the rest apply. Separate
  phrasings of one query with `;` (up to 8): their text embeddings are averaged and re-normalised. The query goes
  through the text tower of the embedding being viewed (`POST /api/datasets/<name>/search` with `model`, `queries`,
  `k` up to 2000; it returns `ids`, `sims` best first, `model`, `queries`). The tower loads on the first query
  (a few seconds on the CPU, a larger model more) and is kept; queries are encoded on the CPU in float32, so a
  training job keeps the GPU. SigLIP / SigLIP2 get lower-cased text padded to 64 tokens, as they were trained. Search
  works with the SigLIP, CLIP and BioCLIP 2 embeddings; DINOv2/DINOv3 (and a `-caption` blend) have no text tower, so
  the tab is disabled for them. Quality follows the embedding model: if `siglip2-base-256` ranks poorly, embed the
  dataset once more with a larger text-capable model (`--model siglip2-so400m`) and switch to it in the top bar.
- **Project** tab: other views of the same data. *Filter by a column* (any column the plot can be colored by: data, tag,
  probe, decision): tick categories, or give a range for a number, and *Select* the matches. They replace the selection,
  join it, are removed from it, or are kept only if already selected (*Within*, which chains one filter after another).
  This is done in the page from the column it already loads, with no request. *Fit a layout* fits a 2-D layout on the
  selection, on the shown layout's items (to refit them with other settings) or on everything: UMAP (neighbors, minimum
  distance and seed), the first two principal components, or a tour (below), on any of the dataset's embeddings. Each
  layout becomes a tab under the main plot (up to 12), labelled with how it was made, so two embeddings or two settings
  can be compared; selecting in a layout selects those items everywhere, so the next filter or fit can start from them.
  The main plot always shows the whole dataset. To compare embeddings side by side, fit *Everything* on the other one:
  the two plots share selection and colors. A layout is fit by the server on request
  (`POST /api/datasets/<name>/zoom`). UMAP is single-threaded and took about half a minute for 8,000 items here; one of
  everything is cached next to the embedding like the main plot's, one of part of the dataset is not (and takes at most
  20,000 items). Layouts live in the page, so a reload loses them. Switching dataset clears them; switching the main
  plot's embedding or view does not.
- **Tour** (a method of *Fit a layout*; with it chosen, *Zoom in* tours the selection): the items on their top 8
  principal components, turning from one pair to the next (1x2, 3x2, 3x4, ... 1x8) by rotating one screen axis at a
  time, so groups that the first two components hide come apart. It has play/pause and a position slider, keeps its
  scale while turning, and pressing on the points pauses it, so they hold still under the lasso. With reduced motion
  set in the system, it starts paused.
- **Decisions** tab: see below.
- **Probes** tab: a task is a named set of tags used as classes (`species` = lion, tiger, jaguar), saved in
  `tasks.json`. It shows how many items each class has now, how many are unlabeled and how many are left out for
  carrying two classes. *Train* fits a logistic regression on the current embedding, over the items carrying exactly
  one of the task's tags, and reports cross-validated accuracy and per-class precision/recall (*Train all* does every
  task). Then it can select the most uncertain unlabeled items (the best ones to label next), select confident
  predictions of a class, or accept its predictions for the current selection as tags. The server keeps them in memory
  (train again after a restart): a result per task and embedding, and, for *Color by* and the hover, each task's latest
  predictions from whichever embedding it was last trained on.
  Cross-validated accuracy is not an independent test if the tags came from lassoing clusters of the same embedding.
- **Tags** tab: counts; click a tag to select its items; the pencil on a row renames it (Enter saves, Escape cancels).
- Your choices persist in the browser's localStorage (`tagger.*` keys) and come back after a reload: the dataset, the open tab,
  the view (UMAP or PCA), the lasso/box/pan tool, and the controls of each panel (the decision model and run settings, the
  probe settings, the Project tab's settings, and so on). What names a dataset's own things is kept per dataset (its
  embedding, color-by, projection settings, open decision and probe task). A saved value that no longer fits (a model that is
  gone, a prediction lost in a restart) falls back to the default. The selection, layouts and tag edits are not saved.
- A decision's results panel draws a choice question as horizontal bars (answers labelled, counts on a labelled axis; the 12
  most common, click one to select its items) and a number question as a histogram with a count axis and its range along the
  bottom.
- **Undo** (Selection tab, also shown when nothing is selected) takes back the latest tag change: adding or removing a tag on
  items, or accepting a probe's predictions. Hover it to see what it will undo. The server keeps the last 30 steps in memory per
  dataset, so a restart clears them, and a rename starts the history over (`GET/POST /api/datasets/<name>/tags/undo`).
- The **tag box** in the Selection tab suggests your existing tags as you type, forgiving typos (`speceis` finds `species:lion`; letters
  in order work too, `sptg` finds `species:tiger`; a query of three letters or fewer must match exactly), best match first, with their counts:
  pick one with the arrows and Enter, or the mouse; Enter with nothing highlighted adds what you typed.
- **Color by** has `tag` (an item's tags, joined) and, for every `facet:value` tag, `tag:<facet>` (for `species:lion`,
  `tag:species` colors by `lion`): one category per value, grey for items without the facet, so you can color by one kind
  of tag at a time. A facet appears as soon as a tag of that form exists.

## Decision models

A decision model reads an item and answers questions you write, without generating text: a **yes/no** question gives the
probability that it is true, a **choice** gives the chosen option and its confidence, a **score** gives the expected
level of an ordered rubric. They are served by Ollama's `/v1/systemone` (models with the `decision` capability, listed at
[ollama.com/search?c=decision](https://ollama.com/search?c=decision); `d3` is the default pick here). `OLLAMA_HOST` points
at another server.

A *decision* is a named set of questions, saved in `decisions.json`. *Run* scores a chosen set of items (the selection, a
random sample, or all) in a background thread and saves results every 20 items to `decisions/<decision>.parquet`: one
column per question, named `<decision>.<question>` (a choice also has `.conf`). They join to the items by id, so they
show up in *Color by*, in each item's hover and dialog, and in the results panel, which has:
- the distribution of each answer, and *Select ≥ / < / top N* on a threshold (optionally only within the selection);
- *Check against your tags*: pick a tag for the items that should score high and one for those that should score low
  and see AUC and precision/recall at a sweep of thresholds, before trusting a threshold;
- from there, tag the selected items as usual, and let a probe extend those tags to the rest.

What a run costs, measured with `d3` (4B) on an M-series Mac: each question is a full forward pass over the item, about
0.9 s for 1,500 characters and growing with length; several requests at once are no faster. Three questions over 10,000
items is hours, so a run defaults to a sample, shows an estimate and then a live ETA, and can be cancelled (what was
scored is kept). Each item's text is cut to *Read the first N characters* (2,000 by default); a test with an 8,000-token
text was accepted without an error but took 27 s, and I did not check whether Ollama truncates silently, so keep the
cut short. A random sample is drawn from the items not scored yet, so repeating it adds new ones. One run at a time; its
decision cannot be cleared, deleted or re-worded until it ends.

**Images** work with a decision model that has the `vision` capability (the site lists only those for an image dataset;
`ollama show <model>` prints a model's capabilities, and Ollama needs to be v0.35.1 or later). Each image goes to
`/v1/systemone` in `images` as a base64 JPEG shrunk to *N px on its longer side* (512 by default), beside a fixed
neutral `state` ("An image to judge."): the item's own columns (style, label, ...) are never sent, so they cannot
leak into the answers, and the question wording has to carry the context ("Is this painting a portrait?"). A file that
cannot be read counts as one failed item. The time per image has not been measured, so there is no estimate before a
run: start with 20 to 50 items and read the live ETA. Ollama's docs name the Clef models as the ones that judge images,
while `d3` and `d1-omni` report `vision` locally; the code relies on that flag, and no real model has been run on an
image through it yet (only fakes in the tests).

Once a decision has results its questions are read-only (changing them would leave stale columns): duplicate it, or
clear its results. `embed --overwrite` renumbers the items, so it deletes the decisions' results along with the tags.

## Tags

`tags.parquet` holds one row per `(id, tag)`, so an item can have several tags. It is rewritten atomically on every
change. Re-embedding a dataset with `--overwrite` renumbers the items, so it deletes the tags.

Renaming (`POST /api/datasets/<name>/tags/rename`, with `old`, `new` and `merge` in the body, so a tag may hold `/` or `:`)
changes the tag on its items and in the classes of every probe task that uses it. A probe trained on such a task is
dropped (its predictions name the old tag), so retrain it. Naming a tag after one that exists merges the two: the site
asks first, and the server refuses unless `merge` is set, because the two cannot be told apart again. A merge keeps the
tags as they were in `tags.before-merge.parquet` (the latest merge only); a plain rename is undone by renaming back.

## Not built yet

Crop embeddings for local attributes (eye color), tag provenance (human vs. accepted prediction or decision), clustering,
export of tagged items, persisting probe predictions, keeping layouts across a reload.
