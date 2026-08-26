# LabelForge AI

A desktop application for preparing, reviewing, correcting, enriching and
exporting **vision-language-model datasets**.

It manages images, bounding boxes, structured JSON metadata and free-text
analysis, with optional assistance from a local llama.cpp (or any
OpenAI-compatible) inference server — while keeping a hard line between what a
model *suggested* and what a human *verified*.

---

## Contents

- [Overview](#overview)
- [Screenshots](#screenshots)
- [Features](#features)
- [Installation](#installation)
- [Running](#running)
- [Dataset format](#dataset-format)
- [Import formats](#import-formats)
- [Export formats](#export-formats)
- [Bounding box convention](#bounding-box-convention)
- [Dynamic schema](#dynamic-schema)
- [Local llama.cpp setup](#local-llamacpp-setup)
- [Model configuration](#model-configuration)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Data safety](#data-safety)
- [Troubleshooting](#troubleshooting)
- [Development structure](#development-structure)
- [Testing](#testing)
- [Packaging](#packaging)

---

## Overview

The application is built around three ideas.

**1. The schema is data, not code.** Nothing in the codebase hard-codes
`label`, `authenticity` or any category list. A dataset's fields are defined by
the user in the Schema Manager, inferred from an import, stored in the project
file, rendered by the inspector, and used to build model prompts. The bundled
default schema is a *starting suggestion* — every field in it can be renamed,
retyped or deleted.

**2. Imported data is never silently discarded.** A record carrying keys the
schema has never heard of keeps them, verbatim, through editing and export. A
malformed `bbox` is preserved rather than dropped, and reported by the
validator instead. On import you are offered the chance to adopt unknown fields
into the schema, but declining only means they get no schema entry — the data
stays.

**3. A model suggestion is not ground truth.** AI output never lands on an
annotation directly. It always passes through a per-field diff that a human
accepts or rejects, and every annotation records who last touched it
(`human`, `ai`, `ai_then_human`) so dataset quality can be audited later.

---

## Screenshots

### Annotate workspace

Dataset browser, image canvas with editable boxes, and the schema-driven
inspector.

![Annotate workspace](docs/screenshots/annotate.png)

### AI suggestion diff

Model output never lands on an annotation directly. It is shown per field,
labelled with the analysis mode and the model that produced it, and applied
only where a human ticks the box.

![AI suggestion diff](docs/screenshots/ai-diff.png)

### Dataset Schema Manager

Fields, types and choices are data. The right-hand pane previews the inspector
form the schema will generate.

![Schema Manager](docs/screenshots/schema.png)

### Review workspace with the AI panel

Note the capability strip: an unprobed server reports `?` rather than claiming
support it has not demonstrated.

![AI panel](docs/screenshots/ai-panel.png)

### More

| | |
|---|---|
| [Model servers](docs/screenshots/models.png) | [Prompt templates](docs/screenshots/prompts.png) |
| [Import](docs/screenshots/import.png) | [Export](docs/screenshots/export.png) |
| [Validation](docs/screenshots/validation.png) | [Statistics](docs/screenshots/statistics.png) |
| [Settings](docs/screenshots/settings.png) | |

---

## Features

### Dataset handling
- Import a single image, a folder (optionally recursive), or an existing dataset
- Automatic `image001.jpg` ↔ `image001.json` pairing; a missing JSON simply
  marks the image **Unannotated** rather than failing
- Manifest imports: per-image record arrays, filename-keyed maps, JSONL, and
  VLM conversation files
- Drag and drop images, folders, JSON files and manifests onto the window
- Virtualized browser that stays responsive with tens of thousands of images
- Filters (All / Annotated / Unannotated / Modified / Validated / Needs Review /
  AI Generated / Errors) and search across filename, labels, metadata and tags

### Annotation
- Custom `QGraphicsView` canvas: smooth pan, wheel zoom, fit, 100%, minimap
- Create, select, move, resize, duplicate, copy, paste and delete boxes
- Eight resize handles that stay a constant size at any zoom
- Boxes are overlays — the source image is never modified
- Nested boxes stay clickable (smaller boxes sit above larger ones)
- Zoomed crop viewer (2× / 4× / 8× / fit) for small objects
- Live coordinate readout, synchronized selection across canvas, object list and
  inspector
- Label badges are drawn as a view overlay and pushed apart when boxes sit
  close together, so labels never stack on each other or smear while dragging

### Metadata editing
- Inspector form generated from the active schema, with the right widget per
  type (combo, checkbox, spin box, text area, key/value table)
- Dedicated table editors for nested `object` fields — checklists and arbitrary
  named scores, with no fixed number of entries
- Raw JSON tab with syntax highlighting, line numbers, live validation and
  actionable parse errors
- Fields present in the data but absent from the schema render in their own
  section and can be adopted into the schema with one click

### Quality
- Undo/redo across every mutation, with sensible merging (a drag is one step, a
  typed sentence is one step)
- Autosave on an interval and before navigating away from a dirty image, always
  to a separate file — imported source JSON is never overwritten without consent
- Validation engine covering missing/broken files, malformed and out-of-bounds
  boxes, duplicate objects, required fields, invalid enum values and more;
  double-click an issue to jump to it
- Statistics dashboard with distributions, numeric summaries and duplicate
  detection (SHA-256, plus optional perceptual hashing)
- Review workflow: Unreviewed → AI Suggested → Human Edited → Reviewed →
  Approved / Rejected

### Model integration
- Multiple configured servers, switchable from the toolbar
- Capability detection that distinguishes **vision + text** from **text-only**
  and refuses to send image payloads to an endpoint that cannot accept them
- Clear `IMAGE + TEXT ANALYSIS` vs `TEXT-ONLY ANALYSIS` labelling so a text-only
  model is never mistaken for one that looked at the picture
- Per-field suggestion diff with Apply Selected / Apply All / Reject
- Batch analysis with configurable concurrency (default 1, for local servers)
- Editable prompt templates with `{{variable}}` substitution
- AI processing history (no base64 payloads stored)

---

## Installation

Python **3.11 or newer** is required.

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

For development (adds pytest and coverage):

```bash
pip install -r requirements-dev.txt
```

---

## Running

```bash
python main.py
```

Open a project directly:

```bash
python main.py path/to/dataset_project.lfproj
```

A typical first session:

1. **File → New Project**
2. **File → Import…** and choose a folder of images
3. Adopt any unknown fields the importer discovers, or ignore them
4. Draw boxes with `B`, fill in fields on the right
5. **File → Save Project** (`Ctrl+S`)
6. **File → Export…** when the dataset is ready

---

## Dataset format

### Project file

Projects are single JSON documents with a `.lfproj` extension holding the
schema, image references, annotations, model presets, prompt templates, UI
layout and export configuration.

Image **paths** are stored, never pixels. Paths under the project folder are
saved relative to it so a project folder can be moved or shared.

API keys are **never** written into the project file. They live in the local
per-user settings store, keyed by server id.

### Annotation record

One annotated object serialises to a flat JSON object:

```json
{
  "bbox": [100, 250, 400, 600],
  "label": "ObjectTypeA",
  "authenticity": "Synthetic",
  "real_score": 0,
  "decoy_score": 2,
  "checklist_reasoning": {
    "q1_feature_a": 0,
    "q2_feature_b": 0,
    "q3_feature_c": 0,
    "q4_feature_d": 1,
    "q5_feature_e": 1,
    "q6_feature_f": 0
  },
  "reasoning": "Explanation..."
}
```

Every key except `bbox`, `_metadata` and `_id` is a user field. Unknown keys are
preserved verbatim.

### Provenance block

When provenance export is enabled, records carry a reserved `_metadata` key:

```json
{
  "_metadata": {
    "created_by": "human",
    "last_modified_by": "ai_then_human",
    "ai_model": "qwen2.5-vl-7b-instruct",
    "reviewed": true,
    "created_at": "2026-01-04T09:12:33+00:00",
    "modified_at": "2026-01-04T10:41:02+00:00",
    "review_state": "approved",
    "id": "3f2b8c1d9e4a5061"
  }
}
```

`last_modified_by` is one of `human`, `ai`, `ai_then_human` or `import`.

---

## Import formats

| Layout | Description |
|---|---|
| Sidecar JSON | `image001.jpg` + `image001.json` in the same folder, or in a sibling `annotations/` folder |
| Bare array | A JSON file containing `[ {bbox, label, ...}, ... ]` for one image |
| Manifest (object) | `{"images": [{"file": "...", "annotations": [...]}, ...]}` |
| Manifest (array) | `[{"image": "...", "annotations": [...]}, ...]` |
| Filename map | `{"image001.jpg": [ {...} ], ...}` |
| JSONL | One per-image record per line |
| VLM conversation | `{"image": ..., "conversations": [...]}` — the assistant turn is parsed when it contains JSON |

Image references inside a manifest resolve relative to the manifest's folder,
then to an explicit base folder if you supply one. A referenced image that does
not exist is reported as an issue; the rest of the import still proceeds.

### Unknown fields

When an import contains fields the schema does not define, you are asked:

```
The imported dataset contains fields not currently in the schema.
Import them automatically?

  [ Import All ]   [ Select Fields ]   [ Ignore ]
```

Types are inferred (see [Dynamic schema](#dynamic-schema)) and can be corrected
before adopting. **Ignoring only skips the schema entry** — the values remain in
the data and are exported.

---

## Export formats

Choose an output folder, then one of:

### A. Images + individual JSON

```
output/
├── images/
│   ├── image001.jpg
│   └── image002.jpg
└── annotations/
    ├── image001.json
    └── image002.json
```

### B. Combined manifest

```
output/dataset.json
```

### C. JSON Lines

```
output/dataset.jsonl
```

### D. VLM conversation dataset

For instruction fine-tuning:

```json
{
  "image": "images/image001.jpg",
  "conversations": [
    {"from": "human", "value": "<image>\nAnalyze this image and return structured annotation."},
    {"from": "gpt", "value": "{\"objects\":[...]}"}
  ]
}
```

The instruction is a template supporting `{{filename}}`, `{{image_width}}`,
`{{image_height}}` and `{{schema}}`.

### Reproducibility manifest

With *Write manifest* enabled, exports also produce `dataset_manifest.json`
recording the export timestamp, application and schema versions, image and
annotation counts and the export configuration. No secrets are included.

### Export safety

- Every output filename is sanitized; the resolved destination is verified to be
  inside the chosen output folder before anything is written
- Colliding basenames from different source folders are disambiguated and
  reported
- A destination that resolves to a source image is refused
- Validation runs first when *Block on errors* is enabled

---

## Bounding box convention

Boxes are stored as:

```
[x1, y1, x2, y2]
```

- Coordinates are **pixels in the original image**, not normalized
- `x1, y1` is the top-left corner; `x2, y2` is the bottom-right
- The invariant `0 <= x1 < x2 <= width` and `0 <= y1 < y2 <= height` is enforced
  by clamping on edit and reported by the validator on import
- Inverted input is normalized on construction, so dragging a box "backwards"
  is fine
- **Zooming never changes stored coordinates.** The canvas scene *is* image
  pixel space; zoom is a view transform only

---

## Dynamic schema

Open with **Dataset → Schema Manager** (`Ctrl+Shift+M`).

A field is:

```json
{
  "name": "confidence",
  "type": "enum",
  "required": true,
  "options": ["High", "Medium", "Low", "Zero"],
  "default": "Medium",
  "description": "Annotator confidence in this record.",
  "show_in_badge": true
}
```

Supported types: `string`, `multiline_text`, `integer`, `float`, `boolean`,
`enum`, `list`, `object`, `bbox`.

### Editing fields from the inspector

You do not have to open the Schema Manager to change a field. In the inspector's
**Fields** section:

* **＋** adds a new field to the schema.
* The **gear** on any field row edits *that field* — rename it, change its type,
  change how it is drawn, edit its choices, or delete it.
* The **✕** on a field row clears *this object's value*. It never touches the
  schema. (Those two are deliberately separate controls.)

Renaming migrates existing data rather than orphaning it, deleting shows how
many annotations would be affected first, and every schema edit is a single
`Ctrl+Z` step.

### How a field is drawn

Presentation is separate from type, so the same stored value can be shown
whichever way reads best. Set it per field under **Shown as**:

| Type | Available styles |
|---|---|
| `enum` | Drop-down · **Radio buttons** · Segmented buttons |
| `boolean` | Check box · Yes / No buttons |
| `string` | Single-line · Multi-line |
| `integer` / `float` | Number box · Slider (when both bounds are set) |
| `list` | Tag chips · Comma-separated |
| `object` | Key / value table · **Sub-fields** |

Changing the style never changes the stored data.

![Field widget styles](docs/screenshots/field-widgets.png)

### Setting values before you draw

With no object selected, the inspector's first tab becomes **Defaults**. Fields
set there are applied to every box you draw from then on, so a run of similar
objects is one drag each instead of a drag plus a form to fill in.

* Fields you set are marked **preset**; the **✕** beside one stops pre-setting
  it and falls back to the schema's own default.
* **Copy from selected** takes the values off the object you have selected —
  the fastest way to keep going with the same metadata.
* **Clear all** returns everything to the schema defaults.

Nothing here touches objects that already exist, and the presets are saved with
the project.

![New object defaults](docs/screenshots/new-object-defaults.png)

### Sub-fields

An `object` field can either stay a free-form key/value table — right for
arbitrary score sets, where the annotator invents the keys — or be given a
**fixed set of named sub-fields**, each with its own type and widget. A
checklist can then mix a Yes/No toggle, a choice and a free-text note:

```json
{
  "name": "inspection",
  "type": "object",
  "widget": "sub_fields",
  "children": [
    {"name": "edges_ok",  "type": "boolean", "widget": "toggle_buttons"},
    {"name": "lighting",  "type": "enum", "options": ["Even", "Harsh"], "widget": "segmented"},
    {"name": "note",      "type": "string"}
  ]
}
```

Keys present in the data but not declared as sub-fields are still preserved and
exported, the same as at the top level.

![Field editor](docs/screenshots/field-editor.png)

### Inference rules

| Observed value | Inferred type |
|---|---|
| `"ObjectTypeA"` repeated across a small set | `enum` (options collected) |
| `"a long paragraph…"` (>120 chars or contains newlines) | `multiline_text` |
| A field named `reasoning`, `analysis`, `notes`, `description`, … | text, never `enum` |
| `2` | `integer` |
| `0.82` | `float` |
| `true` | `boolean` |
| `[x1, y1, x2, y2]` under a `bbox`-like name | `bbox` |
| `{...}` | `object` (value type inferred from the leaves) |
| `[...]` | `list` |

### Destructive changes

Deleting or retyping a field shows how many annotations and images would be
affected, with sample values, before you confirm. Renames migrate data instead
of dropping it, and the whole schema edit is a single undo step.

---

## Local llama.cpp setup

Start a server with an OpenAI-compatible API. For a **vision** model you must
pass the multimodal projector:

```bash
llama-server \
  -m models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf \
  --mmproj models/mmproj-Qwen2.5-VL-7B-f16.gguf \
  --host 0.0.0.0 --port 8080 -c 8192
```

For a text-only model, drop `--mmproj`. The application will detect that vision
is unavailable and offer the text-only assistance actions instead.

Verify by hand:

```bash
curl http://localhost:8080/v1/models
```

---

## Model configuration

**Model → Model Servers…**

```
Name:         Local Qwen
Base URL:     http://192.168.130.162:8080
API Type:     OpenAI-Compatible llama.cpp
API Key:      (optional)
Timeout:      120 seconds
Temperature:  0.2
Max Tokens:   2048
```

The base URL is normalized to the OpenAI-compatible root, so
`http://192.168.130.162:8080` becomes `http://192.168.130.162:8080/v1` — and an
address that already ends in `/v1` is left alone rather than doubled. A pasted
endpoint path such as `/v1/chat/completions` is trimmed back.

### Test Connection

```
✓ Server reachable
✓ OpenAI-compatible endpoint detected
✓ Model discovered            qwen2.5-vl-7b-instruct
✓ Text request successful     412 ms
✕ Vision request supported    server rejected image content: no mmproj loaded
```

Vision detection uses server metadata where available, then a real probe with a
tiny generated PNG. An inconclusive probe reports `?` rather than guessing —
the application will not send image payloads to an endpoint that has not
demonstrably accepted one.

### Text-only assistance

When vision is unavailable, these still work on existing metadata:

Improve Analysis · Normalize JSON · Check Consistency · Suggest Metadata ·
Rewrite Description · Validate Reasoning · Summarize Annotation

The panel and every resulting diff are labelled **TEXT-ONLY ANALYSIS**, and the
prompts do not claim the model inspected the image.

---

## Keyboard shortcuts

All of these are editable under **Settings → Keyboard**.

| Action | Default |
|---|---|
| New / Open / Save / Save As | `Ctrl+N` / `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` |
| Import / Export | `Ctrl+I` / `Ctrl+E` |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Shift+Z` |
| Previous / Next image | `←` / `→`, or `A` / `D` |
| Select / Draw box / Pan tool | `V` / `B` / `H` |
| Delete selected box | `Delete` |
| Duplicate / Copy / Paste | `Ctrl+D` / `Ctrl+C` / `Ctrl+V` |
| Fit image / Actual size | `F` / `Ctrl+1` |
| Zoom in / out | `Ctrl++` / `Ctrl+-` |
| Pan | Hold `Space` and drag, or middle-drag |
| Approve / Needs review / Reject | `1` / `2` / `3` |
| Find | `Ctrl+F` |
| AI analyze | `Ctrl+R` |
| Validate | `Ctrl+Shift+V` |
| Schema Manager | `Ctrl+Shift+M` |
| Settings | `Ctrl+,` |

---

## Data safety

- Closing with unsaved changes prompts **Save / Discard / Cancel**
- Deleting an annotation confirms first (and is undoable regardless)
- Autosave writes to `<project>.autosave`, never to the project file itself, and
  never to imported source JSON
- A newer autosave found on open offers recovery
- Saving a project first writes a `.lfproj.bak` copy of the previous version
- Exports write atomically (temp file plus rename), so an interrupted export
  cannot truncate an existing file
- Model output is parsed and validated with Pydantic and is never executed
- API keys are excluded from project files, exports and logs; log output also
  strips base64 image payloads

---

## Troubleshooting

**The application will not start.**
Check that the virtual environment is active and dependencies are installed.
`python main.py` prints a specific message naming any missing package.

**"Connection refused" when testing a model server.**
Nothing is listening at that address. Confirm `llama-server` is running and that
the host and port match. From another machine the server must bind
`--host 0.0.0.0`, and the port must be open in the firewall.

**Vision shows `✕` for a model that should support images.**
The server was started without `--mmproj`, so it cannot accept image content.
Restart it with the projector file. If your server reports capabilities
unusually, override detection with *Force vision capability* in the server
editor.

**Vision shows `?`.**
The probe was inconclusive (usually a timeout). The application will not assume
support. Re-run Test Connection, or set the override.

**Images show as broken in the browser.**
The file moved, was deleted, or is not a decodable image. Run
**Dataset → Validate** to list every affected record.

**Thumbnails are slow on a very large dataset.**
Thumbnails are generated in the background and cached. The first pass over a
large folder takes a while; afterwards it is fast. Reduce thumbnail size or
raise the cache limit in Settings → Dataset.

**Model returns text that is not valid JSON.**
The response parser tolerates code fences, prose preambles and trailing
commentary. If parsing still fails the raw response is shown in the diff
dialog's raw tab. Lower the temperature, or use a prompt template that states
the JSON requirement more firmly.

**Where are the logs?**
**Help → Open Log Folder**, or `%LOCALAPPDATA%\LabelForge\logs\app.log` on
Windows.

---

## Development structure

```
VLM_TTool/
├── main.py                     entry point
├── requirements.txt
├── pyproject.toml
├── app/
│   ├── application.py          QApplication, theming, crash hook
│   ├── constants.py            enums and defaults (no Qt, no third-party)
│   ├── settings.py             QSettings wrapper, shortcuts, recent projects
│   ├── models/                 Pydantic models (no Qt)
│   │   ├── annotation.py       BBox, Provenance, Annotation
│   │   ├── dataset.py          ImageRecord, Dataset, DatasetStatistics
│   │   ├── schema.py           FieldDefinition, DatasetSchema, inference
│   │   ├── model_config.py     server config, capabilities, prompts
│   │   └── project.py          Project, ExportConfig, UIState
│   ├── services/               business logic (QtCore only)
│   │   ├── dataset_service.py  the central state hub
│   │   ├── commands.py         QUndoCommand subclasses
│   │   ├── project_service.py  .lfproj load/save, autosave, key storage
│   │   ├── import_service.py   scanning, pairing, manifests
│   │   ├── export_service.py   the four export formats
│   │   ├── validation_service.py
│   │   ├── statistics_service.py
│   │   ├── image_service.py    pixmap and thumbnail caches
│   │   ├── autosave_service.py
│   │   └── model_service.py    async inference bridge
│   ├── integrations/           inference providers (no Qt)
│   │   ├── base.py             InferenceProvider ABC
│   │   └── llama_cpp/
│   │       ├── client.py
│   │       ├── capability_detector.py
│   │       ├── request_builder.py
│   │       └── response_parser.py
│   ├── ui/
│   │   ├── main_window.py      assembly, menus, shortcuts, status bar
│   │   ├── theme.py            design tokens and the global stylesheet
│   │   ├── branding.py         logo, window icon, taskbar identity
│   │   ├── icons.py            runtime-drawn vector icons
│   │   ├── widgets/            canvas, field editors, JSON editor, toasts…
│   │   ├── panels/             browser, canvas panel, inspector, AI, validation
│   │   └── dialogs/            schema, import, export, models, prompts, settings…
│   └── utils/                  paths, JSON, images, logging
├── tests/
└── resources/
```

### Layering

```
utils        → constants only
models       → constants, utils            (no Qt)
integrations → models, utils               (no Qt)
services     → models, utils, integrations (QtCore/QtGui only)
ui           → everything
```

`ui` is never imported by a lower layer. Services communicate upward with Qt
signals, which is what keeps the business logic unit-testable without a display.

The full interface contract is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Testing

```bash
pytest
```

With coverage:

```bash
pytest --cov=app --cov-report=term-missing
```

The suite runs headless (`QT_QPA_PLATFORM=offscreen`) and covers bounding-box
coordinate rules, JSON parsing and diffing, schema validation and inference,
image/annotation pairing, export formatting, project serialisation round-trips,
model-response parsing, and undo/redo behaviour through the dataset service.

---

## Packaging

The project is structured for PyInstaller. Resources are located through
`app.utils.paths.resource_path()`, which honours `sys._MEIPASS`, and icons are
drawn at runtime rather than loaded from files, so there are no binary assets to
bundle.

```bash
pip install pyinstaller

pyinstaller --noconfirm --windowed --name "LabelForge AI" ^
  --icon resources/logo.ico ^
  --add-data "resources;resources" ^
  main.py
```

`--icon` takes the multi-size `resources/logo.ico`; `--add-data` keeps
`logo.png` available at runtime for the window icon and the About box. Both are
regenerated from the same source — see `resources/README.md`.

Note that `--windowed` builds have no console: logging falls back to the
rotating file handler, which continues to work.

---

## License

Specify a license before distributing.
