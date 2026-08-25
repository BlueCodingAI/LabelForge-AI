# Architecture & Module Contracts

This document is the binding interface specification for the codebase. Every
module listed here must expose exactly the names given, because other modules
import them by name.

## Layering rule

```
app/utils      -> no app imports except app.constants
app/models     -> app.constants, app.utils           (NO Qt)
app/services   -> app.models, app.utils, app.integrations, PyQt6.QtCore/QtGui only
app/integrations -> app.models, app.utils            (NO Qt)
app/ui         -> everything                         (Qt freely)
```

`app/ui` is never imported by `app/services`, `app/models` or
`app/integrations`. Services communicate upward with Qt signals only.

## Already implemented (do not rewrite; import and use)

### `app/constants.py`
Enums: `FieldType`, `ReviewState`, `AuthorKind`, `ImageStatus`, `BrowserFilter`,
`Severity`, `ExportFormat`, `WorkspaceMode`, `AnalysisMode`, `PromptKind`,
`ApiType`, `CapabilityState`, `ThemeMode`, `CanvasTool`, `WidgetStyle`
(with `.label`, `.hint`, `.for_type(field_type)`).
Constants: `APP_NAME`, `APP_VERSION`, `SUPPORTED_IMAGE_EXTENSIONS`, `BBOX_KEY`,
`METADATA_KEY`, `ANNOTATION_ID_KEY`, `RESERVED_ANNOTATION_KEYS`, `BBOX_PALETTE`,
`THUMBNAIL_SIZE`, `ZOOM_MIN/MAX/STEP`, `MIN_BBOX_SIZE`, `BBOX_HANDLE_SIZE`,
`DEFAULT_*` timeouts/intervals, `MAX_UNDO_STEPS`, `LOG_*`.

### `app/models/annotation.py`
- `BBox(x1,y1,x2,y2)` — auto-normalising. `.from_sequence(list)`,
  `.from_xywh()`, `.to_list(as_int=False)`, `.to_xywh()`, `.width`, `.height`,
  `.area`, `.center`, `.is_degenerate()`, `.is_within(w,h)`, `.clamped(w,h)`,
  `.translated(dx,dy)`, `.iou(other)`, `.contains_point(x,y)`, `.rounded()`.
- `Provenance` — `created_by`, `last_modified_by`, `ai_model`, `reviewed`,
  `created_at`, `modified_at`; `.mark_human_edit()`, `.mark_ai_edit(model)`,
  `.is_ai_touched`, `.for_ai(model)`, `.for_import()`.
- `Annotation` — `id`, `bbox`, `fields: dict`, `provenance`, `review_state`,
  `invalid_bbox_raw`. Methods: `.get_field(path, default)` /
  `.set_field(path, value)` / `.remove_field(path)` / `.has_field(path)`
  (all support `dotted.paths`), `.iter_field_paths()`, `.display_label()`,
  `.summary_chips(names)`, `.to_record(include_metadata=, bbox_as_int=)`,
  `Annotation.from_record(dict)`, `.duplicated()`.
- `utc_now()`, `new_id()`.

**Import rule:** `from_record` keeps every non-reserved key verbatim in
`fields`. A malformed `bbox` lands in `invalid_bbox_raw` and is written back on
export. Never drop data.

### `app/models/schema.py`
- `FieldDefinition` — `name`, `type: FieldType`, `required`, `options: list[str]`,
  `default`, `description`, `show_in_badge`, `minimum`, `maximum`,
  `value_type: FieldType|None`, `children: list[FieldDefinition]`,
  `widget: WidgetStyle`, `collapsed`. Methods: `.default_value()`,
  `.coerce(value)`, `.issues_for(value) -> list[str]`, `.json_type_hint()`,
  `.resolved_widget() -> WidgetStyle`, `.child(name)`, `.has_sub_fields`.

  `widget` is presentation only and never affects the stored value;
  `resolved_widget()` turns `AUTO` into a concrete style and ignores a style
  that does not apply to the type (so an old project file cannot produce a
  broken form). `children` gives an `object` field a fixed shape; an empty list
  keeps the free-form key/value table.
- `DatasetSchema` — `version`, `name`, `fields`, `label_field`, `image_fields`.
  Methods: `.get(name)`, `.index_of(name)`, `.has(name)`, `.field_names`,
  `.badge_fields()`, `.enum_options(name)`, `.add_field(f, index=None)`,
  `.remove_field(name)`, `.rename_field(old,new)`, `.replace_field(name,f)`,
  `.move_field(name,index)`, `.build_default_fields()`,
  `.unknown_field_names(keys)`, `.describe_for_prompt()`, `.to_json_schema()`,
  `.response_json_schema()`.
- `SchemaChangeImpact`, `infer_field_type(values, key='')`,
  `infer_schema_from_records(records)`, `default_schema()`,
  `is_valid_field_name(name)`.

### `app/models/dataset.py`
- `ImageRecord` — `id`, `file_path: Path`, `width`, `height`, `annotations`,
  `metadata: dict`, `tags: list[str]`, `review_state`,
  `source_annotation_path`, `dirty`, `validated`, `error_count`,
  `warning_count`, `sha256`, `perceptual_hashes: dict`, `load_error`,
  `modified_at`. Methods: `.file_name`, `.stem`, `.exists`, `.has_dimensions`,
  `.dimension_text`, `.annotation_count`, `.is_annotated`,
  `.find_annotation(id)`, `.annotation_index(id)`, `.add_annotation(a, index)`,
  `.remove_annotation(id)`, `.touch()`, `.is_ai_generated`, `.is_human_edited`,
  `.needs_review`, `.status() -> ImageStatus`, `.matches_filter(f)`,
  `.matches_search(q)`, `.to_annotation_records()`,
  `.load_annotation_records(records) -> list[str]`.
- `Dataset` — `images: list[ImageRecord]`; `len()`, iteration, `.at(i)`,
  `.by_id(id)`, `.index_of(id)`, `.by_path(p)`, `.contains_path(p)`, `.add()`,
  `.extend()`, `.remove(id)`, `.clear()`, `.sort_by_name()`, `.dirty_images`,
  `.has_unsaved_changes`, `.total_annotations`, `.mark_all_clean()`,
  `.filtered(filter, query)`, `.all_tags()`.
- `DatasetStatistics` — see file for fields.

### `app/models/model_config.py`
- `normalize_base_url(raw)` — appends `/v1` exactly once.
- `server_root_url(base)` — scheme://host:port without the version path.
- `ModelServerConfig` — `id`, `name`, `base_url`, `api_type`, `api_key`,
  `model_id`, `timeout_seconds`, `temperature`, `max_tokens`, `is_default`,
  `force_vision: bool|None`, `extra_body: dict`, `verify_tls`.
  `.root_url`, `.endpoint(path)`, `.native_endpoint(path)`, `.auth_headers()`,
  `.redacted()`, `.describe()`.
- `ModelCapabilities` — `connected`, `model_name`, `available_models`,
  `text/vision/json_schema_support: CapabilityState`, `context_length`,
  `server_kind`, `detail`, `error`, `probed_at`; `.supports_vision`,
  `.analysis_mode`, `.summary_line()`, `.disconnected(err)`.
- `ConnectionTestStep(name, ok, detail, skipped)` with `.render()`;
  `ConnectionTestReport(server_name, base_url, steps, capabilities,
  duration_seconds)` with `.succeeded`, `.render()`.
- `PromptTemplate` — `id`, `kind`, `name`, `system_prompt`, `user_prompt`,
  `requires_vision`, `expects_json`; `.render(vars) -> (system, user)`,
  `.used_variables()`, `.unknown_variables()`.
- `PromptLibrary` — `.for_kind(k)`, `.by_id(i)`, `.upsert(t)`, `.remove(i)`.
- `AIHistoryEntry`, `default_prompt_library()`, `example_model_config()`,
  `TEMPLATE_VARIABLES`.

### `app/models/project.py`
- `Project` — `format_version`, `id`, `name`, `created_at`, `modified_at`,
  `file_path: Path|None` (excluded from dump), `schema_def: DatasetSchema`,
  `dataset: Dataset`, `source_folders`, `export_config: ExportConfig`,
  `ui_state: UIState`, `model_servers`, `prompts`, `ai_history`,
  `autosave_enabled`, `autosave_interval_seconds`, `batch_concurrency`,
  `description`, `allow_source_overwrite`, `dirty` (excluded).
  Methods: `.is_saved`, `.display_name`, `.project_dir`,
  `.has_unsaved_changes`, `.touch()`, `.mark_saved()`, `.default_model()`,
  `.model_by_id(id)`, `.active_model()`, `.upsert_model(c)`,
  `.remove_model(id)`, `.record_ai_history(e)`, `.clear_ai_history()`,
  `.resolve_relative(p)`, `.relativize(p)`, `.add_source_folder(p, recursive)`.
- `ExportConfig`, `UIState`, `SourceFolder`, `DEFAULT_CONVERSATION_INSTRUCTION`.

### `app/utils/*`
- `paths`: `app_root()`, `resource_path(*parts)`, `styles_dir()`, `icons_dir()`,
  `user_data_dir()`, `logs_dir()`, `cache_dir()`, `ensure_dir(p)`,
  `is_image_file(p)`, `iter_image_files(folder, recursive=)`,
  `natural_sort_key(s)`, `safe_long_path(p)`, `normalise_key(p)`,
  `same_path(a,b)`, `is_within(child,parent)`, `sanitize_filename(n)`,
  `unique_path(p, taken=())`, `relative_or_absolute(p, base)`, `human_size(n)`.
- `json_utils`: `JsonError`, `read_json(p)`, `read_json_safe(p) -> (data,err)`,
  `read_jsonl(p) -> Iterator[(lineno, value, err)]`,
  `write_json_atomic(p, data, indent=2)`, `write_jsonl_atomic(p, rows) -> int`,
  `dumps(v, indent=2)`, `to_jsonable(v)`, `extract_json_object(text)`,
  `deep_equal(a,b)`, `FieldDiff(path,current,suggested,status)`,
  `diff_records(cur, sug, include_unchanged=False)`, `deep_merge(a,b)`,
  `flatten(data)`, `describe_json_error(exc)`.
- `image_utils`: `ImageInfo(path,width,height,format,mode,size_bytes,error)`
  with `.ok`/`.megapixels`; `ImageAdjustments(brightness, contrast, sharpness,
  grayscale, max_preview_edge)` with `.is_identity`/`.reset()`;
  `probe_image(p) -> ImageInfo` (never raises), `load_image(p, mode='RGB')`,
  `load_thumbnail(p, size) -> Image|None`, `apply_adjustments(img, adj)`,
  `encode_image_data_uri(p, max_edge=, quality=, crop=) -> (uri, bytes)`,
  `encode_pil_data_uri(img, ...)`, `sha256_file(p)`, `average_hash(p)`,
  `difference_hash(p)`, `hamming_distance(a,b)`, `pil_to_qimage_args(img)`.
- `logging`: `configure_logging(level=, console=, log_dir=)`,
  `get_logger(name)`, `log_file_path()`, `redact(text)`, `RedactingFilter`,
  `log_exception(logger, msg, exc, **ctx)`.

### `app/services/commands.py`
`CommandHost` protocol, `SetFieldCommand`, `SetBBoxCommand`,
`AddAnnotationCommand`, `RemoveAnnotationCommand`, `ReplaceAnnotationsCommand`,
`SetReviewStateCommand`, `SetImageMetadataCommand`, `SetSchemaCommand`,
`ApplySuggestionCommand`, `CommandIds`.

### `app/services/dataset_service.py` — **the central hub**

`DatasetService(QObject)`.

Signals (exact names — the whole UI binds to these):
```python
projectChanged = pyqtSignal(object)            # Project
datasetChanged = pyqtSignal()                  # images added/removed
schemaChanged  = pyqtSignal(object)            # DatasetSchema
currentImageChanged = pyqtSignal(object, int)  # ImageRecord|None, index
imageUpdated   = pyqtSignal(str)               # image_id
annotationsChanged = pyqtSignal(str)           # image_id
annotationUpdated  = pyqtSignal(str, str)      # image_id, annotation_id
selectionChanged   = pyqtSignal(object)        # annotation_id | None
dirtyStateChanged  = pyqtSignal(bool)
newAnnotationDefaultsChanged = pyqtSignal(object)  # dict[str, Any]
statusMessage      = pyqtSignal(str, str)      # message, Severity.value
```

Properties: `.project`, `.dataset`, `.schema`, `.undo_stack`,
`.current_index`, `.current_image`, `.image_count`, `.selected_annotation_id`,
`.selected_annotation`, `.has_unsaved_changes`, `.clipboard_size`.

Methods: `.set_project(p)`, `.set_current_index(i, force=False)`,
`.set_current_image_id(id)`, `.next_image(visible_ids=None)`,
`.previous_image(visible_ids=None)`, `.first_image()`, `.last_image()`,
`.visible_images(filter, query)`, `.select_annotation(id|None)`,
`.select_annotation_index(i)`, `.add_images(records)`, `.remove_image(id)`,
`.clear_dataset()`, `.create_annotation(bbox, image_id=, fields=, select=)`,
`.delete_annotation(id, image_id=)`, `.duplicate_annotation(id, image_id=)`,
`.set_field(ann_id, path, value, image_id=, mergeable=True)`,
`.remove_field(ann_id, path, image_id=)`,
`.set_bbox(ann_id, bbox, image_id=, mergeable=False)`,
`.replace_annotations(anns, image_id=, text=)`,
`.apply_suggestion(ann_id, updates, image_id=, bbox=, apply_bbox=, model_name=)`,
`.copy_annotations(ids)`, `.paste_annotations(image_id=)`,
`.set_review_state(state, image_id=, cascade=True)`,
`.set_annotation_review_state(ann_id, state, image_id=)`,
`.set_image_metadata(path, value, image_id=)`, `.set_image_tags(tags, image_id=)`,
`.apply_schema(schema, field_migrations=, removed_fields=)`,
`.new_annotation_defaults`, `.set_new_annotation_default(path, value)`,
`.clear_new_annotation_defaults()`, `.adopt_defaults_from(annotation_id)`,
`.build_new_annotation_fields()`,
`.schema_change_impact(field, operation)`, `.add_schema_fields(fields)`,
`.mark_saved()`, `.emit_status(msg, severity)`.

**UI panels never mutate models directly. They call these methods.**

### `app/ui/theme.py`
`DesignTokens` (frozen dataclass of colour/metric tokens), `DARK_TOKENS`,
`LIGHT_TOKENS`, `ThemeManager` (`.tokens`, `.mode`, `.set_mode(m)`,
`.set_scale(s)`, `.toggle_mode()`, `.ui_font(size, bold=)`, `.mono_font(size)`,
`.apply(app)`, `.build_stylesheet()`, `.build_palette()`, signal
`themeChanged(DesignTokens)`), `label_color(label) -> hex`,
`severity_color(sev, tokens)`, `mix(a,b,ratio)`, `with_alpha(color, alpha)`.

**Widgets must not hard-code colours.** Use `objectName`/dynamic properties that
the global sheet already styles (`card="true"`, `variant="primary"`,
`badge="true" tone="success|warning|danger|info|ai|neutral"`, `role="heading|
subheading|caption|muted|sectionTitle"`, `#SearchField`, `#PanelHeader`,
`#Toast`, `#JsonEditor`, `#StatCard`, `#DropOverlay`, `#ModelIndicator`,
`#StatusChip`, `#ProvenanceBanner`), or read `theme.tokens` for custom painting.

---

## Modules to implement

Contracts for these are given in each agent's task. Summary of ownership:

| Module | Purpose |
|---|---|
| `app/settings.py` | QSettings wrapper: app-level preferences, recent projects, shortcuts |
| `app/services/project_service.py` | `.lfproj` load/save, recent list, migration |
| `app/services/import_service.py` | image/folder/dataset import, JSON pairing, unknown-field discovery |
| `app/services/export_service.py` | four export formats + manifest + preview |
| `app/services/validation_service.py` | issue detection, `ValidationIssue`, `ValidationReport` |
| `app/services/statistics_service.py` | `DatasetStatistics` computation, duplicate detection |
| `app/services/image_service.py` | pixmap + thumbnail cache, background thumbnail workers |
| `app/services/autosave_service.py` | interval timer, save-on-navigate |
| `app/integrations/base.py` | `InferenceProvider` ABC |
| `app/integrations/llama_cpp/*` | client, capability detector, request builder, response parser |
| `app/services/model_service.py` | Qt-threaded async inference, cancellation, batch queue |
| `app/ui/widgets/*` | reusable widgets |
| `app/ui/panels/*` | browser, canvas, inspector, AI, validation, statistics |
| `app/ui/dialogs/*` | settings, schema manager, import, export, model manager, prompt manager, diff, crash |
| `app/ui/main_window.py` | assembly, menus, toolbar, shortcuts, status bar |
| `app/application.py` | QApplication subclass, service wiring, exception hook |
| `main.py` | entry point |

## Conventions

- Type hints on every public function. `from __future__ import annotations` at
  the top of every module.
- Docstrings on classes and non-obvious functions; explain *why*, not *what*.
- Never block the GUI thread: no HTTP, no full-image decode, no directory walk
  on the main thread.
- Never raise out of a slot; log and surface a toast instead.
- Never write to a source image or a source JSON without explicit consent
  (`Project.allow_source_overwrite`).
- Never log API keys or base64 payloads (the logging filter strips them, but do
  not rely on it).
