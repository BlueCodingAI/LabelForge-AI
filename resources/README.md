Runtime-generated assets
========================

This application deliberately ships no binary UI assets.

* Icons are drawn at runtime from vector path data in `app/ui/icons.py`, so
  they stay crisp at any DPI and recolour themselves with the theme.
* The stylesheet is composed from design tokens in `app/ui/theme.py`.

This directory exists as the location `app.utils.paths.resource_path()`
resolves to, and is where any future bundled asset (a splash image, a licence
file, a custom font) should live so that PyInstaller picks it up via
`--add-data "resources;resources"`.
