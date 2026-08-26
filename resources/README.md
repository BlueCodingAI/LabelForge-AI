Resources
=========

`resource_path()` in `app/utils/paths.py` resolves to this directory, and
honours PyInstaller's `sys._MEIPASS` so a packaged build finds the same files.

Contents
--------

* **`logo.png`** — the application logo. The single bitmap the app ships. It
  backs the window icon, the taskbar icon and the About box, loaded and cached
  by `app/ui/branding.py`. Replacing this file is all that is needed to
  rebrand: nothing hard-codes the artwork.

* **`logo.ico`** — a multi-size Windows icon (16/20/24/32/40/48/64/128/256)
  generated from `logo.png`, used by PyInstaller's `--icon`. Regenerate it
  after changing the logo:

  ```bash
  python -c "from PIL import Image; im=Image.open('resources/logo.png').convert('RGBA'); im.save('resources/logo.ico', sizes=[(s,s) for s in (16,20,24,32,40,48,64,128,256)])"
  ```

Everything else is drawn
------------------------

The application ships no other binary UI assets:

* Icons are drawn at runtime from vector path data in `app/ui/icons.py`, so
  they stay crisp at any DPI and recolour themselves with the theme.
* The stylesheet is composed from design tokens in `app/ui/theme.py`.

`icons/` and `styles/` are kept as the conventional locations for any future
bundled asset. Git does not track empty directories, so they may be absent in a
fresh clone; nothing reads from them.
