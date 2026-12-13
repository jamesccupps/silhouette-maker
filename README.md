# Silhouette Maker

[![Tests](https://github.com/jamesccupps/silhouette-maker/actions/workflows/tests.yml/badge.svg)](https://github.com/jamesccupps/silhouette-maker/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/jamesccupps/silhouette-maker?label=release)](https://github.com/jamesccupps/silhouette-maker/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Turn side-on photos into silhouette cut files for a Cricut, entirely on your
own computer. Made for a daycare ornament project: photograph each child in
profile, cut the silhouette from black vinyl or paper, put it on a wooden
ornament.

**[⬇ Download for Windows](https://github.com/jamesccupps/silhouette-maker/releases/latest/download/Silhouette-Maker.zip)**
(Windows 10 or 11; nothing else to install) · [All releases](https://github.com/jamesccupps/silhouette-maker/releases) ·
[Website](https://jamesccupps.github.io/silhouette-maker/)

![The editor: photo, cut line, neckline and ornament preview](docs/editor.png)

![The gallery: one card per child](docs/gallery.png)

| Print at real size | 3D printing |
| --- | --- |
| ![The print preview: each page as it will print, with a 2 inch bar to check the scale](docs/print.png) | ![The 3D printing section: a picture of the model, thickness, hanging hole and the STL downloads](docs/3d-printing.png) |

*The pictures use the drawn sample portraits in `samples/`, not real people.*

## Photos never leave the computer

- The cut-out is done by a model running on your PC. Nothing is uploaded.
- The app is a page served from `127.0.0.1` and refuses requests from any other
  computer or web site.
- The only download is the cut-out model itself, fetched once on first use
  (about 170 MB for *Fast*, about 1 GB for *Best*). After that it works offline.
- When it starts, the app asks GitHub one thing: the number of the newest
  version. If yours is older, a note appears; nothing is installed by itself. The question carries nothing about you, your photos or
  the names. **Help** has a switch that turns it off, and then the app asks
  nothing at all.
- Working copies of the photos are ordinary files in the `data` folder next to
  the app. **Delete** in the app removes them.

## What it does

- **Automatic cut-out** of each photo, stood upright if it was taken sideways
  or upside down. JPEG, PNG, WebP and iPhone HEIC photos all work.
- **Touch-up**: Add and Erase brushes with undo and zoom; a Smooth brush that
  evens out bumpy hair without touching the face; turn and straighten;
  a grid to line things up.
- **Neckline**: three dots shape the bottom of the bust.
- **Made for cutting**: smoothing, and a "thinnest detail kept" setting in
  millimetres at the finished size, so hair wisps too thin to cut and weed are
  dropped.
- **Sized in inches**, with an exact preview on your ornament: circle, oval,
  square, rectangle, hexagon, heart or star, in the colours you are using.
- **Gallery**: search, mark finished, and download one SVG per child, a zip of
  all, or everyone packed onto mat-sized sheets.
- **Files for Cricut Design Space**: SVG at true size, optionally with a box or
  the ornament's shape as its own layer, and PNG.
- **Lettering**: the child's name and a second line such as the year, straight
  under the silhouette or curved along the edge. Long names wrap and shrink to
  stay on the ornament.
- **Print at real size**: a print preview shows the pages exactly as they will
  come out, on the ornament or the silhouette alone, solid or as an outline, on
  Letter or A4. Print it, or save it as a PDF.
- **3D printing**: the whole ornament (with the silhouette and lettering
  standing up from it, and a hole or loop for the ribbon) or the silhouette
  alone, as STL files in millimetres.
- **Privacy tools**: delete the original photos once you are done and keep only
  the silhouettes; back up and restore everything as one file.

## Install (Windows)

You need Windows 10 or 11 and an internet connection for the first run.
Nothing else has to be installed first.

1. [Download Silhouette-Maker.zip](https://github.com/jamesccupps/silhouette-maker/releases/latest/download/Silhouette-Maker.zip).
2. Right-click the zip, choose **Extract All…**, and put the folder somewhere
   it can stay, such as Documents. (The app does not run from inside the zip.)
3. Open the folder and double-click **Start Silhouette Maker.bat**.
   - Windows may show a blue box, "Windows protected your PC", because the
     file came from the internet. Click **More info**, then **Run anyway**.
   - A black window opens and sets the app up. The first time this takes a
     few minutes (on a PC with an NVIDIA graphics card, longer: see below).
     Lines of text scroll by while it works.
   - When it is done, the app's page opens in your browser.
4. To stop the app, close the black window. To start it again, double-click
   **Start Silhouette Maker.bat**; from the second time on it starts at once.

Double-click **Add desktop shortcut.bat** once to get a Silhouette Maker icon on
your Desktop.

### About Python

The app is written in Python, and setup takes care of it:

- If the PC has Python 3.10, 3.11, 3.12, 3.13 or 3.14, setup uses it.
- If it has none of those, setup downloads Python 3.13 for the app alone
  (about 15 MB) into a `.python` folder inside the app's folder. Nothing is
  installed on the PC, no other Python is changed, and deleting the app's
  folder removes it. It comes from nuget.org, where the Python Software
  Foundation publishes it, and setup checks the Foundation's signature before
  using it.
- Python 3.15, the one python.org offers first today, does not work yet: one
  part the app uses (onnxruntime) has no build for it. Having 3.15 on the PC
  is fine; setup just does not use it.

To install Python yourself instead, get
[Python 3.13](https://www.python.org/downloads/latest/python3.13/) (on that
page: **Files**, then **Windows installer (64-bit)**).

### Updating

Close the app, then double-click **Update Silhouette Maker.bat** in its folder.
It gets the newest version from GitHub and puts it over the folder. Your photos
and silhouettes (the `data` folder) and the installed libraries (`.venv`) stay,
so nothing is set up or downloaded again.

Do not unzip a new download into a fresh folder: that copy starts empty and
sets everything up from nothing (on an NVIDIA card, 2.2 GB again). If your
version has no update file yet (0.7.0 and older), unzip the new download over
the existing folder once and let it replace the files.

On Linux and macOS: `.venv/bin/python tools/update.py`. A git clone is updated
with `git pull`.

**Best** cut-out quality uses the graphics card. If it can't run on your PC,
the app says so and uses **Fast**, which runs on any CPU in about a second and
is rougher around hair.

Setup picks how the graphics card is used:

- **An NVIDIA card**: NVIDIA's own runtime, about 1 second a photo on an
  RTX 3060. It is a one-time download of about 2.2 GB, so the first setup takes
  a while. If it cannot run (an old graphics driver), setup switches to DirectML
  by itself.
- **Any other DirectX 12 card**: DirectML, about 11 seconds a photo on the same
  RTX 3060.

To change it later, close the app and run `setup.bat nvidia` or
`setup.bat directml` in the app's folder.

### If something goes wrong

- **"Windows protected your PC"**: click **More info**, then **Run anyway**.
  Windows shows this for files downloaded from the internet.
- **The black window says "Setup did not finish"**: most often the download
  was interrupted. Double-click **Start Silhouette Maker.bat** again; setup
  carries on from where it stopped.
- **Setup seems stuck**: the big downloads take a while on a slow connection
  (about 400 MB, and 2.2 GB more with an NVIDIA card). As long as lines keep
  appearing now and then, it is working.
- **"Setup could not get Python by itself"**: the PC could not reach nuget.org
  (a work or school network may block it). Install
  [Python 3.13](https://www.python.org/downloads/latest/python3.13/) yourself,
  then start the app again.
- **The app worked, and now the black window closes at once or says the
  Python is gone**: the Python it was set up with was removed, or the folder
  was moved. Start it again; setup rebuilds itself (your photos in `data` are
  not touched).
- **The page does not open**: with the black window open, go to
  <http://127.0.0.1:8777> in your browser.
- **To start over**: close the app and delete the `.venv` folder (and
  `.python`, if there is one) inside the app's folder, then start the app.
  Never delete `data`: that is your photos and silhouettes.
- **Something else**: [open an issue](https://github.com/jamesccupps/silhouette-maker/issues)
  and paste what the black window says. Do not attach real photos.

The app looks at the computer when it starts (graphics card, its memory, the
PC's memory) and says under **Add photos…** which method suits it. When you add
photos it asks **Best or Fast** before any work starts, showing its
recommendation and how long the batch will take, timed from real cut-outs on
your computer. Tick "Use this from now on" to stop being asked; **Cut-out
method** on the left changes it back.

While it is cutting out, the *Best* model uses about 10 GB of graphics memory.
It is let go 90 seconds after the last cut-out, so the app is light the rest of
the time; the next photo after a pause takes a few seconds longer.

### Linux and macOS

Not tested. With Python 3.10 to 3.14, it should run with:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

There the *Best* model runs on the CPU and needs roughly 16 GB of free memory;
otherwise the app falls back to *Fast*. With an NVIDIA card on Linux,
`pip uninstall onnxruntime` and `pip install "onnxruntime-gpu[cuda,cudnn]"`
should give the fast runtime (also not tested).

## Use

Hold the mouse over any button or setting for a short explanation, and use
**Help** (bottom left) for the steps and the keyboard shortcuts.

1. Drop photos on the page or use **Add photos…**. Try the ones in `samples/`
   first. Each is cut out and lands in the **gallery**. Everything saves as you
   work; there is no Save button.
2. Click a card to open it. **← Gallery**, Esc or the browser's Back closes it.
3. Tidy up if needed:
   - **Add / Erase** (B / E) paint the shape in or away. Scroll to zoom, hold
     Space to move, **Fit** (F) shows the whole photo again.
   - **Smooth** (S) evens out a bumpy edge, such as hair: paint along it and
     only that stretch changes when you let go. A bigger brush smooths more,
     and painting again smooths more still.
   - **Cut out again** reruns the automatic cut-out with the model chosen next
     to it, if the first try missed.
   - **Undo** (Ctrl+Z) and **Redo** (Ctrl+Y) step through up to 100 changes,
     brush strokes and settings alike. **History** lists every step since you
     opened the photo; click one to go back to it. The list starts fresh each
     time a photo is opened.
   - **Reset to how it started** (in History) puts back the first automatic
     cut-out and the starting settings, at any time, even days later.
   - **⟲ Turn / Turn ⟳** and **Straighten** fix a sideways or tilted photo;
     **Grid** (G) shows lines to straighten against.
   - **Neckline** (N): drag the three dots.
   - **Smoothing** rounds the outline; **Thinnest detail kept** drops what is
     too thin to cut.
   - The orange line is exactly what will be cut.
4. Set the **Silhouette height** and the ornament, tick **Finished**. **Same for
   everyone** gives every child the same silhouette height, so the ornaments
   match; photos added later get it too.
5. **Send to Cricut** (see below), or **Download SVG**. From the gallery, **Download all SVGs** gives a
   zip and **Sheet of all** packs the children onto sheets for the mat chosen
   beside it: 12 × 12, 12 × 24, Joy 4.5 × 12, or a letter page. Design Space
   may shrink a file taller than 11.5 in, so check the size after uploading a
   12 × 24 sheet.

### The ornament and lettering

Under **Ornament and size**, choose the ornament's shape, size and colour, and
the colour of your vinyl. The picture there is drawn by the same code that
writes the files, so it shows exactly what you will get, and it says so when the
silhouette is too big for the ornament.

If the ornament has a hole for the ribbon, type how wide it is under **Hanging
hole** and how far it is from the top under **Hole from the edge** (measure from
the ornament's edge to the nearest edge of the hole). The hole is drawn at its
true size and the silhouette moves down just enough to stay clear of it. Type 0
for an ornament without a hole.

Tick **Size the silhouette and lettering to fit** to let the app choose the
sizes: each silhouette as tall as fits the ornament with its lettering and
hole, with a little air, and the letters sized from the ornament's width. From
the gallery, everyone is sized before a sheet, a zip or a print is made.

Under **Lettering**, tick **Put the name on it** and, if you like, type a
**Second line** (the year, a class name). The second line starts at the name's
size; each has its own font and size. **ALL CAPITALS** and **Bold** (the font's own bold version, when it has one)
give thicker, simpler letters that are easier to weed and transfer, and
**Letter thickness** fattens the strokes of any font by the amount you set. Each line has
its own font and size, and every font installed on the computer is offered,
with a few that cut well suggested at the top; install a new font in Windows,
restart the app, and it is in the list. The letters can sit straight under the
silhouette or, on a round ornament, curve along the bottom edge. A long name
wraps onto two lines and then shrinks, so it never runs off the ornament. Photos
straight from a camera (IMG_2041…) come in without a name; type one in the
**Name** box.

The letters are written into the SVG as outlines, not as text, because Design
Space ignores text in an uploaded SVG. They arrive as their own layer, so you
can cut them, draw them with a pen, or delete them. Small cut letters are hard
to weed, so print them on paper first.

**Behind the silhouette** (under **Files**) adds a plain box or the ornament's
own shape to the files as a separate layer: a size guide you can delete, or a
backing you can cut.

### Printing on paper

**Print…** (in the gallery for everyone or the ticked children, and under
**Files** for one child) opens a print preview: the pages exactly as they will
come out. Choose the paper (Letter or A4), whether each child is shown on a
dashed outline of the ornament or as the silhouette alone, solid black or just
an outline (to cut out by hand, or to save ink), names underneath, and how many
copies of each.

Then press **Print…** and set the scale to **100%** ("Actual size", not "Fit to
page"). Everything then comes out at the size you set in the app. Every page
has a black bar that measures exactly 2 inches when the scale is right. To get
a PDF, choose "Save as PDF" as the printer.

Use it as a proof before cutting vinyl: check likeness and fit on plain paper.

### 3D printing

Open **3D printing** in the editor. The picture there is drawn from the real
model, in your ornament and vinyl colours.

- **Download the whole ornament (STL)**: the ornament's shape with the
  silhouette and any lettering standing up from it. Set the ornament's
  thickness and how far the silhouette is raised. For two colours on a
  one-colour printer, add a filament change at the height where the silhouette
  starts (the app tells you the number).
- **Ornament in colour parts (zip)**: the same thing as separate pieces
  (ornament, silhouette, lettering) for a printer that changes colours by
  itself. Drag all the pieces into the slicer at once, load them as one object
  with several parts, and give each its own filament.
- **Silhouette alone (STL)**: just the silhouette as a flat piece, to glue onto
  a wooden ornament in place of vinyl.
- **For hanging**: a hole near the top, a loop standing on the top edge, or
  nothing. Automatic uses a hole when it clears the silhouette and lettering,
  otherwise a loop.

The files are in millimetres at the sizes set in the app, and open in Bambu
Studio, OrcaSlicer, PrusaSlicer or Cura. **3D files** in the gallery downloads
them for everyone at once. Letters with strokes thinner than the printer's
nozzle will not print, so use a bold font or bigger letters.

### When you are finished

- **Delete the photo, keep the silhouette** (in the editor), or tick children in
  the gallery and use **Delete photos only**. The original photo is removed from
  the computer; the silhouette, its settings and the cut files stay. It cannot be
  cut out again afterwards.
- **Back up** (bottom left) saves everything as one zip: photos, silhouettes,
  settings. It contains the photos, so keep it somewhere private. **Restore**
  adds the children from a backup file and leaves the ones already here alone.

### In Cricut Design Space

**Send to Cricut** saves the cut file in the app's `For Cricut` folder, opens
Design Space and copies where the file is. In Design Space: **Upload → Upload
Image → Browse**, press **Ctrl+V**, then **Enter**, and add it to the canvas.
From the gallery, **Send sheet to Cricut** does the same with everyone packed
onto sheets.

When Design Space is closed, it opens on a new blank canvas. When it is already
open, it is only brought to the front and the project in it is left as it is.

Cricut lets no other program send a cut to the machine or hand Design Space a
file, so those few clicks in Design Space cannot be skipped.

The file is written in the units Design Space assumes. Checked with Design
Space 10.3 and an Explore 3 (December 2026): a 3 in ornament arrived as 3 × 3 in,
a 12 × 12 in page as 12 × 12, and a pen drawing of it measured 3 in on paper.
The ornament, the silhouette and the lettering arrive as three layers. Design
Space names every layer after the file, so on a sheet the layers do not say
who is who; the lettering does.

An upload sends the picture, lettered name included, to your Cricut account.

### Photo tips

- Child looking straight sideways, camera level with the head.
- A plain, bright wall behind, and a little space around the head.
- Hair off the face, so forehead, nose, lips and chin show.
- Neck and shoulders in the frame, so there is room for the neckline.

## For developers

```bash
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest -q tests
```

- `engine.py`: cut-out, cleanup, outline, lettering, SVG/PNG and print pages.
- `model3d.py`: the STL files for 3D printing.
- `app.py`: the local server. `--port N` and `--data FOLDER` run a second copy
  for testing without touching real photos.
- `static/`: the page. No build step.
- `tools/make_samples.py` draws the sample profiles; `tools/make_icon.py` the icon.

Please never put a real child's photo in an issue, a pull request or a test.

## Credits

- [rembg](https://github.com/danielgatis/rembg) (MIT) runs the cut-out models.
- [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (MIT), the *Best* model.
- [U²-Net](https://github.com/xuebinqin/U-2-Net) (Apache 2.0), the *Fast* model.
- [fontTools](https://github.com/fonttools/fonttools) (MIT) reads the letter shapes.
- [Shapely](https://github.com/shapely/shapely) (BSD) builds the solid shapes for 3D printing.
- [ONNX Runtime](https://onnxruntime.ai/), [OpenCV](https://opencv.org/),
  [scikit-image](https://scikit-image.org/), [Pillow](https://python-pillow.org/),
  [NumPy](https://numpy.org/) and [Flask](https://flask.palletsprojects.com/).

The model files are downloaded from those projects and are under their own
terms. Cricut and Design Space are trademarks of Cricut, Inc.; this project is
not affiliated with Cricut.

## License

[MIT](LICENSE)
