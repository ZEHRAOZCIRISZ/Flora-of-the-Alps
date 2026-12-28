# Flora of the Alps – 3D animated, narrated plant viewer

58 colour-plate plants from A. W. Bennett, *The Flora of the Alps* (vol. I).
Each video: plant grows in 3D, camera orbits, and while an English voice reads the
book's description, the matching organ (leaves, petals, sepals, stamens, fruit…) is
highlighted, zoomed and labelled, with word-by-word karaoke captions.

    pip install -r requirements.txt
    python main.py --list
    python main.py --plate 31 --tts pyttsx3      # or gtts / edge / espeak
    python main.py --all                         # all 58 videos in ./out
    python main.py --plate 31 --fast             # 640x360 preview

Files: plants_data.py (per-plant 3D parameters + narration text), geometry.py
(procedural 3D plant meshes), render.py (software 3D renderer + HUD),
narrate.py (TTS backends), main.py (timeline, video + audio mux).
Without any TTS engine the video is silent with captions (timing is estimated).
Shapes are stylised models, not botanical reconstructions.

## Streamlit catalogue

    pip install -r requirements.txt
    python build_catalog_assets.py        # optional: pre-render the 58 thumbnails
    streamlit run app.py

Catalogue page: search + filters (family, habit, flower colour/shape, height), sorting,
thumbnail grid. Plant page: interactive 3D viewer (angle, zoom, growth, organ highlight,
PNG / turntable-GIF download), narration text with "show in 3D" buttons, TTS playback,
and the narrated video (play, download, or render on demand).

## 3D model files (no video needed)

    python export_models.py              # models/plateNN_<id>.glb / .ply / .obj for all 58 plants
    python build_catalog_assets.py       # models + catalogue thumbnails
    streamlit run app.py                 # catalogue with interactive 3D viewer + downloads

GLB opens in Blender, Windows 3D Viewer, web viewers (e.g. gltf-viewer.donmccurdy.com), AR.
PLY opens in MeshLab. Units are metres, per-face colours are preserved.

## One-command setup (Ubuntu/Debian)

    ./run.sh --check     # report what is installed / missing, change nothing
    ./run.sh             # install only what is missing, build assets if needed, start the app
    (options: --no-run, --no-tts, --rebuild)
