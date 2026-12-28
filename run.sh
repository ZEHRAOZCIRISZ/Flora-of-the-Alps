#!/usr/bin/env bash
# Flora of the Alps catalogue: check requirements, install only what is missing, start the app.
#
#   ./run.sh              check -> install missing -> build assets if needed -> start Streamlit
#   ./run.sh --check      only report what is installed / missing (changes nothing)
#   ./run.sh --no-run     install + build, but do not start Streamlit
#   ./run.sh --no-tts     skip the voice packages (espeak-ng, pyttsx3, gTTS)
#   ./run.sh --rebuild    rebuild all 3D models and thumbnails
set -u
cd "$(dirname "$(readlink -f "$0")")"

CHECK=0; RUN=1; TTS=1; REBUILD=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1; RUN=0 ;;
    --no-run) RUN=0 ;;
    --no-tts) TTS=0 ;;
    --rebuild) REBUILD=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "Bilinmeyen secenek: $a"; exit 1 ;;
  esac
done

OK="\033[32m[VAR]  \033[0m"; NO="\033[31m[YOK]  \033[0m"; INFO="\033[36m[...]  \033[0m"
say() { printf "%b%s\n" "$1" "$2"; }

# ---------------------------------------------------------------- 1) system packages
APT_NEEDED=()
echo "== Sistem paketleri =="
if ! command -v dpkg >/dev/null 2>&1; then
  say "$INFO" "dpkg yok (Debian/Ubuntu degil): sistem paketleri atlandi, elle kurun: python3-venv unzip espeak-ng"
else
  apt_check() {  # name  description
    if dpkg -s "$1" >/dev/null 2>&1; then say "$OK" "$1  ($2)"; else say "$NO" "$1  ($2)"; APT_NEEDED+=("$1"); fi
  }
  if command -v python3 >/dev/null 2>&1; then say "$OK" "python3  ($(python3 --version 2>&1))"; else say "$NO" "python3"; APT_NEEDED+=(python3); fi
  apt_check python3-venv "sanal ortam"
  apt_check python3-pip "pip"
  apt_check unzip "zip acmak icin"
  if [ "$TTS" = 1 ]; then
    apt_check espeak-ng "sesli anlatim motoru"
    apt_check libespeak-ng1 "espeak kutuphanesi"
  fi
  if command -v ffmpeg >/dev/null 2>&1; then say "$OK" "ffmpeg  (yalnizca eski video uretimi icin, istege bagli)"
  else say "$INFO" "ffmpeg yok (katalog icin gerekmez; video uretimi (main.py) icin: sudo apt install ffmpeg)"; fi
fi

if [ ${#APT_NEEDED[@]} -gt 0 ]; then
  if [ "$CHECK" = 1 ]; then
    echo; echo "Eksik sistem paketleri icin: sudo apt update && sudo apt install -y ${APT_NEEDED[*]}"
  else
    say "$INFO" "Kuruluyor: ${APT_NEEDED[*]}"
    SUDO=""; [ "$(id -u)" != 0 ] && SUDO="sudo"
    $SUDO apt-get update && $SUDO apt-get install -y "${APT_NEEDED[@]}" || { echo "Sistem paketleri kurulamadi."; exit 1; }
  fi
fi

# ---------------------------------------------------------------- 2) virtualenv
echo; echo "== Sanal ortam =="
VPY="venv/bin/python"
if [ -x "$VPY" ]; then
  say "$OK" "venv/ ($($VPY --version 2>&1))"
else
  say "$NO" "venv/"
  if [ "$CHECK" = 0 ]; then
    python3 -m venv venv || { echo "venv olusturulamadi (python3-venv kurulu mu?)"; exit 1; }
    say "$INFO" "venv olusturuldu"
  fi
fi

# ---------------------------------------------------------------- 3) python packages
echo; echo "== Python paketleri =="
# import_name:pip_name:required(1/0)
PKGS=("numpy:numpy:1" "cv2:opencv-python:1" "PIL:pillow:1" "matplotlib:matplotlib:1"
      "pandas:pandas:1" "plotly:plotly:1" "streamlit:streamlit:1")
[ "$TTS" = 1 ] && PKGS+=("pyttsx3:pyttsx3:0" "gtts:gTTS:0")
PIP_NEEDED=()
for e in "${PKGS[@]}"; do
  imp="${e%%:*}"; rest="${e#*:}"; pipn="${rest%%:*}"
  if [ -x "$VPY" ] && "$VPY" -c "import $imp" >/dev/null 2>&1; then
    say "$OK" "$pipn"
  else
    say "$NO" "$pipn"; PIP_NEEDED+=("$pipn")
  fi
done
if [ ${#PIP_NEEDED[@]} -gt 0 ]; then
  if [ "$CHECK" = 1 ]; then
    echo; echo "Eksik Python paketleri icin: source venv/bin/activate && pip install ${PIP_NEEDED[*]}"
  else
    say "$INFO" "Kuruluyor: ${PIP_NEEDED[*]}"
    "$VPY" -m pip install --upgrade pip >/dev/null 2>&1
    "$VPY" -m pip install "${PIP_NEEDED[@]}" || { echo "pip kurulumu basarisiz (internet baglantisini kontrol edin)."; exit 1; }
  fi
fi

# ---------------------------------------------------------------- 4) project files + assets
echo; echo "== Proje dosyalari =="
MISSING=0
for f in app.py catalog_lib.py export_models.py geometry.py render.py plants_data.py narrate.py build_catalog_assets.py; do
  if [ -f "$f" ]; then :; else say "$NO" "$f"; MISSING=1; fi
done
[ "$MISSING" = 0 ] && say "$OK" "kaynak dosyalar tamam" || { echo "Eksik dosya var: zip'i yeniden acin."; exit 1; }
NMOD=$(ls models/*.glb 2>/dev/null | wc -l); NTH=$(ls assets/thumbs/*.png 2>/dev/null | wc -l)
[ "$NMOD" -ge 58 ] && say "$OK" "3B modeller: $NMOD/58 GLB" || say "$NO" "3B modeller: $NMOD/58 GLB"
[ "$NTH" -ge 58 ] && say "$OK" "kucuk resimler: $NTH/58" || say "$NO" "kucuk resimler: $NTH/58"

if [ "$CHECK" = 1 ]; then echo; echo "Kontrol bitti (hicbir sey degistirilmedi)."; exit 0; fi

if [ "$REBUILD" = 1 ] || [ "$NMOD" -lt 58 ] || [ "$NTH" -lt 58 ]; then
  say "$INFO" "Modeller ve kucuk resimler uretiliyor..."
  if [ "$REBUILD" = 1 ]; then "$VPY" build_catalog_assets.py --force | tail -1; else "$VPY" build_catalog_assets.py | tail -1; fi
fi

# ---------------------------------------------------------------- 5) start
if [ "$RUN" = 1 ]; then
  echo; say "$INFO" "Katalog baslatiliyor: http://localhost:8501  (durdurmak icin Ctrl+C)"
  exec "$VPY" -m streamlit run app.py
fi
echo; echo "Hazir. Baslatmak icin: ./run.sh"
